"""WO-5A.3 模型（流式 Ridge / 5-seed ResidualMLP）与 anon400 研究编排套件测试。

全部采用轻量合成小网格在 CPU 上快速运行，严禁触发全量 5B 训练或回测。
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pytest
import torch
from factorlib.core.errors import LookaheadViolationError
from factorlib.core.panel import Panel
from factorlib.core.preprocess import cs_rank_gauss, loss_mask
from factorlib.core.registry import FactorRecord, FactorRegistry
from factorlib.markets.stocks.anon400.decoder import DecoderConfig, build_whitebox_dictionary
from factorlib.markets.stocks.anon400.models import (
    DEFAULT_MLP_SEEDS,
    ModelSplit,
    ResidualMLPConfig,
    StreamingRidgeConfig,
    StreamingRidgeModel,
    array_chunk_provider,
    build_calendar_split,
    daily_cross_sectional_ic_loss,
    fit_predict_residual_mlp_ensemble,
    fit_predict_streaming_ridge,
)
from factorlib.markets.stocks.anon400.xray import BarraXRayConfig
from factorlib.markets.stocks.bridge import SignalBridge
from factorlib.research.anon400_suite import (
    build_synthetic_anon400_workspace,
    run_anon400_exp1,
    run_anon400_exp2,
    run_anon400_exp3,
    run_anon400_exp4,
)

# ---------------------------------------------------------------------------
# 1. Streaming Ridge 数值对账、Rank-Gauss 隔离、病态回退与 Purge 校验
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fit_intercept", [True, False])
def test_streaming_ridge_chunked_vs_direct_float64_parity(fit_intercept: bool) -> None:
    rng = np.random.default_rng(123)
    t_len, n_stocks, n_feat = 45, 24, 10
    dates = [f"2024-01-{i + 1:02d}" if i < 28 else f"2024-02-{i - 27:02d}" for i in range(t_len)]
    # 故意施加较大均值偏移 (+50.0) 检验 Chan 中心化累加精度
    x_cube = (50.0 + rng.normal(0.0, 2.0, (t_len, n_stocks, n_feat))).astype(np.float64)
    sig_mask = rng.random((t_len, n_stocks)) > 0.08
    true_w = rng.normal(0.0, 0.4, n_feat)
    target = np.einsum("tnf,f->tn", x_cube - 50.0, true_w) + rng.normal(0.0, 0.3, (t_len, n_stocks))
    target[rng.random((t_len, n_stocks)) < 0.07] = np.nan

    split = ModelSplit(
        name="parity_split",
        train_indices=np.arange(0, 20, dtype=np.int64),
        val_indices=np.arange(26, 33, dtype=np.int64),
        test_indices=np.arange(39, 45, dtype=np.int64),
        horizon=5,
        purge_days=6,
    )
    alpha = 12.5
    cfg_small = StreamingRidgeConfig(
        alphas=(alpha,),
        fit_intercept=fit_intercept,
        target_transform="rank_gauss",
        standardize_features=False,
        chunk_days=3,
        min_names_per_day=5,
    )
    cfg_large = StreamingRidgeConfig(
        alphas=(alpha,),
        fit_intercept=fit_intercept,
        target_transform="rank_gauss",
        standardize_features=False,
        chunk_days=17,
        min_names_per_day=5,
    )
    res_small = fit_predict_streaming_ridge(
        x_cube, target, dates, split, config=cfg_small, signal_mask=sig_mask
    )
    res_large = fit_predict_streaming_ridge(
        x_cube, target, dates, split, config=cfg_large, signal_mask=sig_mask
    )

    # 直接构建完整 float64 设计矩阵求解正规方程作权威对账基准
    tr = split.train_indices
    tr_sig = sig_mask[tr]
    tr_y_raw = target[tr]
    tr_loss = loss_mask(tr_sig, tr_y_raw)
    tr_y_rg = cs_rank_gauss(
        tr_y_raw, tr_loss, min_names=5, eps=cfg_small.target_eps, dtype=np.float64
    )
    tr_loss = loss_mask(tr_loss, tr_y_rg)

    x_rows: list[np.ndarray] = []
    y_rows: list[np.ndarray] = []
    for li in range(tr.size):
        day_m = tr_loss[li]
        if int(np.count_nonzero(day_m)) < 5:
            continue
        x_rows.append(x_cube[tr[li], day_m, :])
        y_rows.append(tr_y_rg[li, day_m])
    x_all = np.vstack(x_rows)
    y_all = np.concatenate(y_rows)

    if fit_intercept:
        mx = np.mean(x_all, axis=0)
        my = float(np.mean(y_all))
        xc = x_all - mx
        yc = y_all - my
        w_direct = np.linalg.solve(xc.T @ xc + alpha * np.eye(n_feat), xc.T @ yc)
        b_direct = my - float(np.dot(mx, w_direct))
    else:
        w_direct = np.linalg.solve(x_all.T @ x_all + alpha * np.eye(n_feat), x_all.T @ y_all)
        b_direct = 0.0

    assert np.max(np.abs(res_small.coef - w_direct)) < 1e-7
    assert abs(res_small.intercept - b_direct) < 1e-7
    assert np.max(np.abs(res_small.coef - res_large.coef)) < 1e-10
    assert abs(res_small.intercept - res_large.intercept) < 1e-10


def test_streaming_ridge_rank_gauss_train_loss_mask_isolation() -> None:
    ws = build_synthetic_anon400_workspace(n_days=65, n_stocks=32, n_anon_factors=6, seed=7)
    x_tnf = np.transpose(ws.anon_cube, (1, 2, 0))
    sig_mask = ws.barra_panel.mask.copy()
    y_a = ws.labels["y_5"].copy()
    y_b = ws.labels["y_5"].copy()
    # 仅在训练期制造额外目标缺失，严禁反噬特征标准化统计量
    y_b[ws.split.train_indices, :10] = np.nan
    # 在测试期把部分目标置 NaN，推理覆盖仍由 signal_mask 决定
    y_b[ws.split.test_indices, :8] = np.nan

    cfg = StreamingRidgeConfig(
        alphas=(10.0,),
        standardize_features=True,
        target_transform="rank_gauss",
        chunk_days=8,
        min_names_per_day=5,
    )
    m_a = StreamingRidgeModel(cfg).fit_streaming(
        array_chunk_provider(x_tnf, sig_mask, chunk_days=8),
        y_a,
        ws.split.train_indices,
        ws.split.val_indices,
        horizon=5,
        purge_days=6,
    )
    m_b = StreamingRidgeModel(cfg).fit_streaming(
        array_chunk_provider(x_tnf, sig_mask, chunk_days=8),
        y_b,
        ws.split.train_indices,
        ws.split.val_indices,
        horizon=5,
        purge_days=6,
    )
    assert m_a.feat_mean_ is not None
    assert m_b.feat_mean_ is not None
    assert m_a.feat_std_ is not None
    assert m_b.feat_std_ is not None
    assert np.array_equal(m_a.feat_mean_, m_b.feat_mean_)
    assert np.array_equal(m_a.feat_std_, m_b.feat_std_)

    test_preds, test_sig = m_b.predict_days(
        array_chunk_provider(x_tnf, sig_mask, chunk_days=8),
        ws.split.test_indices,
        n_stocks=x_tnf.shape[1],
    )
    # 即使测试目标为 NaN，signal_mask 为真的位置依然必须产出有限预测
    assert np.all(np.isfinite(test_preds[test_sig]))


def test_streaming_ridge_ill_conditioned_svd_fallback() -> None:
    rng = np.random.default_rng(11)
    t_len, n_stocks = 40, 20
    dates = [f"2024-03-{i + 1:02d}" if i < 28 else f"2024-04-{i - 27:02d}" for i in range(t_len)]
    base = rng.normal(0.0, 1.0, (t_len, n_stocks, 1))
    # 精确共线 + 极大尺度差触发条件数阈值并回退 SVD
    x_cube = np.concatenate(
        [base, base, base * 1e6, rng.normal(0.0, 1.0, (t_len, n_stocks, 1))], axis=-1
    )
    sig_mask = np.ones((t_len, n_stocks), dtype=bool)
    target = (0.2 * base[:, :, 0] + rng.normal(0.0, 0.5, (t_len, n_stocks))).astype(np.float64)
    split = ModelSplit(
        name="ill_cond",
        train_indices=np.arange(0, 16, dtype=np.int64),
        val_indices=np.arange(22, 28, dtype=np.int64),
        test_indices=np.arange(34, 40, dtype=np.int64),
        horizon=5,
        purge_days=6,
    )
    cfg = StreamingRidgeConfig(
        alphas=(1e-8,),
        condition_number_threshold=1e6,
        target_transform="none",
        chunk_days=8,
    )
    res = fit_predict_streaming_ridge(
        x_cube, target, dates, split, config=cfg, signal_mask=sig_mask
    )
    assert res.solver_used == "svd_fallback"
    assert np.all(np.isfinite(res.coef))
    assert np.isfinite(res.relative_residual)
    assert res.relative_residual < 1e-6


def test_model_split_purge_and_maturity_violations() -> None:
    # purge_days < horizon + 1 必须拒绝
    with pytest.raises(LookaheadViolationError):
        ModelSplit(
            name="bad_purge",
            train_indices=np.arange(0, 15),
            val_indices=np.arange(22, 30),
            test_indices=np.arange(37, 45),
            horizon=5,
            purge_days=5,
        )
    # train_max + horizon + 1 >= val_min 违反成熟日隔离
    with pytest.raises(LookaheadViolationError):
        ModelSplit(
            name="bad_maturity",
            train_indices=np.arange(0, 16),
            val_indices=np.arange(20, 28),
            test_indices=np.arange(35, 42),
            horizon=5,
            purge_days=6,
        )
    # build_calendar_split 自动在三处边界剔除未成熟尾部
    ws = build_synthetic_anon400_workspace(n_days=75, n_stocks=24, n_anon_factors=4)
    sp = build_calendar_split(
        ws.dates,
        train_end=ws.dates[25],
        val_start=ws.dates[26],
        val_end=ws.dates[45],
        test_start=ws.dates[46],
        test_end=ws.dates[60],
        holdout_start=ws.dates[61],
        holdout_end=ws.dates[-1],
        horizon=5,
    )
    assert int(sp.val_indices.min()) - int(sp.train_indices.max()) - 1 >= 6
    assert int(sp.test_indices.min()) - int(sp.val_indices.max()) - 1 >= 6
    assert sp.holdout_indices is not None
    assert int(sp.holdout_indices.min()) - int(sp.test_indices.max()) - 1 >= 6


# ---------------------------------------------------------------------------
# 2. 5-Seed ResidualMLP 截面 IC 损失边界与报告顺序
# ---------------------------------------------------------------------------


def test_residual_mlp_daily_ic_loss_boundary_cases() -> None:
    # 4 天 × 8 股:
    # day 0: 正常截面
    # day 1: 目标零方差
    # day 2: 预测零方差（目标有方差）
    # day 3: 有效样本不足 (< min_names=5)
    pred = torch.tensor(
        [
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
            [0.1, 0.5, 0.2, 0.9, 0.4, 0.3, 0.8, 0.7],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    target = torch.tensor(
        [
            [0.2, 0.1, 0.4, 0.3, 0.6, 0.5, 0.8, 0.7],
            [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
        ],
        dtype=torch.float32,
    )
    mask = torch.ones((4, 8), dtype=torch.bool)
    mask[3, 3:] = False  # 仅 3 个有效样本 < 5

    loss, stats = daily_cross_sectional_ic_loss(pred, target, mask, min_names=5, eps=1e-8)
    assert torch.isfinite(loss)
    loss.backward()
    assert pred.grad is not None
    assert bool(torch.isfinite(pred.grad).all().item())
    assert stats.insufficient_sample_days == 1
    assert stats.zero_variance_target_days == 1
    assert stats.zero_variance_pred_days == 1
    assert stats.zero_variance_days == 2
    assert stats.valid_days == 2  # day 0 + day 2（预测零方差保留可微信号脱离常数塌缩）

    # 全零方差批次必须保持 0 损失且梯度有限
    pred_all_zv = torch.ones((2, 6), dtype=torch.float32, requires_grad=True)
    target_all_zv = torch.ones((2, 6), dtype=torch.float32)
    mask_all = torch.ones((2, 6), dtype=torch.bool)
    loss_zv, stats_zv = daily_cross_sectional_ic_loss(
        pred_all_zv, target_all_zv, mask_all, min_names=5
    )
    assert float(loss_zv.item()) == 0.0
    loss_zv.backward()
    assert pred_all_zv.grad is not None
    assert bool(torch.isfinite(pred_all_zv.grad).all().item())
    assert stats_zv.valid_days == 0
    assert stats_zv.zero_variance_target_days == 2


def test_residual_mlp_five_seeds_reported_before_ensemble() -> None:
    ws = build_synthetic_anon400_workspace(n_days=65, n_stocks=28, n_anon_factors=5, seed=19)
    x_tnf = np.transpose(ws.anon_cube, (1, 2, 0))
    cfg = ResidualMLPConfig(
        seeds=DEFAULT_MLP_SEEDS,
        hidden_dim=12,
        n_blocks=1,
        dropout=0.1,
        epochs=2,
        patience=2,
        batch_days=8,
        chunk_days=16,
        min_names_per_day=5,
        device="cpu",
        target_label="y_idio_5",
        feature_group="anon",
    )
    res = fit_predict_residual_mlp_ensemble(
        x_tnf,
        ws.labels["y_idio_5"],
        ws.dates,
        ws.split,
        config=cfg,
        signal_mask=ws.barra_panel.mask,
        feature_names=ws.factor_names,
    )
    assert len(res.seed_results) == 5
    rows = res.report_rows()
    assert len(rows) == 6
    assert [r["name"] for r in rows[:5]] == [f"seed_{s}" for s in DEFAULT_MLP_SEEDS]
    assert rows[-1]["name"] == "ensemble_equal_weight"
    assert res.test_seed_dispersion["n_seeds"] == 5.0


# ---------------------------------------------------------------------------
# 3. SignalBridge T_close 零重复移位校验 + R-Exp2 三组特征 × 两标签 × 两模型
# ---------------------------------------------------------------------------


def test_signal_bridge_no_double_shift_alignment() -> None:
    ws = build_synthetic_anon400_workspace(n_days=55, n_stocks=20, n_anon_factors=4, seed=21)
    # 构造每个交易日唯一可识别的信号行（第 t 行全部等于 t + 100.0）
    src_dates = ws.dates[10:25]
    raw_scores = np.broadcast_to(
        (np.arange(len(src_dates), dtype=np.float64) + 100.0)[:, None],
        (len(src_dates), len(ws.symbols)),
    ).copy()

    proj_t_close, audit_tc = SignalBridge.project(
        scores_src=raw_scores,
        source_dates=src_dates,
        source_symbols=ws.symbols,
        target_panel=ws.barra_panel,
        input_signal_alignment="T_close",
    )
    assert audit_tc.input_signal_alignment == "T_close"
    # T_close 保持在原日期 T（行号 10..24），由 Rust 于 T+1 执行，绝不提前回移 1 日
    assert np.allclose(proj_t_close[10:25], raw_scores)
    assert np.all(np.isnan(proj_t_close[9]))

    proj_t_exec, audit_te = SignalBridge.project(
        scores_src=raw_scores,
        source_dates=src_dates,
        source_symbols=ws.symbols,
        target_panel=ws.barra_panel,
        input_signal_alignment="T_exec",
    )
    assert audit_te.input_signal_alignment == "T_exec"
    # T_exec 仅在桥接处回移 1 日至 9..23
    assert np.allclose(proj_t_exec[9:24], raw_scores)
    assert np.all(np.isnan(proj_t_exec[24]))


def test_exp2_three_groups_two_targets_two_models_and_missing_index_pause(tmp_path: Path) -> None:
    ws = build_synthetic_anon400_workspace(n_days=65, n_stocks=28, n_anon_factors=5, seed=31)
    anon_tnf = np.transpose(ws.anon_cube, (1, 2, 0))
    ridge_cfg = StreamingRidgeConfig(alphas=(1.0, 10.0), chunk_days=16, min_names_per_day=5)
    mlp_cfg = ResidualMLPConfig(
        seeds=DEFAULT_MLP_SEEDS,
        hidden_dim=12,
        n_blocks=1,
        dropout=0.1,
        epochs=2,
        patience=2,
        batch_days=8,
        chunk_days=16,
        min_names_per_day=5,
        device="cpu",
    )

    # A) 完整 3 特征组 × 2 标签 × 2 模型 = 12 单元，含真实基准
    res_full = run_anon400_exp2(
        out_dir=tmp_path / "exp2_full",
        whitebox_features=ws.whitebox_features,
        anon_features=anon_tnf,
        whitebox_feature_names=ws.whitebox_feature_names,
        anon_feature_names=ws.factor_names,
        labels=ws.labels,
        dates=ws.dates,
        symbols=ws.symbols,
        base_mask=ws.barra_panel.mask,
        barra_panel=ws.barra_panel,
        split=ws.split,
        ridge_config=ridge_cfg,
        mlp_config=mlp_cfg,
        device="cpu",
        data_fingerprint=ws.data_fingerprint,
    )
    assert res_full["exit_status"] == "completed"
    assert len(res_full["cells"]) == 12
    assert set(res_full["natural_coverage"]) == {"whitebox", "anon", "fused"}
    for audit in res_full["bridge_audits"].values():
        assert audit["input_signal_alignment"] == "T_close"
    for cell in res_full["cells"]:
        assert "portfolio_metrics" in cell
        if cell["model"] == "mlp":
            assert len(cell["seed_report"]) == 6
            assert cell["seed_report"][-1]["name"] == "ensemble_equal_weight"

    # B) 缺失真实指数基准时保留信号指标，组合判定干净暂停 paused_insufficient_data
    barra_no_bench = Panel(
        dates=ws.barra_panel.dates,
        symbols=list(ws.barra_panel.symbols),
        fields=dict(ws.barra_panel.fields),
        mask=ws.barra_panel.mask,
        labels=dict(ws.barra_panel.labels),
        aux_fields={k: v for k, v in ws.barra_panel.aux_fields.items() if k != "bench_c2c"},
        meta=dict(ws.barra_panel.meta),
    )
    res_paused = run_anon400_exp2(
        out_dir=tmp_path / "exp2_paused",
        whitebox_features=ws.whitebox_features,
        anon_features=anon_tnf,
        labels=ws.labels,
        dates=ws.dates,
        symbols=ws.symbols,
        base_mask=ws.barra_panel.mask,
        barra_panel=barra_no_bench,
        split=ws.split,
        feature_groups=("whitebox", "anon"),
        targets=("y_5",),
        models=("ridge",),
        ridge_config=ridge_cfg,
        device="cpu",
    )
    assert res_paused["subtasks"]["signal_evaluation"]["status"] == "completed"
    assert res_paused["subtasks"]["portfolio_evaluation"]["status"] == "paused_insufficient_data"
    assert res_paused["exit_status"] == "paused_insufficient_data"
    assert len(res_paused["cells"]) == 2
    assert res_paused["manifest"]["wrote_formal_registry"] is False


# ---------------------------------------------------------------------------
# 4. R-Exp1 2×2 偏差诊断 + Barra XRay 集成
# ---------------------------------------------------------------------------


def test_exp1_2x2_bias_diagnosis_and_xray_integration(tmp_path: Path) -> None:
    ws = build_synthetic_anon400_workspace(n_days=65, n_stocks=32, n_anon_factors=4, seed=41)
    out_dir = tmp_path / "exp1"
    res = run_anon400_exp1(
        out_dir=out_dir,
        barra_panel=ws.barra_panel,
        cube=ws.anon_cube,
        style_exposures=ws.style_exposures,
        industry=ws.industry,
        mkt_cap=ws.mkt_cap,
        labels=ws.labels,
        signal_matrix=np.asarray(ws.anon_cube[2], dtype=np.float64),
        ex_ante_mask=ws.barra_panel.mask,
        course_label_valid_mask=ws.course_label_valid_mask,
        legacy_misaligned_bench=ws.legacy_misaligned_bench,
        dates=ws.dates,
        symbols=ws.symbols,
        factor_names=ws.factor_names,
        dev_end_date=ws.dev_end_date,
        xray_config=BarraXRayConfig(
            min_obs=12, min_ic_names=5, min_valid_days=5, max_lag=6, dev_end_date=ws.dev_end_date
        ),
        data_fingerprint=ws.data_fingerprint,
    )
    assert res["exit_status"] == "completed"
    cells = res["measurement_bias_2x2"]["cells"]
    assert set(cells) == {
        "ex_ante__formal_c2c",
        "ex_ante__legacy_misaligned",
        "label_valid__formal_c2c",
        "label_valid__legacy_misaligned",
    }
    assert cells["ex_ante__formal_c2c"]["diagnostic_only"] is False
    assert cells["ex_ante__legacy_misaligned"]["legacy_misaligned_clock_diagnostic_only"] is True
    assert cells["label_valid__formal_c2c"]["course_label_valid_mask_diagnostic_only"] is True
    assert res["barra_xray"]["n_factors"] == 4
    assert res["barra_xray"]["dev_direction_frozen_separately"] is True
    assert (out_dir / "anon400_xray.parquet").is_file()
    assert (out_dir / "manifest.json").is_file()
    assert res["manifest"]["wrote_formal_registry"] is False


# ---------------------------------------------------------------------------
# 5. R-Exp3 缺早盘 30m 成交额 / 缺真实成分权重 / 缺口指数时的干净暂停
# ---------------------------------------------------------------------------


def test_exp3_pauses_cleanly_when_morning_amount_or_weights_missing(tmp_path: Path) -> None:
    ws = build_synthetic_anon400_workspace(
        n_days=55,
        n_stocks=24,
        n_anon_factors=4,
        seed=51,
        start_date=date(2024, 1, 2),
        include_morning_30m_amount=False,
        include_constituent_weights=True,
    )
    # 场景 A: 有真实指数与真实成分权重，但缺少真实早盘 30m 成交额 -> 3a/3b 完成，3c 必须干净暂停
    res_no_amt = run_anon400_exp3(
        out_dir=tmp_path / "exp3_no_amt",
        barra_panel=ws.barra_panel,
        signal_matrix=np.asarray(ws.anon_cube[2], dtype=np.float64),
        index_closes=ws.index_closes,
        constituent_weights=ws.constituent_weights,
        risk_store=ws.risk_store,
        morning_30m_amount=None,
        data_fingerprint=ws.data_fingerprint,
    )
    assert res_no_amt["subtasks"]["3a_real_index_returns"]["status"] == "completed"
    assert res_no_amt["subtasks"]["3b_friction_and_crisis"]["status"] == "completed"
    assert (
        len(res_no_amt["3b_friction_and_crisis"]["metrics"]["friction_ladder"]["000905.XSHG"]) == 5
    )
    assert (
        len(res_no_amt["3b_friction_and_crisis"]["metrics"]["friction_ladder"]["000852.XSHG"]) == 5
    )
    assert (
        res_no_amt["3b_friction_and_crisis"]["metrics"]["crisis_attribution"]["000852.XSHG"][
            "status"
        ]
        == "completed"
    )
    assert res_no_amt["subtasks"]["3c_capacity"]["status"] == "paused_insufficient_data"
    assert (
        "morning_30m_amount"
        in res_no_amt["subtasks"]["3c_capacity"]["missing_data"]["required_fields"]
    )
    assert res_no_amt["subtasks"]["3c_capacity"]["restart_conditions"]
    assert res_no_amt["exit_status"] == "paused_insufficient_data"

    # 场景 B: 缺少真实指数成分权重 -> 3b 必须干净暂停（严禁回退代理权重或等权）
    res_no_weights = run_anon400_exp3(
        out_dir=tmp_path / "exp3_no_weights",
        barra_panel=ws.barra_panel,
        signal_matrix=np.asarray(ws.anon_cube[2], dtype=np.float64),
        index_closes=ws.index_closes,
        constituent_weights=None,
        risk_store=ws.risk_store,
    )
    assert res_no_weights["subtasks"]["3a_real_index_returns"]["status"] == "completed"
    assert (
        res_no_weights["subtasks"]["3b_friction_and_crisis"]["status"] == "paused_insufficient_data"
    )
    assert res_no_weights["subtasks"]["3c_capacity"]["status"] == "paused_insufficient_data"

    # 场景 C: 指数收盘含缺口 -> 3a 必须暂停，严禁填零
    gapped_closes = {k: v.copy() for k, v in ws.index_closes.items()}
    gapped_closes["000905.XSHG"][10] = np.nan
    res_gapped = run_anon400_exp3(
        out_dir=tmp_path / "exp3_gapped",
        barra_panel=ws.barra_panel,
        signal_matrix=np.asarray(ws.anon_cube[2], dtype=np.float64),
        index_closes=gapped_closes,
        constituent_weights=ws.constituent_weights,
        risk_store=ws.risk_store,
    )
    assert res_gapped["subtasks"]["3a_real_index_returns"]["status"] == "paused_insufficient_data"
    assert (
        "000905.XSHG"
        in res_gapped["subtasks"]["3a_real_index_returns"]["missing_data"]["gap_dates_sample"]
    )

    # 场景 D: 显式提供真实早盘 30m 成交额 -> 3c 完整运行 4×4 容量情景网格
    res_with_amt = run_anon400_exp3(
        out_dir=tmp_path / "exp3_with_amt",
        barra_panel=ws.barra_panel,
        signal_matrix=np.asarray(ws.anon_cube[2], dtype=np.float64),
        index_closes=ws.index_closes,
        constituent_weights=ws.constituent_weights,
        risk_store=ws.risk_store,
        morning_30m_amount=ws.morning_30m_amount,
        participation_rates=(0.01, 0.05),
        aum_levels=(1e7, 1e8),
    )
    assert res_with_amt["subtasks"]["3c_capacity"]["status"] == "completed"
    assert res_with_amt["subtasks"]["3c_capacity"]["metrics"]["n_grid_cells"] == 4


# ---------------------------------------------------------------------------
# 6. T14 留出期隔离（模型训练 + R-Exp4 白盒解码与冻结留出检验）
# ---------------------------------------------------------------------------


def test_t14_holdout_isolation_models_and_exp4(tmp_path: Path) -> None:
    ws = build_synthetic_anon400_workspace(n_days=75, n_stocks=32, n_anon_factors=5, seed=61)
    assert ws.split.holdout_indices is not None
    ho_idx = ws.split.holdout_indices
    x_tnf = np.transpose(ws.anon_cube, (1, 2, 0))

    # 构造被剧烈扰动的留出期标签（且保留前段完全相同）
    y_orig = ws.labels["y_5"].copy()
    y_pert = ws.labels["y_5"].copy()
    y_pert[ho_idx] = -99.0 * y_pert[ho_idx] + 5.0
    y_pert[ho_idx[::2], :10] = np.nan

    # (a) Streaming Ridge 留出期扰动前后权重、截距、标准化与超参逐比特一致
    ridge_cfg = StreamingRidgeConfig(
        alphas=(1.0, 10.0, 100.0), standardize_features=True, chunk_days=12, min_names_per_day=5
    )
    r1 = fit_predict_streaming_ridge(
        x_tnf, y_orig, ws.dates, ws.split, config=ridge_cfg, signal_mask=ws.barra_panel.mask
    )
    r2 = fit_predict_streaming_ridge(
        x_tnf, y_pert, ws.dates, ws.split, config=ridge_cfg, signal_mask=ws.barra_panel.mask
    )
    assert r1.best_alpha == r2.best_alpha
    assert np.array_equal(r1.coef, r2.coef)
    assert r1.intercept == r2.intercept
    assert r1.model.feat_mean_ is not None
    assert r2.model.feat_mean_ is not None
    assert np.array_equal(r1.model.feat_mean_, r2.model.feat_mean_)
    assert np.array_equal(r1.test_predictions, r2.test_predictions, equal_nan=True)

    # (b) 5-seed ResidualMLP 留出期扰动前后超参与逐种子预测逐比特一致
    mlp_cfg = ResidualMLPConfig(
        seeds=(42, 101),
        hidden_dim=12,
        n_blocks=1,
        dropout=0.0,
        epochs=2,
        patience=2,
        batch_days=8,
        chunk_days=16,
        standardize_features=True,
        min_names_per_day=5,
        device="cpu",
        hyperparam_grid=({"lr": 1e-3}, {"lr": 3e-3}),
    )
    m1 = fit_predict_residual_mlp_ensemble(
        x_tnf, y_orig, ws.dates, ws.split, config=mlp_cfg, signal_mask=ws.barra_panel.mask
    )
    m2 = fit_predict_residual_mlp_ensemble(
        x_tnf, y_pert, ws.dates, ws.split, config=mlp_cfg, signal_mask=ws.barra_panel.mask
    )
    assert m1.selected_hyperparams == m2.selected_hyperparams
    assert np.array_equal(
        m1.ensemble_test_predictions, m2.ensemble_test_predictions, equal_nan=True
    )

    # (c) R-Exp4 留出期扰动前后：冻结前候选、开发期试验矩阵、DSR/CSCV 完全不变，留出检验响应扰动
    pert_labels = {k: v.copy() for k, v in ws.rq_panel.labels.items()}
    for k in pert_labels:
        pert_labels[k][ho_idx] = -50.0 * np.nan_to_num(pert_labels[k][ho_idx], nan=0.0) + 1.5
    pert_rq_panel = Panel(
        dates=ws.rq_panel.dates,
        symbols=list(ws.rq_panel.symbols),
        fields=dict(ws.rq_panel.fields),
        mask=ws.rq_panel.mask,
        labels=pert_labels,
        aux_fields={},
        meta=dict(ws.rq_panel.meta),
    )

    small_dict = build_whitebox_dictionary(
        candidates=[
            ("momentum", "c2c_ret"),
            ("reversal_intraday", "daily_derived_returns_intra"),
            ("liquidity", "log_amount"),
            ("liquidity", "turnover_rate"),
            ("momentum", "ts_mean(c2c_ret, 5)"),
            ("volatility", "ts_std(c2c_ret, 10)"),
        ],
        min_candidates=1,
    )
    dec_cfg = DecoderConfig(
        min_names=5,
        min_valid_days=5,
        date_chunk_size=32,
        candidate_batch_size=8,
        factor_chunk_size=8,
        dev_end_date=ws.dev_end_date,
    )
    e4_orig = run_anon400_exp4(
        out_dir=tmp_path / "exp4_orig",
        cube=ws.anon_cube,
        rq_panel=ws.rq_panel,
        dictionary=small_dict,
        dates=ws.dates,
        symbols=ws.symbols,
        factor_names=ws.factor_names,
        dev_end_date=ws.dev_end_date,
        holdout_start_date=ws.holdout_start_date,
        decoder_config=dec_cfg,
        cscv_n_splits=4,
    )
    e4_pert = run_anon400_exp4(
        out_dir=tmp_path / "exp4_pert",
        cube=ws.anon_cube,
        rq_panel=pert_rq_panel,
        dictionary=small_dict,
        dates=ws.dates,
        symbols=ws.symbols,
        factor_names=ws.factor_names,
        dev_end_date=ws.dev_end_date,
        holdout_start_date=ws.holdout_start_date,
        decoder_config=dec_cfg,
        cscv_n_splits=4,
    )
    assert e4_orig["dev_frozen_shortlist"] == e4_pert["dev_frozen_shortlist"]
    assert e4_orig["dev_trial_records"] == e4_pert["dev_trial_records"]
    assert e4_orig["dsr_sensitivity"] == e4_pert["dsr_sensitivity"]
    assert e4_orig["cscv_pbo"] == e4_pert["cscv_pbo"]
    assert len(e4_orig["dev_frozen_shortlist"]) >= 1
    assert e4_orig["holdout_evaluation"] != e4_pert["holdout_evaluation"]
    assert e4_orig["manifest"]["wrote_formal_registry"] is False


def test_exp4_unestimable_pbo_and_optional_dedup_registration(tmp_path: Path) -> None:
    ws = build_synthetic_anon400_workspace(n_days=70, n_stocks=32, n_anon_factors=4, seed=71)

    # (a) 仅给 1 条无关候选且阈值极高 -> 0 命中，CSCV/PBO 与留出检验均干净标注 unestimable
    tiny_dict = build_whitebox_dictionary(
        candidates=[("liquidity", "log_amount")],
        min_candidates=1,
    )
    e4_zero = run_anon400_exp4(
        out_dir=tmp_path / "exp4_zero",
        cube=ws.anon_cube,
        rq_panel=ws.rq_panel,
        dictionary=tiny_dict,
        dates=ws.dates,
        symbols=ws.symbols,
        factor_names=ws.factor_names,
        dev_end_date=ws.dev_end_date,
        holdout_start_date=ws.holdout_start_date,
        decoder_config=DecoderConfig(
            min_names=5,
            min_valid_days=5,
            high_fidelity_threshold=0.99,
            partial_threshold=0.98,
            dev_end_date=ws.dev_end_date,
        ),
    )
    assert e4_zero["cscv_pbo"]["status"] == "unestimable"
    assert e4_zero["subtasks"]["frozen_holdout_evaluation"]["status"] == "unestimable"

    # (b) 可选非默认 candidate 入库：按 (market, canon_hash) 去重且绝不覆盖已有 accepted 状态
    db_path = tmp_path / "registry.sqlite"
    reg = FactorRegistry(db_path=db_path)
    match_dict = build_whitebox_dictionary(
        candidates=[
            ("momentum", "c2c_ret"),
            ("reversal_intraday", "daily_derived_returns_intra"),
        ],
        min_candidates=1,
    )
    c2c_cand = next(c for c in match_dict.candidates if c.canon_expr == "c2c_ret")
    # 预先写入一条 status="accepted" 的同 hash 记录
    reg.register_factor(
        FactorRecord(
            market="stocks",
            canon_expr=c2c_cand.canon_expr,
            canon_hash=c2c_cand.canon_hash,
            status="accepted",
            source="manual",
            name="pre_existing_accepted",
        ),
        upsert=False,
    )
    e4_reg = run_anon400_exp4(
        out_dir=tmp_path / "exp4_reg",
        cube=ws.anon_cube,
        rq_panel=ws.rq_panel,
        dictionary=match_dict,
        dates=ws.dates,
        symbols=ws.symbols,
        factor_names=ws.factor_names,
        dev_end_date=ws.dev_end_date,
        holdout_start_date=ws.holdout_start_date,
        decoder_config=DecoderConfig(min_names=5, min_valid_days=5, dev_end_date=ws.dev_end_date),
        register_candidates=True,
        registry_db_path=db_path,
    )
    assert e4_reg["registration"] is not None
    assert e4_reg["registration"]["skipped_existing_count"] >= 1
    preserved = reg.get_factor_by_hash(c2c_cand.canon_hash, market="stocks")
    assert preserved is not None
    assert preserved.status == "accepted"
    for item in e4_reg["registration"]["registered"]:
        rec = reg.get_factor_by_hash(item["canon_hash"], market="stocks")
        assert rec is not None
        assert rec.status == "candidate"


# ---------------------------------------------------------------------------
# 7. 重跑幂等性（确定性产出与安全原子覆盖）
# ---------------------------------------------------------------------------


def test_suite_rerun_idempotency(tmp_path: Path) -> None:
    ws = build_synthetic_anon400_workspace(n_days=65, n_stocks=28, n_anon_factors=4, seed=81)
    out_dir = tmp_path / "exp1_idem"
    kwargs = {
        "out_dir": out_dir,
        "barra_panel": ws.barra_panel,
        "cube": ws.anon_cube,
        "style_exposures": ws.style_exposures,
        "industry": ws.industry,
        "mkt_cap": ws.mkt_cap,
        "labels": ws.labels,
        "signal_matrix": np.asarray(ws.anon_cube[2], dtype=np.float64),
        "ex_ante_mask": ws.barra_panel.mask,
        "course_label_valid_mask": ws.course_label_valid_mask,
        "legacy_misaligned_bench": ws.legacy_misaligned_bench,
        "dates": ws.dates,
        "symbols": ws.symbols,
        "factor_names": ws.factor_names,
        "dev_end_date": ws.dev_end_date,
        "xray_config": BarraXRayConfig(
            min_obs=12, min_ic_names=5, min_valid_days=5, max_lag=5, dev_end_date=ws.dev_end_date
        ),
        "data_fingerprint": ws.data_fingerprint,
    }
    run_anon400_exp1(**kwargs)
    bytes_first = (out_dir / "exp1_result.json").read_bytes()
    manifest_first = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))

    run_anon400_exp1(**kwargs)
    bytes_second = (out_dir / "exp1_result.json").read_bytes()
    manifest_second = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))

    assert bytes_first == bytes_second
    # 剔除进程 RSS 浮点波动后，清单其余全部字段必须逐字一致
    manifest_first.pop("peak_ram_mb")
    manifest_second.pop("peak_ram_mb")
    assert manifest_first == manifest_second


# ---------------------------------------------------------------------------
# 8. 真实工作区对齐、惰性流式 Cube 与 §10.1 冻结日历回归测试
# ---------------------------------------------------------------------------


def test_exp1_and_xray_align_extra_barra_dates_and_stocks(tmp_path: Path) -> None:
    """回归测试 #1: barra_panel 含额外日期与额外股票时，Exp1 与 XRay 按共同 (date, sym6) 精确对齐。"""
    from factorlib.research.anon400_suite import align_cube_and_barra_panel

    ws = build_synthetic_anon400_workspace(n_days=75, n_stocks=36, n_anon_factors=4, seed=91)
    # 模拟 cube 仅为 barra_panel 的时间与股票子集（类似真实 1943d vs 2628d、5298 vs 5642）
    cube_sub = ws.anon_cube[:, 8:66, 2:32]
    cube_dates = ws.dates[8:66]
    cube_syms = ws.symbols[2:32]

    aligned_cube, aligned_barra, c_di, c_si, b_di, b_si = align_cube_and_barra_panel(
        cube_sub,
        ws.barra_panel,
        dates=cube_dates,
        symbols=cube_syms,
        factor_names=ws.factor_names,
    )
    assert aligned_cube.shape == (4, 58, 30)
    assert aligned_barra.shape == (58, 30)
    assert c_di.size == 58
    assert c_si.size == 30
    assert b_di.size == 58
    assert b_si.size == 30

    res = run_anon400_exp1(
        out_dir=tmp_path / "exp1_aligned",
        barra_panel=ws.barra_panel,
        cube=cube_sub,
        dates=cube_dates,
        symbols=cube_syms,
        factor_names=ws.factor_names,
        dev_end_date=cube_dates[35],
        xray_config=BarraXRayConfig(
            min_obs=10, min_ic_names=5, min_valid_days=5, max_lag=5, dev_end_date=cube_dates[35]
        ),
        data_fingerprint=ws.data_fingerprint,
    )
    assert res["subtasks"]["barra_xray"]["status"] == "completed"
    assert res["barra_xray"]["n_dates"] == 58
    assert res["barra_xray"]["n_symbols"] == 30


def test_exp2_lazy_cube_streaming_without_materializing_full_cube(tmp_path: Path) -> None:
    """回归测试 #2: 传入磁盘 Anon400Cube 时，R-Exp2 惰性按块流式读取 anon 与 fused，零整立方体物化。"""
    import hashlib

    import polars as pl
    from factorlib.core.io import write_json_atomic
    from factorlib.markets.stocks.anon400.cube import build_anon400_cube

    ws = build_synthetic_anon400_workspace(n_days=60, n_stocks=24, n_anon_factors=4, seed=92)
    raw_dir = tmp_path / "raw_anon"
    (raw_dir / "train").mkdir(parents=True)
    dates_int = [int(d.replace("-", "")) for d in ws.dates]
    n_t, n_n = len(dates_int), len(ws.symbols)
    rows = n_t * n_n
    d_col = np.repeat(np.array(dates_int, dtype=np.int32), n_n)
    s_col = list(ws.symbols) * n_t

    files_meta = []
    for fi, fname in enumerate(ws.factor_names):
        vals = ws.anon_cube[fi].astype(np.float64).ravel()
        rel = f"train/{fname}.parquet"
        full = raw_dir / rel
        pl.DataFrame({"date": d_col, "stock": s_col, fname: vals}).write_parquet(full)
        fin = int(np.count_nonzero(np.isfinite(vals)))
        files_meta.append(
            {
                "file": rel,
                "column": fname,
                "rows": rows,
                "bytes": full.stat().st_size,
                "sha256": hashlib.sha256(full.read_bytes()).hexdigest(),
                "finite_values": fin,
                "nan_values": rows - fin,
                "positive_infinity": 0,
                "negative_infinity": 0,
            }
        )
    write_json_atomic(
        raw_dir / "manifest.json",
        {
            "dataset": "anon_stream_test",
            "start_date": dates_int[0],
            "end_date": dates_int[-1],
            "trading_days": n_t,
            "stocks": n_n,
            "factors": len(ws.factor_names),
            "rows_per_file": rows,
            "files": files_meta,
        },
        indent=2,
    )
    cube = build_anon400_cube(raw_dir, tmp_path / "derived_cube")
    try:
        res = run_anon400_exp2(
            out_dir=tmp_path / "exp2_stream",
            whitebox_features=ws.whitebox_features,
            anon_cube=cube,
            whitebox_feature_names=ws.whitebox_feature_names,
            labels=ws.labels,
            dates=ws.dates,
            symbols=ws.symbols,
            base_mask=ws.barra_panel.mask,
            barra_panel=ws.barra_panel,
            split=ws.split,
            feature_groups=("whitebox", "anon", "fused"),
            targets=("y_5",),
            models=("ridge",),
            ridge_config=StreamingRidgeConfig(
                alphas=(1.0, 10.0), chunk_days=8, min_names_per_day=5
            ),
            device="cpu",
            data_fingerprint=cube.manifest_fingerprint,
        )
        assert res["exit_status"] == "completed"
        assert len(res["cells"]) == 3
        expected_anon_cov = float(
            np.mean(
                ws.barra_panel.mask & (cube.valid_counts > 0) & ((cube.valid_counts / 4) >= 0.5)
            )
        )
        assert (
            abs(res["natural_coverage"]["anon"]["full_cell_coverage"] - expected_anon_cov) < 1e-12
        )
    finally:
        cube.close()


def test_exp2_calendar_split_preserves_frozen_2017_2024_boundaries() -> None:
    """回归测试 #3: 2017–2024 日历必须严格使用 §10.1 冻结区间 (2017–2021 / 2022 / 2023–2024)。"""
    from factorlib.research.anon400_suite import _make_business_dates, _resolve_exp2_calendar_split

    all_dates = [d for d in _make_business_dates(date(2017, 1, 3), 2100) if d <= "2024-12-31"]
    sp = _resolve_exp2_calendar_split(all_dates, horizon=5)
    assert sp.name == "frozen_2017_2021__2022__2023_2024"
    train_last = all_dates[int(sp.train_indices[-1])]
    val_first = all_dates[int(sp.val_indices[0])]
    val_last = all_dates[int(sp.val_indices[-1])]
    test_first = all_dates[int(sp.test_indices[0])]
    test_last = all_dates[int(sp.test_indices[-1])]

    # 训练集必须包含整个 2021 年（扣除年末 6 日成熟期隔离带），绝不能被截断到 2020 年
    assert train_last.startswith("2021-12-")
    assert val_first.startswith("2022-01-")
    assert val_last.startswith("2022-12-")
    assert test_first.startswith("2023-01-")
    assert test_last.startswith("2024-12-")
    assert int(sp.val_indices[0]) - int(sp.train_indices[-1]) - 1 >= 6
    assert int(sp.test_indices[0]) - int(sp.val_indices[-1]) - 1 >= 6
