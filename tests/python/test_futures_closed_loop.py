"""期货 M3 六阶闭环测试套件 (tests/python/test_futures_closed_loop.py)。

覆盖：
1. FuturesRiskModel：14 因子结构、板块零和约束、PSD 协方差、特质标签、等权基准、收益归因与严格因果摄动测试；
2. FuturesPortfolioOptimizer：Rule(CS/TS)、Horizon LP、14 因子 QP(风格/板块/保证金约束)、Custom StrategyBase 只读因果沙箱；
3. strategy_export：3-Tab (YAML / CLI / StrategyBase .py) 解析与执行对齐；
4. scripts/run_futures_backtest.py：--help 与 --synthetic 全流程运行；
5. FastAPI /api/futures/closed-loop/* 全部 11 条对称路由端到端验收 (含 SSE 与目录穿越拦截)。
"""

from __future__ import annotations

import ast
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import yaml
from factorlib.core.panel import Panel
from factorlib.core.synthetic import create_synthetic_futures_panel
from factorlib.core.workbench import FactorWorkbenchService
from factorlib.markets.futures.optimizer import (
    FuturesOptimizerConfig,
    FuturesPortfolioOptimizer,
)
from factorlib.markets.futures.risk_model import (
    FUTURES_RISK_FACTORS,
    FUTURES_SECTOR_NAMES,
    FUTURES_STYLE_FACTORS,
    FuturesRiskModel,
    compute_equal_weight_benchmark,
)
from factorlib.markets.futures.strategy_export import (
    render_futures_backtest_yaml,
    render_futures_cli_command,
    render_futures_strategy_py,
)
from factorlib.workbench_server import create_app
from fastapi.testclient import TestClient


def _make_multi_sector_futures_panel(n_days: int = 120, seed: int = 7) -> Panel:
    """构造含 4 个一级板块、6 个风格原料、margin_rate/multiplier 与双执行价的合成期货面板。"""
    base = create_synthetic_futures_panel(n_days=n_days, seed=seed)
    T, N = base.shape
    fields = {k: v.copy() for k, v in base.fields.items()}
    aux_fields = {k: v.copy() for k, v in base.aux_fields.items()}

    sec_names = ["农产品", "能源化工", "有色金属", "黑色金属"]
    sec_mat = np.zeros((T, N), dtype=np.float64, order="F")
    for j in range(N):
        sec_mat[:, j] = float((j % 4) + 1)
    fields["sector"] = sec_mat
    meta = dict(base.meta)
    meta["sector_mapping"] = {idx + 1: name for idx, name in enumerate(sec_names)}
    meta["market"] = "futures"

    rng = np.random.default_rng(seed + 100)
    if "ry_ann" not in fields:
        fields["ry_ann"] = np.asfortranarray(rng.normal(0.0, 0.08, size=(T, N)))
    if "wh_z60" not in fields:
        fields["wh_z60"] = np.asfortranarray(rng.normal(0.0, 1.0, size=(T, N)))
    if "mr_net_ratio" not in fields:
        fields["mr_net_ratio"] = np.asfortranarray(rng.uniform(-0.3, 0.3, size=(T, N)))

    aux_fields["margin_rate"] = np.full((T, N), 0.12, dtype=np.float64, order="F")
    aux_fields["multiplier"] = np.full((T, N), 10.0, dtype=np.float64, order="F")

    return Panel(
        dates=base.dates.copy(),
        symbols=list(base.symbols),
        fields=fields,
        mask=base.mask.copy(),
        labels={k: v.copy() for k, v in base.labels.items()},
        aux_fields=aux_fields,
        meta=meta,
    )


def test_futures_risk_model_zero_sum_cov_and_causality_perturbation() -> None:
    """验证 14 因子风险模型结构、PSD 协方差、归因恒等与严格因果摄动 0 差值。"""
    panel = _make_multi_sector_futures_panel(n_days=100, seed=11)
    rm = FuturesRiskModel.fit(panel, min_obs=6)

    assert len(FUTURES_RISK_FACTORS) == 14
    assert rm.exposures.shape == (100, panel.N, 14)
    assert rm.factor_returns.shape == (100, 14)

    # PSD 协方差检查
    x_t, f_cov, spec_var = rm.estimate_covariance(90, lookback=60)
    assert x_t.shape == (panel.N, 14)
    assert f_cov.shape == (14, 14)
    assert float(np.min(np.linalg.eigvalsh(f_cov))) > 0.0
    assert np.all(spec_var > 0.0)

    # 特质标签与基准
    idio_lbls = rm.compute_idiosyncratic_labels(horizons=(1, 5))
    assert "y_idio_1" in idio_lbls and "y_idio_5" in idio_lbls
    b_ret, b_nav = compute_equal_weight_benchmark(panel)
    assert b_ret.shape == (100,) and b_nav[0] == pytest.approx(1.0)

    # 归因加和恒等检查
    w = np.full((100, panel.N), 0.02, dtype=np.float64, order="F")
    w[:, ::2] = -0.02
    equity = np.full(100, 10_000_000.0, dtype=np.float64)
    gross_pnl = np.zeros(100, dtype=np.float64)
    gross_pnl[1:] = (
        np.sum(w[:-1] * np.nan_to_num(rm.daily_returns[1:], nan=0.0), axis=1) * 10_000_000.0
    )
    fee = np.full(100, 100.0, dtype=np.float64)
    fee[0] = 0.0
    slip = np.full(100, 50.0, dtype=np.float64)
    slip[0] = 0.0
    roll_c = np.zeros(100, dtype=np.float64)
    attr = rm.attribute_portfolio_returns(
        w, gross_pnl=gross_pnl, fee=fee, slippage=slip, roll_cost=roll_c, equity=equity
    )
    s = attr["summary"]
    assert s["cum_market"] + s["cum_styles_total"] + s["cum_sectors_total"] + s[
        "cum_idio_alpha"
    ] == pytest.approx(s["cum_gross"], abs=1e-5)
    assert s["cum_gross"] - s["cum_fee_drag"] - s["cum_slippage_drag"] == pytest.approx(
        s["cum_net"], abs=1e-5
    )

    # 因果摄动防未来审计: 篡改 T_perturb 之后全部字段，验证 <= T_perturb 完全 bit 等价
    t_perturb = 65
    perturbed_fields = {k: v.copy() for k, v in panel.fields.items()}
    perturbed_aux = {k: v.copy() for k, v in panel.aux_fields.items()}
    rng = np.random.default_rng(999)
    for key, mat in perturbed_fields.items():
        if key != "sector" and mat.dtype.kind == "f":
            mat[t_perturb + 1 :, :] = (
                mat[t_perturb + 1 :, :] * rng.uniform(0.5, 2.0, size=mat[t_perturb + 1 :, :].shape)
                + 50.0
            )
    for key, mat in perturbed_aux.items():
        if mat.dtype.kind == "f" and key in (
            "exec_vwap",
            "exec_vwap_old",
            "settle_raw",
            "adv20_turnover",
        ):
            mat[t_perturb + 1 :, :] = mat[t_perturb + 1 :, :] * 1.7 + 10.0

    perturbed_panel = Panel(
        dates=panel.dates.copy(),
        symbols=list(panel.symbols),
        fields=perturbed_fields,
        mask=panel.mask.copy(),
        labels=panel.labels,
        aux_fields=perturbed_aux,
        meta=dict(panel.meta),
    )
    rm_pert = FuturesRiskModel.fit(perturbed_panel, min_obs=6)
    _, b_nav_pert = compute_equal_weight_benchmark(perturbed_panel)

    np.testing.assert_array_equal(rm.exposures[: t_perturb + 1], rm_pert.exposures[: t_perturb + 1])
    np.testing.assert_array_equal(
        rm.factor_returns[: t_perturb + 1], rm_pert.factor_returns[: t_perturb + 1]
    )
    np.testing.assert_array_equal(
        rm.specific_returns[: t_perturb + 1], rm_pert.specific_returns[: t_perturb + 1]
    )
    np.testing.assert_array_equal(b_nav[: t_perturb + 1], b_nav_pert[: t_perturb + 1])

    x_p, f_p, sv_p = rm_pert.estimate_covariance(t_perturb, lookback=60)
    x_o, f_o, sv_o = rm.estimate_covariance(t_perturb, lookback=60)
    np.testing.assert_array_equal(x_o, x_p)
    np.testing.assert_array_equal(f_o, f_p)
    np.testing.assert_array_equal(sv_o, sv_p)


def test_futures_four_mode_optimizer_rule_lp_qp_custom() -> None:
    """验证 FuturesPortfolioOptimizer 四大模式 (Rule CS/TS, Horizon LP, 14因子 QP, Custom 沙箱)。"""
    panel = _make_multi_sector_futures_panel(n_days=90, seed=21)
    rm = FuturesRiskModel.fit(panel, min_obs=6)
    close = panel.get_field("close")
    alpha_row = -np.nan_to_num((close[-1] / close[-6]) - 1.0, nan=0.0)

    # 1. Rule CS vs TS
    opt_cs = FuturesPortfolioOptimizer(
        FuturesOptimizerConfig(
            mode="rule", strategy_style="cs", max_single_weight=0.12, max_gross_leverage=1.5
        ),
        risk_model=rm,
    )
    res_cs = opt_cs.solve_one_day(alpha_row, panel=panel, t_idx=85)
    assert res_cs.gross_leverage <= 1.5 + 1e-6
    assert np.max(np.abs(res_cs.weights)) <= 0.12 + 1e-6
    assert res_cs.margin_utilization <= 0.50 + 1e-6
    assert abs(res_cs.net_exposure) <= 0.35

    opt_ts = FuturesPortfolioOptimizer(
        FuturesOptimizerConfig(
            mode="rule", strategy_style="ts", max_single_weight=0.15, max_gross_leverage=1.6
        ),
        risk_model=rm,
    )
    res_ts = opt_ts.solve_one_day(np.ones_like(alpha_row), panel=panel, t_idx=85)
    assert res_ts.net_exposure > 0.2

    # 2. Horizon LP
    opt_lp = FuturesPortfolioOptimizer(
        FuturesOptimizerConfig(
            mode="lp",
            strategy_style="cs",
            max_single_weight=0.12,
            max_gross_leverage=1.4,
            max_margin_ratio=0.40,
            net_exposure_min=-0.02,
            net_exposure_max=0.02,
            horizon_enabled=True,
        ),
        risk_model=rm,
    )
    res_lp = opt_lp.solve_one_day(alpha_row, panel=panel, t_idx=85)
    assert res_lp.fallback_level <= 2
    assert res_lp.gross_leverage <= 1.4 + 1e-4
    assert res_lp.margin_utilization <= 0.40 + 1e-4
    assert abs(res_lp.net_exposure) <= 0.05

    # 3. 14 因子 QP + 风格与板块净暴露约束
    opt_qp = FuturesPortfolioOptimizer(
        FuturesOptimizerConfig(
            mode="qp",
            strategy_style="cs",
            risk_aversion=2.0,
            max_single_weight=0.14,
            max_gross_leverage=1.5,
            max_margin_ratio=0.45,
            net_exposure_min=-0.02,
            net_exposure_max=0.02,
            style_bounds={"MOMENTUM": 0.20, "SIZE": 0.25},
            sector_bounds={"农产品": 0.25},
        ),
        risk_model=rm,
    )
    res_qp = opt_qp.solve_one_day(alpha_row, panel=panel, t_idx=85)
    assert res_qp.fallback_level == 1
    assert len(res_qp.style_exposures) == len(FUTURES_STYLE_FACTORS)
    assert len(res_qp.sector_exposures) == len(FUTURES_SECTOR_NAMES)
    mom_item = next(x for x in res_qp.style_exposures if x["factor"] == "MOMENTUM")
    assert mom_item["within_bound"] is True
    agri_item = next(x for x in res_qp.sector_exposures if x["sector"] == "农产品")
    assert agri_item["within_bound"] is True

    # 4. Custom StrategyBase 只读沙箱与有符号 CTA 权重
    custom_src = """
import numpy as np
from factorlib.core.optimizer_base import StrategyBase

class SignedCtaSandboxStrategy(StrategyBase):
    def generate_positions(self, signals, last_hold):
        # 校验只读保护: 尝试写入 dataloader.alpha 必须触发 ValueError
        try:
            self.dataloader.alpha[0] = 999.0
            raise RuntimeError("dataloader.alpha 未启用只读保护")
        except (ValueError, TypeError):
            pass
        assert len(self.dataloader.margin_rates) == len(self.dataloader.symbols)
        assert len(self.dataloader.multipliers) == len(self.dataloader.symbols)
        assert self.dataloader.cov.shape[0] == len(self.dataloader.symbols)
        keys = list(signals.keys()) if hasattr(signals, "keys") else list(signals.index)
        vals = np.array([float(signals[k]) for k in keys], dtype=np.float64)
        signs = np.sign(vals) / max(1, len(keys))
        return dict(zip(keys, signs.tolist()))
"""
    opt_custom = FuturesPortfolioOptimizer(
        FuturesOptimizerConfig(
            mode="custom",
            strategy_style="ts",
            custom_code=custom_src,
            custom_strategy_class="SignedCtaSandboxStrategy",
            max_single_weight=0.15,
            max_gross_leverage=1.5,
        ),
        risk_model=rm,
    )
    res_cust = opt_custom.solve_one_day(alpha_row, panel=panel, t_idx=85)
    assert res_cust.solver_used == "StrategyBase:SignedCtaSandboxStrategy"
    assert np.any(res_cust.weights > 0.0) and np.any(res_cust.weights < 0.0)


def test_futures_export_and_cli_smoke(tmp_path: Path) -> None:
    """验证期货 3-Tab 导出产物合法可运行与 CLI scripts/run_futures_backtest.py 全链路。"""
    sample_body = {
        "data": {
            "version": "v2",
            "start_date": "2022-01-01",
            "end_date": "2024-12-31",
            "asset_class": "commodity",
        },
        "factors": {
            "pool": [
                {
                    "id": 1,
                    "name": "carry",
                    "type": "expression",
                    "code": "ry_ann",
                    "postprocess": [],
                }
            ],
            "current_postprocess": [],
        },
        "predictions": {"method": "direct", "strategy_style": "cs"},
        "positions": {
            "mode": "qp",
            "strategy_style": "cs",
            "max_single_weight": 0.12,
            "max_gross_leverage": 1.8,
        },
        "orders": {
            "exec_clock": "day_open_30m",
            "fee_mode": "realistic",
            "max_margin_ratio": 0.45,
            "initial_capital": 20_000_000,
        },
    }
    yaml_txt = render_futures_backtest_yaml(sample_body)
    parsed_yaml = yaml.safe_load(yaml_txt)
    assert parsed_yaml["market"] == "futures"
    assert parsed_yaml["execution"]["exec_clock"] == "day_open_30m"

    cli_txt = render_futures_cli_command(sample_body)
    assert "scripts/run_futures_backtest.py" in cli_txt
    assert "--pos-mode qp" in cli_txt

    strat_py = render_futures_strategy_py(sample_body)
    ast.parse(strat_py)

    panel = _make_multi_sector_futures_panel(n_days=70, seed=31)
    opt_cust = FuturesPortfolioOptimizer(
        FuturesOptimizerConfig(mode="custom", custom_code=strat_py)
    )
    w_cust, _ = opt_cust.build_weights(panel, np.ones(panel.shape, dtype=np.float64))
    assert w_cust.shape == panel.shape

    # CLI --help 与 --synthetic 执行测试
    help_res = subprocess.run(
        [sys.executable, "scripts/run_futures_backtest.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_res.returncode == 0

    out_dir = tmp_path / "cli_fut_out"
    run_res = subprocess.run(
        [
            sys.executable,
            "scripts/run_futures_backtest.py",
            "--synthetic",
            "--pos-mode",
            "qp",
            "--out-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_res.returncode == 0, run_res.stderr
    assert (out_dir / "metrics.json").exists()
    assert (out_dir / "daily_equity.csv").exists()


def test_futures_closed_loop_all_11_api_routes(tmp_path: Path) -> None:
    """端到端测试 /api/futures/closed-loop/* 全部 11 条 REST/SSE/CSV 路由与目录穿越拦截。"""
    svc = FactorWorkbenchService(
        db_path=tmp_path / "wb_futures.sqlite",
        runs_dir=tmp_path / "runs",
        force_synthetic=True,
        market="futures",
    )
    client = TestClient(create_app(svc))

    # 1. GET /status
    r_st = client.get("/api/futures/closed-loop/status")
    assert r_st.status_code == 200
    st = r_st.json()
    assert st["market"] == "futures"
    assert st["risk_model"]["n_factors"] == 14
    assert len(st["sectors"]) == 7

    # 2. POST /reload (synthetic)
    r_rel = client.post(
        "/api/futures/closed-loop/reload",
        json={"action": "synthetic", "asset_class": "all"},
    )
    assert r_rel.status_code == 200
    assert r_rel.json()["risk_model_ready"] is True

    # 3. POST /predictions (CS & TS)
    pred_body = {
        "data": {"target_label": "y_5", "exec_clock": "default", "use_synthetic": True},
        "method": "direct",
        "strategy_style": "cs",
        "factors": [
            {
                "id": 1,
                "name": "fut_mom",
                "type": "expression",
                "code": "ts_delta(close, 5) / delay(close, 5)",
                "postprocess": [],
            }
        ],
    }
    r_pred = client.post("/api/futures/closed-loop/predictions", json=pred_body)
    assert r_pred.status_code == 200
    pred_json = r_pred.json()
    sig_id = pred_json["signal_id"]
    assert "ts_metrics" in pred_json
    assert len(pred_json["quantiles"]) == 5

    # 4. POST /solve-day
    qp_body = {
        **pred_body,
        "signal_id": sig_id,
        "positions": {
            "mode": "qp",
            "strategy_style": "cs",
            "max_single_weight": 0.15,
            "max_gross_leverage": 1.6,
            "risk_aversion": 1.5,
            "style_bounds": [{"factor": "SIZE", "bound": 0.3}],
        },
        "orders": {
            "exec_clock": "default",
            "initial_capital": 20_000_000,
            "max_margin_ratio": 0.50,
            "fee_mode": "flat",
            "flat_fee_rate": 0.0003,
        },
    }
    r_sd = client.post("/api/futures/closed-loop/solve-day", json=qp_body)
    assert r_sd.status_code == 200
    sd = r_sd.json()
    assert sd["status"] == "ok"
    assert sd["gross_leverage"] <= 1.6 + 1e-3

    # 5. POST /backtest (sync)
    r_bt = client.post("/api/futures/closed-loop/backtest", json=qp_body)
    assert r_bt.status_code == 200
    bt = r_bt.json()
    assert bt["market"] == "futures"
    assert len(bt["attribution"]["factors"]) == 14
    run_folder = bt["run_folder"]

    # 6. GET /runs/{run_id}/daily_equity.csv
    r_csv = client.get(f"/api/futures/closed-loop/runs/{run_folder}/daily_equity.csv")
    assert r_csv.status_code == 200
    assert "text/csv" in r_csv.headers["content-type"]

    # 7. POST /backtest/start + GET /tasks/{task_id} + GET /tasks/{task_id}/stream
    r_start = client.post("/api/futures/closed-loop/backtest/start", json=qp_body)
    assert r_start.status_code == 202
    task_id = r_start.json()["task_id"]

    for _ in range(40):
        r_tk = client.get(f"/api/futures/closed-loop/tasks/{task_id}")
        assert r_tk.status_code == 200
        if r_tk.json()["status"] in ("completed", "failed"):
            break
        time.sleep(0.1)
    assert r_tk.json()["status"] == "completed"

    with client.stream("GET", f"/api/futures/closed-loop/tasks/{task_id}/stream") as sse:
        assert sse.status_code == 200
        chunks = list(sse.iter_lines())
        assert any('"completed"' in c for c in chunks)

    # 8. POST /export
    r_exp = client.post("/api/futures/closed-loop/export", json=qp_body)
    assert r_exp.status_code == 200
    exp = r_exp.json()
    assert "backtest_yaml" in exp and "cli_command" in exp and "strategy_py" in exp
    ast.parse(exp["strategy_py"])

    # 9. GET /strategy-source + path traversal rejection
    r_bad = client.get(
        "/api/futures/closed-loop/strategy-source", params={"path": "../../etc/passwd"}
    )
    assert r_bad.status_code == 400
    r_good = client.get(
        "/api/futures/closed-loop/strategy-source",
        params={"path": "python/factorlib/markets/futures/strategy_export.py"},
    )
    assert r_good.status_code == 200
    assert "ExportedFuturesStrategy" in r_good.json()["code"]


def test_futures_p0_realized_attribution_and_regularized_wls(tmp_path: Path) -> None:
    """P0-1: 验证 14 因子 WLS 自适应岭正则稳定性，以及 Stage 6 使用真实离散持仓权重归因。"""
    panel = create_synthetic_futures_panel(n_days=90, seed=77)
    rm = FuturesRiskModel.fit(panel)
    assert np.all(np.isfinite(rm.factor_returns))
    assert float(np.max(np.abs(rm.factor_returns))) <= 0.50 + 1e-12

    svc = FactorWorkbenchService(
        db_path=tmp_path / "wb_fut_p0_attr.sqlite",
        runs_dir=tmp_path / "runs",
        force_synthetic=True,
        market="futures",
    )
    client = TestClient(create_app(svc))
    bt_body = {
        "data": {"target_label": "y_5", "exec_clock": "default", "use_synthetic": True},
        "method": "direct",
        "strategy_style": "cs",
        "factors": [
            {
                "id": 1,
                "name": "carry_cs",
                "type": "expression",
                "code": "cs_zscore(ry_ann)",
                "postprocess": [],
            }
        ],
        "positions": {
            "mode": "rule",
            "strategy_style": "cs",
            "max_single_weight": 0.15,
            "max_gross_leverage": 1.6,
        },
        "orders": {
            "exec_clock": "default",
            "initial_capital": 20_000_000,
            "max_margin_ratio": 0.50,
            "fee_mode": "flat",
            "flat_fee_rate": 0.0003,
        },
    }
    r_bt = client.post("/api/futures/closed-loop/backtest", json=bt_body)
    assert r_bt.status_code == 200
    bt = r_bt.json()
    assert bt["attribution"]["summary"]["attribution_weight_basis"] == "realized_positions"


def test_futures_p0_clock_liquidity_and_one_lot_filter() -> None:
    """P0-2: 验证执行时钟 20 日有量率门槛与单手名义价值超限过滤严格剔除不可交易品种。"""
    base = create_synthetic_futures_panel(n_days=60, seed=19)
    T, N = base.shape
    exec_vol = np.full((T, N), 500.0, dtype=np.float64, order="F")
    exec_vol[:, 0] = 0.0  # 品种 0 在 session_open_30m 全程无成交量

    settle_raw = np.full((T, N), 3000.0, dtype=np.float64, order="F")
    mult = np.full((T, N), 10.0, dtype=np.float64, order="F")
    mult[:, 1] = 50_000.0  # 品种 1 单手名义 = 1.5e8 >> 2e7 * 0.15 * 1.25

    aux = dict(base.aux_fields)
    aux["exec_volume_session_open"] = exec_vol
    aux["settle_raw"] = settle_raw
    aux["multiplier"] = mult

    panel = Panel(
        dates=base.dates,
        symbols=list(base.symbols),
        fields=dict(base.fields),
        mask=base.mask,
        labels=dict(base.labels),
        aux_fields=aux,
        meta=dict(base.meta),
    )

    scores = np.broadcast_to(np.linspace(-1.0, 1.0, N, dtype=np.float64), (T, N)).copy(order="F")
    opt = FuturesPortfolioOptimizer(
        FuturesOptimizerConfig(
            mode="rule",
            strategy_style="cs",
            max_single_weight=0.15,
            max_gross_leverage=1.5,
            min_exec_volume_20d_rate=0.80,
            min_lot_capital=20_000_000.0,
        )
    )
    weights, meta = opt.build_weights(panel, scores, exec_clock="session_open_30m")
    assert np.allclose(weights[:, 0], 0.0)
    assert np.allclose(weights[:, 1], 0.0)
    assert meta["filtered_illiquid_count"] > 0
    assert meta["filtered_oversized_lot_count"] > 0


def test_futures_p0_transparent_ml_lgbm_and_dl_rejection(tmp_path: Path) -> None:
    """P0-4: 验证 Stage 3 DL 无预测表时拒绝静默线性降级，LightGBM 走真实树模型合成。"""
    svc = FactorWorkbenchService(
        db_path=tmp_path / "wb_fut_p0_ml.sqlite",
        runs_dir=tmp_path / "runs",
        force_synthetic=True,
        market="futures",
    )
    client = TestClient(create_app(svc))
    factors = [
        {
            "id": 1,
            "name": "mom5",
            "type": "expression",
            "code": "ts_delta(close, 5) / delay(close, 5)",
            "postprocess": [],
        },
        {
            "id": 2,
            "name": "carry_cs",
            "type": "expression",
            "code": "cs_zscore(ry_ann)",
            "postprocess": [],
        },
    ]

    r_dl = client.post(
        "/api/futures/closed-loop/predictions",
        json={
            "data": {"target_label": "y_5", "exec_clock": "default", "use_synthetic": True},
            "method": "dl",
            "strategy_style": "cs",
            "factors": factors,
            "dl": {"arch": "st_attention", "pred_parquet": ""},
        },
    )
    assert r_dl.status_code == 400
    assert "run_dl.py" in str(r_dl.json())

    r_ml = client.post(
        "/api/futures/closed-loop/predictions",
        json={
            "data": {"target_label": "y_5", "exec_clock": "default", "use_synthetic": True},
            "method": "ml",
            "strategy_style": "cs",
            "factors": factors,
            "ml": {
                "model": "LightGBM",
                "target_label": "y_5",
                "purge": "5 / 5",
                "pred_parquet": "",
            },
        },
    )
    assert r_ml.status_code == 200
    ml_json = r_ml.json()
    assert "LightGBM" in ml_json["source"]
    assert np.isfinite(ml_json["rank_ic"])
