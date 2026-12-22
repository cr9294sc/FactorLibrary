"""期货时序 CTA 策略库单元测试与严格反前视摄动审计 (tests/python/test_futures_cta_strategies.py)。"""

from __future__ import annotations

import numpy as np
from factorlib.core.panel import Panel
from factorlib.core.synthetic import create_synthetic_futures_panel
from factorlib.markets.futures.backtest import run_futures_backtest_pipeline
from factorlib.markets.futures.cta_strategies import (
    BlendedFuturesCtaStrategy,
    GeneralizedMemberHoldingsStrategy,
    MultiHorizonTrendCtaStrategy,
    apply_causal_roll_buffer,
    evaluate_strategy_causally,
)
from factorlib.markets.futures.member_signals import ALL_MEMBER_SIGNAL_FIELDS
from factorlib.markets.futures.optimizer import (
    FuturesOptimizerConfig,
    FuturesPortfolioOptimizer,
)
from factorlib.markets.futures.risk_model import FuturesRiskModel


def _make_rich_synthetic_futures_panel(
    n_days: int = 180,
    seed: int = 2026,
    *,
    nan_rate: float = 0.0,
) -> Panel:
    base = create_synthetic_futures_panel(n_days=n_days, seed=seed)
    T, N = base.shape
    rng = np.random.default_rng(seed + 17)
    custom_syms = ["IH", "IF", "T", "TL", "AG", "CU", "RB", "M", "MA", "SC"][:N]

    fields = {k: np.asfortranarray(v.copy(), dtype=np.float64) for k, v in base.fields.items()}
    aux = {k: np.asfortranarray(v.copy(), dtype=np.float64) for k, v in base.aux_fields.items()}

    # 注入期限结构、仓单、分钟微结构与会员持仓扩展字段
    fields["ry_ann"] = np.asfortranarray(rng.normal(0.02, 0.12, size=(T, N)))
    fields["ry_main_sub"] = fields["ry_ann"].copy() * 0.25
    fields["wh_chg5"] = np.asfortranarray(rng.normal(0.0, 0.08, size=(T, N)))
    fields["wh_z60"] = np.asfortranarray(rng.normal(0.0, 1.2, size=(T, N)))
    fields["rv_up"] = np.asfortranarray(np.abs(rng.normal(0.008, 0.004, size=(T, N))))
    fields["rv_down"] = np.asfortranarray(np.abs(rng.normal(0.008, 0.004, size=(T, N))))
    fields["spread_night_day"] = np.asfortranarray(rng.normal(0.0, 0.006, size=(T, N)))
    for col in ALL_MEMBER_SIGNAL_FIELDS:
        if "slope" in col or "c3" in col:
            fields[col] = np.asfortranarray(rng.normal(0.0, 60.0, size=(T, N)))
        else:
            fields[col] = np.asfortranarray(np.clip(rng.normal(0.0, 0.4, size=(T, N)), -1.0, 1.0))

    # 补充 days_to_expiry 与周期性换月日
    dte = np.full((T, N), 60.0, dtype=np.float64, order="F")
    roll_flag = np.zeros((T, N), dtype=np.float64, order="F")
    for t in range(T):
        rem = 45 - (t % 45)
        dte[t, :] = float(rem + 15)
        if t > 0 and (t % 45) == 0:
            roll_flag[t, :] = 1.0
    aux["days_to_expiry"] = dte
    aux["is_roll"] = roll_flag
    aux["exec_vwap_day_open"] = np.asfortranarray(aux["exec_vwap"].copy())
    aux["exec_vwap_old_day_open"] = np.asfortranarray(aux["exec_vwap_old"].copy())
    aux["settle_raw"] = np.asfortranarray(fields["settle"].copy())
    aux["margin_rate"] = np.asfortranarray(np.full((T, N), 0.12, dtype=np.float64, order="F"))
    aux["multiplier"] = np.asfortranarray(np.full((T, N), 10.0, dtype=np.float64, order="F"))

    if nan_rate > 0.0:
        for fn in ("ry_ann", "wh_z60", "wh_chg5", "mr_crowd1", "mr_crowd3", "mr_c3_20", "rv_up"):
            arr = fields[fn].copy()
            drop = rng.random(size=(T, N)) < nan_rate
            arr[drop] = np.nan
            fields[fn] = np.asfortranarray(arr)

    return Panel(
        dates=base.dates,
        symbols=custom_syms,
        fields=fields,
        mask=base.mask,
        labels=base.labels,
        aux_fields=aux,
        meta=dict(base.meta),
    )


def test_cta_strategies_sandbox_and_solve_day_equivalence() -> None:
    """验证三大 CTA 策略可通过 StrategyBase 沙箱运行，且单日 solve_one_day 与批量评估严格等价。"""
    panel = _make_rich_synthetic_futures_panel(n_days=160, seed=11)
    T, N = panel.shape
    rm = FuturesRiskModel.fit(panel, exec_clock="day_open_30m")

    strategy_code = (
        "from factorlib.markets.futures.cta_strategies import "
        "GeneralizedMemberHoldingsStrategy, MultiHorizonTrendCtaStrategy, BlendedFuturesCtaStrategy\n"
    )
    configs = [
        (
            GeneralizedMemberHoldingsStrategy,
            "GeneralizedMemberHoldingsStrategy",
            {"quantile_window": 40, "min_obs": 15, "sizing_mode": "inv_vol_simple"},
        ),
        (
            MultiHorizonTrendCtaStrategy,
            "MultiHorizonTrendCtaStrategy",
            {
                "tsmom_horizons": (10, 20, 40),
                "ema_pairs": ((5, 15), (10, 30)),
                "donchian_windows": (15, 30),
                "use_carry_filter": True,
                "use_inventory_filter": True,
                "use_micro_crowd_filter": True,
                "crowd_quantile_window": 40,
                "sizing_mode": "vol_target_lw_rp",
                "cov_lookback": 40,
            },
        ),
        (
            BlendedFuturesCtaStrategy,
            "BlendedFuturesCtaStrategy",
            {
                "trend_weight": 0.70,
                "member_weight": 0.30,
                "trend_config": {
                    "tsmom_horizons": (10, 20, 40),
                    "ema_pairs": ((5, 15),),
                    "donchian_windows": (15,),
                    "use_carry_filter": True,
                    "use_inventory_filter": True,
                    "use_micro_crowd_filter": True,
                    "crowd_quantile_window": 40,
                },
                "member_config": {"quantile_window": 40, "min_obs": 15},
                "sizing_mode": "vol_target_lw_rp",
                "cov_lookback": 40,
            },
        ),
    ]

    scores = np.ones((T, N), dtype=np.float64, order="F")
    for cls_obj, cls_name, cfg in configs:
        w_fast = evaluate_strategy_causally(
            cls_obj,
            cfg,
            panel,
            exec_clock="day_open_30m",
            risk_model=rm,
            max_single_weight=0.15,
            max_gross_leverage=2.0,
            max_margin_ratio=0.45,
        )
        assert w_fast.shape == (T, N)
        assert np.all(np.isfinite(w_fast))

        opt = FuturesPortfolioOptimizer(
            FuturesOptimizerConfig(
                mode="custom",
                strategy_style="ts",
                max_single_weight=0.15,
                max_gross_leverage=2.0,
                max_margin_ratio=0.45,
                custom_code=strategy_code,
                custom_strategy_class=cls_name,
                custom_config=cfg,
            ),
            risk_model=rm,
        )
        # 抽检多个截面的 solve_one_day 与批量评估结果严格一致 (< 1e-10)
        for t_check in (50, 95, 145):
            res_day = opt.solve_one_day(
                scores[t_check],
                panel=panel,
                t_idx=t_check,
                w_prev=w_fast[t_check - 1],
                risk_model=rm,
                exec_clock="day_open_30m",
            )
            np.testing.assert_allclose(res_day.weights, w_fast[t_check], atol=1e-10)


def test_cta_strategies_anti_lookahead_perturbation() -> None:
    """严格反前视摄动测试：篡改 t > t_cut 所有未来行情与基本面字段，历史权重 bit 等价。"""
    panel_base = _make_rich_synthetic_futures_panel(n_days=150, seed=42)
    T, N = panel_base.shape
    t_cut = 100

    fields_pert = {k: np.asfortranarray(v.copy()) for k, v in panel_base.fields.items()}
    aux_pert = {k: np.asfortranarray(v.copy()) for k, v in panel_base.aux_fields.items()}
    rng = np.random.default_rng(999)

    for k, mat in fields_pert.items():
        if k in ("sector", "in_universe_mask", "limit_mask", "listed_days"):
            continue
        arr = mat.copy()
        if arr.ndim == 2:
            arr[t_cut + 1 :, :] = arr[t_cut + 1 :, :] * 3.7 + rng.normal(
                5.0, 2.0, size=(T - t_cut - 1, N)
            )
            fields_pert[k] = np.asfortranarray(arr)
    for k in (
        "exec_vwap",
        "exec_vwap_old",
        "exec_vwap_day_open",
        "exec_vwap_old_day_open",
        "settle_raw",
        "days_to_expiry",
        "is_roll",
    ):
        arr = aux_pert[k].copy()
        if k == "is_roll":
            arr[t_cut + 1 :, :] = 1.0
        else:
            arr[t_cut + 1 :, :] = np.abs(arr[t_cut + 1 :, :] * 2.5 + 10.0)
        aux_pert[k] = np.asfortranarray(arr)

    panel_pert = Panel(
        dates=panel_base.dates,
        symbols=panel_base.symbols,
        fields=fields_pert,
        mask=panel_base.mask,
        labels=panel_base.labels,
        aux_fields=aux_pert,
        meta=dict(panel_base.meta),
    )

    cfg = {
        "trend_weight": 0.70,
        "member_weight": 0.30,
        "trend_config": {
            "tsmom_horizons": (10, 20, 40),
            "ema_pairs": ((5, 15),),
            "donchian_windows": (15,),
            "use_carry_filter": True,
            "use_inventory_filter": True,
            "use_micro_crowd_filter": True,
            "crowd_quantile_window": 40,
        },
        "member_config": {"quantile_window": 40, "min_obs": 15},
        "sizing_mode": "vol_target_lw_rp",
        "cov_lookback": 40,
    }
    w_base = evaluate_strategy_causally(
        BlendedFuturesCtaStrategy,
        cfg,
        panel_base,
        exec_clock="day_open_30m",
        rebalance_buffer=0.01,
        roll_buffer_dte=35.0,
        roll_buffer_mult=2.5,
    )
    w_pert = evaluate_strategy_causally(
        BlendedFuturesCtaStrategy,
        cfg,
        panel_pert,
        exec_clock="day_open_30m",
        rebalance_buffer=0.01,
        roll_buffer_dte=35.0,
        roll_buffer_mult=2.5,
    )
    np.testing.assert_array_equal(w_base[: t_cut + 1], w_pert[: t_cut + 1])

    # 同时独立校验 apply_causal_roll_buffer 自身不会引入未来信息
    raw_b = evaluate_strategy_causally(
        MultiHorizonTrendCtaStrategy,
        cfg["trend_config"],
        panel_base,
        exec_clock="day_open_30m",
        rebalance_buffer=0.0,
    )
    raw_p = evaluate_strategy_causally(
        MultiHorizonTrendCtaStrategy,
        cfg["trend_config"],
        panel_pert,
        exec_clock="day_open_30m",
        rebalance_buffer=0.0,
    )
    np.testing.assert_array_equal(raw_b[: t_cut + 1], raw_p[: t_cut + 1])
    buf_b = apply_causal_roll_buffer(raw_b, panel_base, exec_clock="day_open_30m")
    buf_p = apply_causal_roll_buffer(raw_p, panel_pert, exec_clock="day_open_30m")
    np.testing.assert_array_equal(buf_b[: t_cut + 1], buf_p[: t_cut + 1])


def test_cta_nan_robustness_constraints_and_attribution_identity() -> None:
    """验证高缺失率下的约束合规性以及 14 因子归因加性闭合 (< 1e-9)。"""
    panel = _make_rich_synthetic_futures_panel(n_days=140, seed=77, nan_rate=0.35)
    max_sw = 0.12
    max_gl = 1.60
    max_mr = 0.40
    margin_safety = 1.10

    cfg = {
        "trend_weight": 0.65,
        "member_weight": 0.35,
        "trend_config": {
            "tsmom_horizons": (10, 20),
            "ema_pairs": ((5, 15),),
            "donchian_windows": (15,),
            "use_carry_filter": True,
            "use_inventory_filter": True,
            "use_micro_crowd_filter": True,
            "crowd_quantile_window": 30,
        },
        "member_config": {"quantile_window": 30, "min_obs": 10},
        "sizing_mode": "vol_target_lw_rp",
        "cov_lookback": 35,
        "max_single_weight": max_sw,
        "max_gross_leverage": max_gl,
        "max_margin_ratio": max_mr,
        "margin_safety_multiplier": margin_safety,
    }
    w = evaluate_strategy_causally(
        BlendedFuturesCtaStrategy,
        cfg,
        panel,
        exec_clock="day_open_30m",
        max_single_weight=max_sw,
        max_gross_leverage=max_gl,
        max_margin_ratio=max_mr,
        margin_safety_multiplier=margin_safety,
        rebalance_buffer=0.008,
    )
    assert np.all(np.isfinite(w))
    assert float(np.max(np.abs(w))) <= max_sw + 1e-9
    assert float(np.max(np.sum(np.abs(w), axis=1))) <= max_gl + 1e-9
    mr_mat = np.asarray(panel.get_any_field("margin_rate"), dtype=np.float64)
    margin_used_ratio = np.sum(np.abs(w) * mr_mat * margin_safety, axis=1)
    assert float(np.max(margin_used_ratio)) <= max_mr + 1e-9

    # 14 因子归因加性闭合校验
    res = run_futures_backtest_pipeline(panel, w)
    rm = FuturesRiskModel.fit(panel, exec_clock="day_open_30m")
    attr = rm.attribute_portfolio_returns(
        w,
        gross_pnl=res.gross_pnl,
        fee=res.fee,
        slippage=res.slippage,
        roll_cost=res.roll_cost,
        equity=res.equity,
    )
    s = attr["summary"]
    recon = s["cum_market"] + s["cum_styles_total"] + s["cum_sectors_total"] + s["cum_idio_alpha"]
    assert abs(s["cum_gross"] - recon) < 1e-4  # summary 保留 6 位小数
    # 日度数组精度检查 (< 1e-12)
    daily_recon = np.sum(attr["daily_factor_attr"], axis=1) + attr["daily_idio_alpha"]
    prev_e = np.maximum(res.equity[:-1], 1.0)
    gross_ret = np.concatenate([[0.0], res.gross_pnl[1:] / prev_e])
    np.testing.assert_allclose(daily_recon, gross_ret, atol=1e-12)
