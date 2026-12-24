"""Phase 3 P1-1/P1-2 集成测试：`StocksProfile` 的 Barra 凸优化组合构建与双费率/漂移闭环接线。

覆盖：
1. `configs/stocks/{backtest,barra}.yaml` 的嵌套优化器配置解析与拍平；
2. `StocksProfile.build_weights` 在 `mode='quantile'` 与 `mode='barra_qp'` 下的分发；
3. `barra_qp` 端到端约束（满仓/纯多头/单票上限/换手上限）与 Fortran 布局；
4. `reserve_cash` 现金预留归一化与 `PositionDriftTracker` 漂移闭环；
5. 双费率模式（`fee_mode` 切换）在执行层的端到端差异。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from factorlib.core.backtest import BacktestResult
from factorlib.core.errors import ConfigError, DataAlignmentError
from factorlib.core.panel import Panel
from factorlib.markets.stocks.backtest import (
    run_stock_backtest_pipeline,
    run_stock_closed_loop_backtest,
)
from factorlib.markets.stocks.barra import BarraRiskModelStore, attribute_stock_backtest_result
from factorlib.markets.stocks.config import (
    StockBacktestConfig,
    StockExecutionConfig,
    StockFeesConfig,
    StockPortfolioConfig,
    load_stock_backtest_config,
    load_stock_barra_config,
    load_stock_fees_config,
)
from factorlib.markets.stocks.optimizer import (
    BarraOptimizerConfig,
    BarraPortfolioOptimizer,
    PositionDriftTracker,
    drift_positions,
    realized_weights_from_ledger,
)
from factorlib.markets.stocks.profile import StocksProfile, normalize_optimizer_config

ROOT = Path(__file__).resolve().parents[2]


def _make_barra_panel(T: int = 24, N: int = 40, seed: int = 11) -> Panel:
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0005, 0.02, size=(T, N))
    close = np.cumprod(1.0 + ret, axis=0) * 10.0
    fields: dict[str, np.ndarray] = {
        "c2c_ret": np.asfortranarray(ret),
        "close_hfq": np.asfortranarray(close),
        "open_adj": np.asfortranarray(close * 0.998),
        "mkt_cap": np.asfortranarray(np.abs(rng.lognormal(mean=24.0, sigma=1.0, size=(T, N)))),
        "barra_industry": np.asfortranarray(rng.integers(1, 5, size=(T, N)).astype(np.float64)),
        "in_universe_mask": np.asfortranarray(np.ones((T, N))),
        "limit_mask": np.asfortranarray(np.ones((T, N))),
    }
    for name in (
        "beta",
        "btop",
        "earnyild",
        "growth",
        "leverage",
        "liquidty",
        "momentum",
        "resvol",
        "size",
        "sizenl",
    ):
        fields[f"barra_{name}"] = np.asfortranarray(rng.normal(0.0, 1.0, size=(T, N)))
    mask = np.ones((T, N), dtype=bool, order="F")
    labels = {"y_1": np.asfortranarray(rng.normal(0.0, 0.02, size=(T, N)))}
    return Panel(
        dates=np.array([f"2024{1 + i // 28:02d}{1 + i % 28:02d}" for i in range(T)]),
        symbols=[f"S{j:03d}" for j in range(N)],
        fields=fields,
        mask=mask,
        labels=labels,
        aux_fields={"is_suspended": np.asfortranarray(np.zeros((T, N)))},
        meta={"market": "stocks", "capabilities": {"has_barra_exposures": True}},
    )


@pytest.fixture
def profile_no_risk_store(monkeypatch: pytest.MonkeyPatch) -> StocksProfile:
    """构造不依赖磁盘风险库的 profile（保证单测hermetic）。"""
    prof = StocksProfile(root=ROOT)
    monkeypatch.setattr(prof, "load_risk_model", lambda *a, **k: None)
    from factorlib.markets.stocks.config import StockBarraConfig

    monkeypatch.setattr(prof, "barra_config", lambda: StockBarraConfig(risk_store_dir=None))
    return prof


# ------------------------------------------------------------------------------
# 1. 配置解析
# ------------------------------------------------------------------------------


def test_backtest_yaml_optimizer_section_flattened() -> None:
    bt = load_stock_backtest_config(ROOT / "configs" / "stocks" / "backtest.yaml")
    assert bt.portfolio.mode in ("quantile", "barra_qp")
    assert "objective" in bt.portfolio.optimizer
    assert "solver" in bt.portfolio.optimizer
    assert not hasattr(bt, "strategy")

    flat = normalize_optimizer_config(bt.portfolio.optimizer, bt)
    assert flat["risk_aversion"] == pytest.approx(2.5)
    assert flat["trade_penalty_scale"] == 1.0
    assert flat["max_single_weight"] == pytest.approx(0.03)
    assert flat["style_deviation_overrides"] == {"SIZE": 0.15, "BETA": 0.20}
    assert flat["solver_priority"] == ["MOSEK", "CLARABEL"]
    assert not {"horizon_mode", "discount", "turnover_penalty"}.intersection(flat)
    assert flat["benchmark_weight_mode"] == "constituent"
    assert flat["benchmark_weights_path"] is None
    assert flat["shaper"]["memory"] == 0.75
    assert flat["persistence"] == 0.35
    assert BarraOptimizerConfig.from_dict(flat) == BarraOptimizerConfig.from_dict(
        bt.portfolio.optimizer
    )
    assert flat["asymmetric_trade_penalty"] == (1.0, 0.45)
    assert flat["shaper"]["ind_neutral_weight"] == pytest.approx(0.42)
    assert flat["shaper"]["power"] == pytest.approx(1.8)
    assert flat["risk_guard"]["enabled"] is True
    assert flat["risk_guard"]["lookback_days"] == 10


def test_barra_yaml_contract() -> None:
    cfg = load_stock_barra_config(ROOT / "configs" / "stocks" / "barra.yaml", root=ROOT)
    assert cfg.risk_dataset == "barra"
    assert cfg.return_clock == "vwap_open_30m"
    assert len(cfg.style_factors) == 10
    assert cfg.industry_field == "barra_industry"
    assert cfg.min_eigenvalue == pytest.approx(1e-10)
    assert cfg.idiosyncratic_mode == "auto"


def test_portfolio_mode_validation() -> None:
    with pytest.raises(ValueError, match="mode"):
        StockPortfolioConfig(mode="invalid")
    with pytest.raises(ValueError, match="optimizer"):
        StockPortfolioConfig(mode="barra_qp", optimizer={})


# ------------------------------------------------------------------------------
# 2. build_weights 分发与 barra_qp 约束
# ------------------------------------------------------------------------------


def test_build_weights_quantile_mode_unchanged(profile_no_risk_store: StocksProfile) -> None:
    panel = _make_barra_panel()
    rng = np.random.default_rng(3)
    scores = rng.normal(size=panel.shape)
    cfg = StockPortfolioConfig(mode="quantile", top_quantile=0.2, max_single_weight=0.1)
    w = profile_no_risk_store.build_weights(
        scores=scores, returns=np.zeros_like(scores), mask=panel.mask, config=cfg, panel=panel
    )
    assert w.shape == panel.shape
    assert w.flags.f_contiguous
    assert np.all(w >= -1e-12)
    row_sums = w.sum(axis=1)
    # 分位等权基线在单票上限约束下不强制满仓（Top20% × 上限 0.1 = 0.8）
    assert np.all(row_sums > 0.0)
    assert np.all(row_sums <= 1.0 + 1e-6)


def test_build_weights_barra_qp_clarabel(profile_no_risk_store: StocksProfile) -> None:
    panel = _make_barra_panel()
    rng = np.random.default_rng(5)
    scores = rng.normal(size=panel.shape)
    bt = load_stock_backtest_config(ROOT / "configs" / "stocks" / "backtest.yaml")
    cfg = StockPortfolioConfig(
        mode="barra_qp",
        top_quantile=bt.portfolio.top_quantile,
        max_single_weight=bt.portfolio.max_single_weight,
        optimizer={
            **bt.portfolio.optimizer,
            "benchmark_weight_mode": "mkt_cap_proxy",
            "solver": {"priority": ["CLARABEL"]},
        },
    )
    w = profile_no_risk_store.build_weights(
        scores=scores,
        returns=np.zeros_like(scores),
        mask=panel.mask,
        config=cfg,
        panel=panel,
    )
    assert w.shape == panel.shape
    assert w.flags.f_contiguous
    assert np.all(np.isfinite(w))
    assert np.all(w >= -1e-12)
    cap = float(cfg.optimizer["constraints"]["max_single_weight"])
    assert np.all(w <= cap + 1e-9)
    assert np.all(w.sum(axis=1) <= 1.0 + 1e-9)


def test_build_weights_barra_qp_requires_panel(profile_no_risk_store: StocksProfile) -> None:
    cfg = StockPortfolioConfig(mode="barra_qp", optimizer={"objective": {"risk_aversion": 1.0}})
    with pytest.raises(ValueError, match="必须提供 panel"):
        profile_no_risk_store.build_weights(
            scores=np.zeros((3, 4)),
            returns=np.zeros((3, 4)),
            mask=np.ones((3, 4), dtype=bool),
            config=cfg,
            panel=None,
        )


# ------------------------------------------------------------------------------
# 3. 漂移闭环
# ------------------------------------------------------------------------------


def test_drift_positions_reserve_cash_normalization() -> None:
    prev = np.array([0.5, 0.3, 0.2])
    exec_p = np.array([10.0, 20.0, 5.0])
    close_p = np.array([11.0, 18.0, 5.0])
    drifted = drift_positions(prev, exec_p, close_p, reserve_cash=0.9)
    raw = prev * (close_p / exec_p)
    expected = 0.9 * raw / raw.sum()
    np.testing.assert_allclose(drifted, expected, rtol=1e-12)
    assert drifted.sum() == pytest.approx(0.9)

    # 价格缺失/非正的标的不参与漂移
    close_bad = np.array([np.nan, 18.0, 5.0])
    drifted_bad = drift_positions(prev, exec_p, close_bad, reserve_cash=1.0)
    assert np.isfinite(drifted_bad).all()
    assert drifted_bad.sum() == pytest.approx(1.0)


def test_position_drift_tracker_last_hold() -> None:
    tracker = PositionDriftTracker(reserve_cash=0.9)
    w0 = np.array([0.4, 0.35, 0.25])
    tracker.update(w0, np.array([10.0, 20.0, 5.0]), np.array([10.0, 20.0, 5.0]))
    # 首日价格无变动，仅做 reserve_cash 归一化（0.9 × w0）
    assert tracker.last_hold is not None
    np.testing.assert_allclose(tracker.last_hold, 0.9 * w0, rtol=1e-12)
    assert tracker.last_hold.sum() == pytest.approx(0.9)

    tracker.update(
        np.array([0.5, 0.3, 0.2]),
        np.array([11.0, 19.0, 5.5]),
        np.array([12.0, 18.0, 5.0]),
    )
    assert tracker.last_hold is not None
    assert tracker.last_hold.sum() == pytest.approx(0.9)
    assert np.all(tracker.last_hold >= 0.0)


# ------------------------------------------------------------------------------
# 4. 双费率模式执行层
# ------------------------------------------------------------------------------


def _fees(fee_mode: str, fee_rate: float = 0.003) -> StockFeesConfig:
    return StockFeesConfig(fee_mode=fee_mode, fee_rate=fee_rate)


def _exec_cfg() -> StockBacktestConfig:
    return StockBacktestConfig(execution=StockExecutionConfig(lot_size=100, reserve_cash=0.9))


def test_fee_mode_config_contract() -> None:
    asym = load_stock_fees_config(ROOT / "configs" / "stocks" / "fees.yaml")
    assert asym.fee_mode == "asymmetric"
    assert asym.effective_flat_fee_rate == 0.0
    flat = _fees("flat", 0.003)
    assert flat.effective_flat_fee_rate == pytest.approx(0.003)

    with pytest.raises(ValueError, match="fee_mode"):
        StockFeesConfig(fee_mode="invalid")
    with pytest.raises(ValueError, match="fee_rate"):
        StockFeesConfig(fee_mode="flat", fee_rate=0.0)


def test_backtest_dual_fee_mode_divergence() -> None:
    T, N = 4, 3
    weights = np.zeros((T, N), dtype=np.float64, order="F")
    weights[:, 0] = 0.5
    weights[:, 1] = 0.3
    weights[:, 2] = 0.2
    rng = np.random.default_rng(9)
    exec_p = np.asfortranarray(10.0 + rng.normal(0.0, 0.2, size=(T, N)))
    close_p = np.asfortranarray(exec_p * 1.001)
    # 第 1 日空仓 → 第 1 日权重（row0）不触发交易；第 2 日买入（row1），
    # 第 3 日清仓（row2=0）以产生卖出印花税
    weights[0, :] = 0.0
    weights[2, :] = 0.0
    weights[3, :] = 0.0
    fields = {
        "open_adj": exec_p,
        "close_hfq": close_p,
        "is_suspended": np.asfortranarray(np.zeros((T, N))),
        "can_buy_mask": np.asfortranarray(np.ones((T, N))),
        "can_sell_mask": np.asfortranarray(np.ones((T, N))),
    }
    panel = Panel(
        dates=np.array([f"2024010{i}" for i in range(1, T + 1)]),
        symbols=["A", "B", "C"],
        fields=fields,
        mask=np.ones((T, N), dtype=bool, order="F"),
        labels={},
        aux_fields={
            "is_suspended": fields["is_suspended"],
            "can_buy_mask": fields["can_buy_mask"],
            "can_sell_mask": fields["can_sell_mask"],
        },
        meta={"market": "stocks", "capabilities": {"has_directional_limit": True}},
    )

    res_asym = run_stock_backtest_pipeline(
        panel=panel,
        weights=weights,
        config=_exec_cfg(),
        fees=_fees("asymmetric"),
        benchmark_mode="absolute",
    )
    res_flat = run_stock_backtest_pipeline(
        panel=panel,
        weights=weights,
        config=_exec_cfg(),
        fees=_fees("flat", 0.003),
        benchmark_mode="absolute",
    )
    assert res_asym.extras["fee_mode"] == "asymmetric"
    assert res_flat.extras["fee_mode"] == "flat"
    assert res_asym.extras["reserve_cash"] == pytest.approx(0.9)
    # flat 模式：印花税恒为 0，且费用严格对称
    assert float(np.sum(np.abs(res_flat.extras["tax"]))) == pytest.approx(0.0)
    assert float(res_asym.metrics["total_tax"]) > 0.0
    # flat 0.003 双边费率显著高于默认非对称税费（万 1 佣金 + 万 5 印花税）
    assert float(res_flat.metrics["total_fees"]) > float(res_asym.metrics["total_fees"])
    # 净值恒等式不受费率模式影响
    for res in (res_asym, res_flat):
        for d in range(1, T):
            assert abs(res.equity[d] - (res.equity[d - 1] + res.net_pnl[d])) < 1e-6


@pytest.mark.parametrize(
    "key",
    [
        "horizon_mode",
        "discount",
        "turnover_penalty",
        "forecast",
        "risk_aversoin",
        "strategy",
        "factorsim_match",
    ],
)
def test_optimizer_rejects_invalid_settings(key: str) -> None:
    for raw in (
        {key: 1},
        *(
            {section: {key: 1}}
            for section in ("objective", "constraints", "solver", "guard", "shaper", "risk_guard")
        ),
    ):
        for parse in (normalize_optimizer_config, BarraOptimizerConfig.from_dict):
            with pytest.raises(ConfigError, match=key):
                parse(raw)


def test_optimizer_paths_and_parameters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    profile = StocksProfile(root=tmp_path)
    panel = _make_barra_panel(T=2, N=2)
    license_file = tmp_path / "test.lic"
    license_file.touch()
    (tmp_path / "risk").mkdir()
    (tmp_path / "risk/store.json").touch()
    (tmp_path / "custom.yaml").write_text("risk_store_dir: risk\n")
    loaded = []

    def load_store(version: str, *, risk_store_dir: Path) -> None:
        loaded.append((version, risk_store_dir))

    monkeypatch.setattr(profile, "load_risk_model", load_store)
    monkeypatch.setenv("MOSEKLM_LICENSE_FILE", "previous")
    pl.DataFrame(
        {
            "trading_date": ["2024-01-02", "2024-01-01", "2024-01-02"],
            "symbol": ["S001", "S000", "S000"],
            "weight": [0.7, 1.0, 0.3],
        }
    ).write_parquet(tmp_path / "weights.parquet")
    cfg = StockPortfolioConfig(
        mode="barra_qp",
        optimizer={
            "barra_config": "custom.yaml",
            "benchmark_weight_mode": "constituent",
            "benchmark_weights_path": "weights.parquet",
            "shaper": {"memory": 0.2},
            "constraints": {"max_daily_turnover": 0.23},
            "guard": {
                "adaptive_stress_guard": False,
                "stress_lookback": 7,
                "stress_z_window": 40,
                "stress_cumret_threshold": -0.04,
            },
            "objective": {"persistence": 0.8, "trade_penalty_scale": 0.15},
            "solver": {"mosek_license_file": "test.lic", "mosek_num_threads": 4},
        },
    )
    opt = profile.build_barra_optimizer(cfg, panel=panel, require_covariance=True)
    assert opt.require_covariance
    assert opt.optimizer.cfg.max_daily_turnover == 0.23
    assert loaded == [("barra", tmp_path / "risk")]
    assert opt.cfg.benchmark_weights_path == str(tmp_path / "weights.parquet")
    np.testing.assert_allclose(opt.benchmark_weights, [[1.0, 0.0], [0.3, 0.7]])
    assert opt.shaper.cfg.memory == 0.2
    assert opt.optimizer.cfg.persistence == 0.8
    assert opt.optimizer.cfg.trade_penalty_scale == 0.15
    assert opt.cfg.risk_guard.enabled is False
    assert opt.cfg.risk_guard.lookback_days == 7
    assert opt.cfg.risk_guard.zscore_window == 40
    assert opt.cfg.risk_guard.cumret_threshold == -0.04
    assert opt.optimizer._solver_kwargs("MOSEK") == {"mosek_params": {"MSK_IPAR_NUM_THREADS": 4}}
    assert opt.optimizer._solver_runner.mosek_license_file == license_file
    with opt.optimizer._mosek_license_env():
        assert os.environ["MOSEKLM_LICENSE_FILE"] == str(license_file)
    assert os.environ["MOSEKLM_LICENSE_FILE"] == "previous"


@pytest.mark.parametrize(
    ("date", "symbol", "weight"),
    [
        ("20240103", "S001", 1.0),
        ("20240101", "S000", 1.0),
        ("20240102", "UNKNOWN", 1.0),
        ("20240102", "S001", 0.0),
        ("20240102", "S001", -1.0),
        ("20240102", "S001", float("nan")),
    ],
)
def test_constituent_file_alignment(tmp_path: Path, date: str, symbol: str, weight: float) -> None:
    panel = _make_barra_panel(T=2, N=2)
    path = tmp_path / "weights.parquet"
    cfg = StockPortfolioConfig(
        mode="barra_qp",
        optimizer={"benchmark_weight_mode": "constituent", "benchmark_weights_path": str(path)},
    )
    profile = StocksProfile(root=tmp_path)
    with pytest.raises(ConfigError, match="benchmark_weights_path"):
        profile.build_barra_optimizer(cfg, panel=panel)
    pl.DataFrame(
        {"trading_date": ["20240101", date], "symbol": ["S000", symbol], "weight": [1.0, weight]}
    ).write_parquet(path)
    with pytest.raises(DataAlignmentError):
        profile.build_barra_optimizer(cfg, panel=panel)
    with pytest.raises(DataAlignmentError):
        BarraPortfolioOptimizer(BarraOptimizerConfig.from_dict(cfg.optimizer)).build_weights(
            panel, np.ones(panel.shape)
        )


def test_backtest_cli_precedence_and_cash_validation() -> None:
    from factorlib.cli.backtest import (
        parse_stocks_backtest_args,
        resolve_stocks_backtest_config,
        run_stocks_backtest_cli,
    )

    quantile, _ = resolve_stocks_backtest_config(
        parse_stocks_backtest_args(["--profile", "quantile"]), ROOT
    )
    assert quantile.portfolio.mode == "quantile"
    override, _ = resolve_stocks_backtest_config(
        parse_stocks_backtest_args(["--profile", "quantile", "--mode", "barra_qp"]), ROOT
    )
    assert override.portfolio.mode == "barra_qp"
    flat, fees = resolve_stocks_backtest_config(
        parse_stocks_backtest_args(
            [
                "--profile",
                "flat_fee",
                "--fee-rate",
                "0.001",
                "--init-cash",
                "123456",
                "--reserve-cash",
                "0.98",
                "--align",
                "T_exec",
                "--start-date",
                "2024-01-02",
            ]
        ),
        ROOT,
    )
    assert fees.fee_mode == "flat"
    assert fees.fee_rate == pytest.approx(0.001)
    assert flat.execution.reserve_cash == 0.98
    assert flat.capital.init_cash == 123456
    assert flat.signal_bridge.input_signal_alignment == "T_exec"
    assert str(flat.start_date) == "2024-01-02"
    for flag in ("--reserve-cash", "--invest-ratio"):
        with pytest.raises(ConfigError, match="cash_buffer_max"):
            resolve_stocks_backtest_config(parse_stocks_backtest_args([flag, "0.97"]), ROOT)
    with pytest.raises(ConfigError, match="benchmark_weights_path"):
        run_stocks_backtest_cli(parse_stocks_backtest_args(["--synthetic"]), ROOT)
    with pytest.raises(SystemExit):
        parse_stocks_backtest_args(["--profile", "factorsim_match"])


def test_ledger_weights_preserve_actual_cash() -> None:
    shares = np.array([100, 200, 0])
    prices = np.array([10.0, 15.0, 8.0])
    equity = 10000.0
    expected = np.array([0.1, 0.3, 0.0])
    tracker = PositionDriftTracker(reserve_cash=0.9)
    np.testing.assert_array_equal(realized_weights_from_ledger(shares, prices, equity), expected)
    np.testing.assert_array_equal(tracker.update_from_ledger(shares, prices, equity), expected)
    np.testing.assert_array_equal(tracker.last_hold, expected)


def test_profile_requires_risk_store_when_strict(profile_no_risk_store: StocksProfile) -> None:
    panel = _make_barra_panel(T=2)
    cfg = StockPortfolioConfig(
        mode="barra_qp",
        optimizer={
            "objective": {"risk_aversion": 1.0},
            "solver": {"priority": ["CLARABEL"]},
        },
    )
    scores = np.ones(panel.shape)
    with pytest.raises(DataAlignmentError, match="risk_store"):
        profile_no_risk_store.build_weights(
            scores, np.zeros_like(scores), panel.mask, cfg, panel, require_covariance=True
        )
    portfolio = profile_no_risk_store.build_barra_optimizer(cfg, panel=panel)
    portfolio.build_weights(panel, scores)
    diag = portfolio.last_diagnostics
    assert diag["risk_store_complete"] is False
    assert diag["cov_missing_days"] == 2
    assert diag["cov_missing_dates"] == tuple(str(d)[:10] for d in panel.dates)
    assert diag["solver_counts"] == {"CLARABEL": 2}


def test_partial_covariance_store_stops_at_missing_date() -> None:
    panel = _make_barra_panel(T=3)
    dates = tuple(str(d)[:10] for d in panel.dates)
    scores = np.random.default_rng(42).normal(size=panel.shape)
    cfg = BarraOptimizerConfig(
        risk_aversion=1,
        solver_priority=("CLARABEL",),
        proxy_rank_range=(1, 40),
        max_active_weight=1,
    )
    requested: list[str] = []

    class RiskStore:
        factors = ("SIZE",)

        def get_factor_cov_sqrt(self, date: str) -> np.ndarray:
            requested.append(date)
            if date == dates[1]:
                raise KeyError(date)
            return np.eye(1)

    store = RiskStore()
    strict = BarraPortfolioOptimizer(cfg, risk_store=store, require_covariance=True)
    with pytest.raises(DataAlignmentError, match=dates[1]):
        strict.build_weights(panel, scores)
    assert requested == list(dates[:2])
    portfolio = BarraPortfolioOptimizer(cfg, risk_store=store)
    portfolio.build_weights(panel, scores)
    diag = portfolio.last_diagnostics
    assert diag["risk_store_present"] is True
    assert diag["risk_store_complete"] is False
    assert diag["cov_missing_days"] == 1
    assert diag["cov_missing_dates"] == (dates[1],)
    assert diag["cov_available_days"] == 2
    assert diag["solver_counts"] == {"CLARABEL": 3}


_LedgerLoop = tuple[Panel, StockBacktestConfig, BarraRiskModelStore, BacktestResult, np.ndarray]


@pytest.fixture
def ledger_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _LedgerLoop:
    panel = _make_barra_panel(T=5, N=9)
    # 第二只股票的目标金额只能买几十股。第一只在首次撮合时涨停。
    close = panel.fields["close_hfq"].copy()
    close[:, 1] *= 2000
    buy = np.ones(panel.shape)
    buy[1, 0] = 0.0
    size = np.zeros(panel.shape)
    size[:, 0] = np.arange(1, panel.T + 1) * 0.1
    panel.fields.update(
        close_hfq=close,
        vwap_open_30m_adj=close * 0.99,
        can_buy_mask=buy,
        barra_size=size,
        spec_ret_vwap30=np.full(panel.shape, 0.002),
    )
    dates = np.array([f"2024-01-{i + 1:02d}" for i in range(panel.T)])
    store = BarraRiskModelStore(
        store_dir=tmp_path,
        meta={},
        factors=("country", "SIZE", "1"),
        style_factors=("SIZE",),
        factor_ret_dates=dates,
        factor_returns=np.tile([0.001, 0.01, 0.003], (panel.T, 1)),
        cov_dates=dates,
        factor_cov=np.tile(np.eye(3) * 0.0001, (panel.T, 1, 1)),
    )
    optimizer = BarraPortfolioOptimizer(
        BarraOptimizerConfig(
            solver_priority=("CLARABEL",),
            proxy_rank_range=(1, 9),
            max_single_weight=0.105,
            max_active_weight=1.0,
            max_daily_turnover=1.0,
            industry_deviation=1.0,
            cash_buffer_max=0.1,
        ),
        risk_store=store,
        require_covariance=True,
    )
    config = StockBacktestConfig(
        execution=StockExecutionConfig(entry_window="vwap_open_30m", reserve_cash=0.9, lot_size=100)
    )
    previous = []
    solve = optimizer.solve_one_day

    def record(scores: np.ndarray, **kwargs: Any) -> Any:
        previous.append(kwargs["w_prev"].copy())
        return solve(scores, **kwargs)

    monkeypatch.setattr(optimizer, "solve_one_day", record)
    scores = np.random.default_rng(7).normal(size=panel.shape)
    result = run_stock_closed_loop_backtest(
        panel, scores, optimizer, config, benchmark_mode="absolute"
    )
    assert result.extras["optimizer_diagnostics"]["solver_counts"] == {"CLARABEL": panel.T}
    return panel, config, store, result, np.stack(previous)


def test_t10_realized_feedback_and_batch_replay(ledger_loop: _LedgerLoop) -> None:
    panel, config, _, result, previous = ledger_loop
    targets = result.extras["target_weights"]
    actual = result.extras["actual_weights"]
    assert previous.shape == panel.shape
    assert np.max(np.abs(previous - actual)) < 1e-12
    assert (
        np.max(
            np.abs(
                actual
                - result.positions * result.extras["valuation_prices"] / result.equity[:, None]
            )
        )
        < 1e-12
    )
    assert 0 < previous[1].sum() < config.execution.reserve_cash
    for j, reason in enumerate(("limit_up", "lot_rounding")):
        assert targets[0, j] > 0
        assert previous[1, j] == 0.0
        assert any(
            o["symbol"] == panel.symbols[j]
            and o["date"] == str(panel.dates[1])
            and o["reason"] == reason
            for o in result.extras["unfilled_orders"]
        )
    replay = run_stock_backtest_pipeline(panel, targets, config=config, benchmark_mode="absolute")
    for key in ("equity", "cash", "positions", "net_pnl"):
        assert np.max(np.abs(getattr(replay, key) - getattr(result, key))) < 1e-12, key
    assert np.max(np.abs(replay.extras["actual_weights"] - actual)) < 1e-12


def test_realized_barra_attribution(ledger_loop: _LedgerLoop) -> None:
    panel, _, store, result, _ = ledger_loop
    benchmark = np.full(panel.shape, 1 / panel.shape[1])
    bench_ret = np.arange(panel.T) * 0.0001
    attr = attribute_stock_backtest_result(result, benchmark, panel, store, bench_ret)
    active = result.extras["actual_weights"] - benchmark
    size = panel.fields["barra_size"]
    expected = (active[:-1] * size[:-1]).sum(axis=1) * 0.01
    style = attr.daily_style_contrib["SIZE"]
    assert np.max(np.abs(style[1:] - expected)) < 1e-12
    # 第 1 日涨停未成交，故第 2 日的 SIZE 贡献只有负基准敞口。
    assert result.extras["actual_weights"][1, 0] == 0.0
    for t in (0, 1):
        target_style = (result.extras["target_weights"][t] - benchmark[t]) @ size[1] * 0.01
        assert abs(style[2] - target_style) > 1e-8
    gap = attr.daily_trading_timing_gap
    residual = attr.daily_residual
    assert np.any(np.abs(gap) > 1e-8)
    assert np.any(np.abs(residual) > 1e-8)
    assert np.max(np.abs(gap[1:] - result.extras["trading_pnl"][1:] / result.equity[:-1])) < 1e-12
    assert np.max(np.abs(attr.daily_specific_alpha[1:] - active[:-1].sum(axis=1) * 0.002)) < 1e-12
    components = {
        "country": attr.daily_country_contrib,
        "style_total": style,
        "industry_total": attr.daily_industry_contrib,
        "specific_alpha": attr.daily_specific_alpha,
        "trading_timing_gap": gap,
        "residual": residual,
    }
    daily = result.returns - bench_ret
    assert np.max(np.abs(attr.daily_active_return - daily)) < 1e-12
    assert np.max(np.abs(daily - (sum(components.values()) - attr.daily_cost_drag))) < 1e-12
    for report, window, key in (
        (attr.slice_period(attr.dates[1], attr.dates[3]), slice(1, 4), "active_return_sum"),
        (attr.summary_cum, slice(None), "active_return"),
    ):
        assert abs(report[key] - daily[window].sum()) < 1e-12
        for name, series in components.items():
            assert abs(report[name] - series[window].sum()) < 1e-12
        assert abs(report["transaction_cost"] - attr.daily_cost_drag[window].sum()) < 1e-12
        total = sum(report[name] for name in components)
        assert abs(report[key] - (total - report["transaction_cost"])) < 1e-12
    del result.extras["actual_weights"]
    with pytest.raises(DataAlignmentError, match="actual_weights"):
        attribute_stock_backtest_result(result, benchmark, panel, store, bench_ret)
