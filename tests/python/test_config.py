"""测试配置加载与校验 (tests/python/test_config.py)。"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, cast

import pytest
from factorlib import core
from factorlib.core import config, errors
from factorlib.core.config import (
    CapitalConfig,
    ConfigError,
    GPConfig,
    LightGBMConfig,
    MLConfig,
    TreeLimitsConfig,
    VariationConfig,
    WalkForwardConfig,
    load_gp_config,
    load_ml_config,
)
from factorlib.markets.futures.config import (
    DominantConfig,
    ExecPriceConfig,
    ExecutionConfig,
    PortfolioConfig,
    load_backtest_config,
    load_data_config,
    load_universe_config,
)
from factorlib.markets.registry import PROFILES, register_profile, validate_profile_configs
from factorlib.markets.stocks import config as stock_config
from factorlib.markets.stocks.config import (
    StockPortfolioConfig,
    load_stock_backtest_config,
    load_stock_data_config,
    load_stock_datasets_config,
    load_stock_fees_config,
)


def test_config_error_compatibility() -> None:
    assert config.ConfigError is errors.ConfigError is core.ConfigError
    assert issubclass(ConfigError, ValueError)
    assert issubclass(ConfigError, core.FactorLibError)
    with pytest.raises(ValueError, match=r"dominant\.rule") as caught:
        DominantConfig(rule=4)
    assert type(caught.value) is ConfigError


def test_dominant_config_validation():
    # 合法取值
    c = DominantConfig(rule=3, rank=1)
    assert c.rule == 3
    assert c.rank == 1

    # 非法 rule
    with pytest.raises(ConfigError, match=r"dominant\.rule"):
        DominantConfig(rule=4, rank=1)

    # 非法 rank
    with pytest.raises(ConfigError, match=r"dominant\.rank"):
        DominantConfig(rule=3, rank=0)


def test_exec_price_config_validation():
    c = ExecPriceConfig(window_minutes=30, calc_method="vwap_close_volume")
    assert c.window_minutes == 30

    # 严禁使用 turnover/volume (郑商所成交额置零风险)
    with pytest.raises(ConfigError, match="vwap_close_volume"):
        ExecPriceConfig(window_minutes=30, calc_method="turnover_volume")

    with pytest.raises(ConfigError, match="window_minutes"):
        ExecPriceConfig(window_minutes=0)


def test_load_data_config(tmp_path: Path):
    yaml_content = """
raw_dir: "./exports"
derived_dir: "./data/derived/futures"
panel_version: "v1_test"
dominant:
  rule: 3
  rank: 1
timeline:
  start_date: "2024-01-01"
  end_date: "2024-06-30"
labels:
  horizons: [1, 5, 20]
"""
    p = tmp_path / "data.yaml"
    p.write_text(yaml_content, encoding="utf-8")

    cfg = load_data_config(p, root=tmp_path)
    assert cfg.panel_version == "v1_test"
    assert cfg.dominant.rule == 3
    assert cfg.start_date == date(2024, 1, 1)
    assert cfg.end_date == date(2024, 6, 30)
    assert cfg.label_horizons == (1, 5, 20)

    # 验证语义哈希具有确定性
    h1 = cfg.hash()
    h2 = cfg.hash()
    assert h1 == h2
    assert isinstance(h1, str)
    assert len(h1) == 64


def test_load_universe_config(tmp_path: Path):
    yaml_content = """
liquidity:
  min_adv20_turnover: 10000000.0
  min_listed_days: 30
  min_days_to_expiry: 3
evaluation:
  min_names_per_day: 5
"""
    p = tmp_path / "universe.yaml"
    p.write_text(yaml_content, encoding="utf-8")

    ucfg = load_universe_config(p)
    assert ucfg.min_adv20_turnover == 10_000_000.0
    assert ucfg.min_listed_days == 30
    assert ucfg.min_days_to_expiry == 3
    assert ucfg.min_names_per_day == 5


def test_load_gp_config_and_validation(tmp_path: Path):
    default_gp_path = Path("configs/futures/gp_default.yaml")
    assert default_gp_path.exists()

    gcfg = load_gp_config(default_gp_path)
    assert isinstance(gcfg, GPConfig)
    assert gcfg.seed == 42
    assert gcfg.mode == "cs"
    assert gcfg.label == "y_5"
    assert gcfg.population == 1000
    assert gcfg.generations == 50
    assert gcfg.islands == 4
    assert gcfg.migration.interval == 10
    assert gcfg.limits.init_min_depth == 2
    assert gcfg.limits.init_max_depth == 5
    assert gcfg.limits.max_depth == 6
    assert gcfg.limits.max_nodes == 30
    assert gcfg.fitness.parsimony_penalty == 0.002
    assert gcfg.fitness.min_coverage == 0.70
    assert gcfg.admission.min_valid_ic_ir == 0.30
    assert gcfg.admission.max_library_corr == 0.60

    # 非法树深限制
    with pytest.raises(ConfigError, match="init_max_depth"):
        TreeLimitsConfig(init_min_depth=4, init_max_depth=2, max_depth=6)

    # 非法变异概率
    with pytest.raises(ConfigError, match="variation"):
        VariationConfig(
            crossover_prob=-0.1,
            subtree_mut_prob=0.5,
            point_mut_prob=0.2,
            hoist_mut_prob=0.2,
            param_mut_prob=0.2,
        )


def test_load_ml_config_and_validation(tmp_path: Path):
    default_ml_path = Path("configs/futures/ml_default.yaml")
    assert default_ml_path.exists()

    mcfg = load_ml_config(default_ml_path)
    assert isinstance(mcfg, MLConfig)
    assert mcfg.target_label == "y_5"
    assert "accepted" in mcfg.features_status
    assert mcfg.walk_forward.start_predict_year == 2022
    assert mcfg.walk_forward.end_predict_year == 2026
    assert mcfg.walk_forward.train_window == "expanding"
    assert mcfg.walk_forward.purge_window == 5
    assert mcfg.walk_forward.validation_size_days == 252
    assert mcfg.lightgbm.objective == "regression_l2"
    assert mcfg.lightgbm.max_depth == 4
    assert mcfg.lightgbm.num_leaves == 15
    assert mcfg.lightgbm.min_child_samples == 200
    assert mcfg.lightgbm.feature_fraction == 0.70
    assert mcfg.lightgbm.bagging_fraction == 0.80
    assert mcfg.lightgbm.early_stopping_rounds == 50

    # 序列化测试
    d = mcfg.to_dict()
    assert d["target_label"] == "y_5"
    assert "lightgbm" in d
    assert "walk_forward" in d
    yaml_str = mcfg.to_yaml()
    assert "regression_l2" in yaml_str

    # 非法 walk_forward 验证
    with pytest.raises(ConfigError, match="train_window"):
        WalkForwardConfig(train_window="invalid_mode")
    with pytest.raises(ConfigError, match="start_predict_year"):
        WalkForwardConfig(start_predict_year=2025, end_predict_year=2020)

    # 非法 lightgbm 验证
    with pytest.raises(ConfigError, match="feature_fraction"):
        LightGBMConfig(feature_fraction=0.0)
    with pytest.raises(ConfigError, match="max_depth"):
        LightGBMConfig(max_depth=0)

    # 非法 MLConfig
    with pytest.raises(ConfigError, match="target_label"):
        MLConfig(target_label="")
    with pytest.raises(ConfigError, match="features_status"):
        MLConfig(features_status=("unknown_status",))
    with pytest.raises(ConfigError, match="model"):
        MLConfig(models=("unsupported_model",))


def test_load_backtest_config(tmp_path: Path):
    yaml_content = """
capital:
  init_cash: 5000000.0

portfolio:
  mode: "cs"
  target_volatility: 0.12
  vol_lookback: 25
  cov_shrink_lookback: 50
  max_single_weight: 0.10
  max_gross_leverage: 2.5
  rebalance_buffer: 0.02

execution:
  max_margin_ratio: 0.60
  margin_safety_multiplier: 1.15
  lot_rounding: "floor"
"""
    p = tmp_path / "backtest.yaml"
    p.write_text(yaml_content, encoding="utf-8")

    bcfg = load_backtest_config(p)
    assert bcfg.capital.init_cash == 5000000.0
    assert bcfg.portfolio.mode == "cs"
    assert bcfg.portfolio.target_volatility == 0.12
    assert bcfg.portfolio.vol_lookback == 25
    assert bcfg.portfolio.cov_shrink_lookback == 50
    assert bcfg.portfolio.max_single_weight == 0.10
    assert bcfg.portfolio.max_gross_leverage == 2.5
    assert bcfg.portfolio.rebalance_buffer == 0.02
    assert bcfg.execution.max_margin_ratio == 0.60
    assert bcfg.execution.margin_safety_multiplier == 1.15
    assert bcfg.execution.lot_rounding == "floor"

    # 序列化测试
    d = bcfg.to_dict()
    assert d["capital"]["init_cash"] == 5000000.0
    y_str = bcfg.to_yaml()
    assert "init_cash: 5000000.0" in y_str

    # 非法参数校验
    with pytest.raises(ConfigError, match="init_cash"):
        CapitalConfig(init_cash=0.0)
    with pytest.raises(ConfigError, match=r"portfolio\.mode"):
        PortfolioConfig(mode="invalid_mode")
    with pytest.raises(ConfigError, match="target_volatility"):
        PortfolioConfig(target_volatility=-0.1)
    with pytest.raises(ConfigError, match="vol_lookback"):
        PortfolioConfig(vol_lookback=1)
    with pytest.raises(ConfigError, match="cov_shrink_lookback"):
        PortfolioConfig(cov_shrink_lookback=1)
    with pytest.raises(ConfigError, match="max_single_weight"):
        PortfolioConfig(max_single_weight=0.0)
    with pytest.raises(ConfigError, match="max_single_weight"):
        PortfolioConfig(max_single_weight=1.5)
    with pytest.raises(ConfigError, match="max_gross_leverage"):
        PortfolioConfig(max_gross_leverage=0.0)
    with pytest.raises(ConfigError, match="rebalance_buffer"):
        PortfolioConfig(rebalance_buffer=-0.01)
    with pytest.raises(ConfigError, match="max_margin_ratio"):
        ExecutionConfig(max_margin_ratio=0.0)
    with pytest.raises(ConfigError, match="max_margin_ratio"):
        ExecutionConfig(max_margin_ratio=1.5)
    with pytest.raises(ConfigError, match="margin_safety_multiplier"):
        ExecutionConfig(margin_safety_multiplier=0.9)
    with pytest.raises(ConfigError, match="lot_rounding"):
        ExecutionConfig(lot_rounding="invalid_rounding")


def test_load_default_backtest_yaml():
    p = Path("configs/futures/backtest.yaml")
    assert p.exists(), "configs/futures/backtest.yaml 必须存在"
    cfg = load_backtest_config(p)
    assert cfg.capital.init_cash == 10_000_000.0
    assert cfg.portfolio.target_volatility == 0.10
    assert cfg.execution.max_margin_ratio == 0.50


def test_alt_data_lag_days_validation(tmp_path: Path):
    """验证 P1-06: timeline.alt_data_lag_days 仅允许 0 或 1。"""
    base_yaml = """
raw_dir: "./exports"
derived_dir: "./data/derived/futures"
timeline:
  start_date: "2020-01-01"
  end_date: "2024-01-01"
  alt_data_lag_days: {lag}
"""
    p1 = tmp_path / "ok.yaml"
    p1.write_text(base_yaml.format(lag=1), encoding="utf-8")
    cfg = load_data_config(p1, root=tmp_path)
    assert cfg.alt_data_lag_days == 1

    p2 = tmp_path / "bad.yaml"
    p2.write_text(base_yaml.format(lag=2), encoding="utf-8")
    with pytest.raises(ConfigError, match="alt_data_lag_days"):
        load_data_config(p2, root=tmp_path)


@pytest.mark.parametrize("mode", ["custom_strategy", "invalid_mode"])
def test_stock_portfolio_rejects_unsupported_mode(mode: str) -> None:
    with pytest.raises(ConfigError, match=r"stocks portfolio\.mode"):
        StockPortfolioConfig(mode=mode)


@pytest.mark.parametrize("market", ["futures", "stocks"])
def test_builtin_profiles_are_read_only(market: str) -> None:
    factory = PROFILES[market]
    with pytest.raises(TypeError):
        cast(Any, PROFILES)[market] = factory
    with pytest.raises(ValueError, match="注册表已冻结"):
        register_profile(f" {market.upper()} ", factory)


def test_custom_profile_is_rejected() -> None:
    with pytest.raises(ValueError, match="注册表已冻结"):
        register_profile("custom", PROFILES["stocks"])


_STOCK_UNIVERSE = """
liquidity:
  min_adv20_turnover: 0
  min_listed_days: 0
  min_names_per_day: 9
filters:
  exclude_suspended: false
  exclude_st: true
evaluation:
  min_names_per_day: 1
"""


def test_stock_universe_config(tmp_path: Path) -> None:
    path = tmp_path / "universe.yaml"
    path.write_text(_STOCK_UNIVERSE)
    cfg = stock_config.load_stock_universe_config(path)
    assert cfg == stock_config.StockUniverseConfig(
        min_adv20_turnover=0,
        min_listed_days=0,
        exclude_suspended=False,
        exclude_st=True,
        min_names_per_day=1,
    )
    path.write_text(_STOCK_UNIVERSE.split("evaluation:")[0])
    assert stock_config.load_stock_universe_config(path).min_names_per_day == 9


@pytest.mark.parametrize(
    ("original", "invalid"),
    [
        ("min_adv20_turnover: 0", "min_adv20_turnover: -1"),
        ("min_adv20_turnover: 0", "min_adv20_turnover: .nan"),
        ("min_listed_days: 0", "min_listed_days: -1"),
        ("min_listed_days: 0", "min_listed_days: true"),
        ("exclude_suspended: false", 'exclude_suspended: "false"'),
        ("exclude_st: true", "exclude_st: 1"),
        ("min_names_per_day: 1", "min_names_per_day: 0"),
        ("min_names_per_day: 9", "min_names_per_day: -1"),
        ("exclude_st: true", "exclude_st: true\n  exclude_st: false"),
    ],
)
def test_invalid_stock_universe(tmp_path: Path, original: str, invalid: str) -> None:
    path = tmp_path / "universe.yaml"
    path.write_text(_STOCK_UNIVERSE.replace(original, invalid))
    with pytest.raises(ConfigError, match=original.split(":")[0]):
        stock_config.load_stock_universe_config(path)


def test_stocks_configs_and_profile_validation(tmp_path: Path):
    """验证 M1.4 A 股整套配置文件加载及费率非负/min_commission>=0/lot_size==100 校验。"""
    res_f = validate_profile_configs("futures")
    res_s = validate_profile_configs("stocks")
    assert res_f["data"].panel_version == "v1"
    assert isinstance(res_s["universe"], stock_config.StockUniverseConfig)
    assert res_s["universe"].min_names_per_day == 20
    assert res_s["data"].price_basis == "hfq"
    assert res_s["fees"].lot_size == 100
    assert res_s["fees"].min_commission >= 0.0
    assert res_s["backtest"].execution.lot_size == 100

    # lot_size != 100 必须报错
    bad_fees = tmp_path / "bad_fees.yaml"
    bad_fees.write_text("lot_size: 1\nfees:\n  commission_rate: 0.0001\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="lot_size"):
        load_stock_fees_config(bad_fees)

    # 负费率或负 min_commission 必须报错
    bad_comm = tmp_path / "bad_comm.yaml"
    bad_comm.write_text("lot_size: 100\nfees:\n  min_commission: -1.0\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="min_commission"):
        load_stock_fees_config(bad_comm)

    bad_stamp = tmp_path / "bad_stamp.yaml"
    bad_stamp.write_text("lot_size: 100\nfees:\n  stamp_duty_rate: -0.001\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="stamp_duty_rate"):
        load_stock_fees_config(bad_stamp)

    # 非法 price_basis 必须报错
    bad_data = tmp_path / "bad_data.yaml"
    bad_data.write_text(
        'raw_dir: "./data/raw/stocks"\nderived_dir: "./data/derived/stocks"\nprice_basis: "qfq"\n',
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="price_basis"):
        load_stock_data_config(bad_data, root=tmp_path)

    # 非法 execution.lot_size 必须报错
    bad_bt = tmp_path / "bad_bt.yaml"
    bad_bt.write_text("execution:\n  lot_size: 50\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="lot_size"):
        load_stock_backtest_config(bad_bt)


def test_stocks_dual_dataset_data_yaml(tmp_path: Path):
    """验证双数据源版 configs/stocks/data.yaml 加载与数据集切换。"""
    from factorlib.markets.stocks.config import (
        apply_stock_backtest_profile,
        load_stock_backtest_config,
        load_stock_fees_config,
    )

    data_yaml = Path("configs/stocks/data.yaml")
    default_ds, ds_map = load_stock_datasets_config(data_yaml)
    assert default_ds == "rq"
    assert set(ds_map.keys()) == {"rq", "barra"}

    rq_cfg = load_stock_data_config(data_yaml, dataset="rq")
    assert rq_cfg.source == "ricequant"
    assert rq_cfg.panel_version == "rq"
    assert rq_cfg.entry_window == "open"
    assert rq_cfg.exec_price_mode == "open_adj"
    assert rq_cfg.extended_fields is True
    assert rq_cfg.include_idiosyncratic_labels is False

    barra_cfg = load_stock_data_config(data_yaml, dataset="barra")
    assert barra_cfg.source == "barra"
    assert barra_cfg.panel_version == "barra"
    assert barra_cfg.entry_window == "vwap_open_30m"
    assert barra_cfg.exec_price_mode == "vwap_open_30m_adj"
    assert barra_cfg.include_idiosyncratic_labels is True
    assert rq_cfg.label_horizons == barra_cfg.label_horizons == (1, 2, 5, 10, 20)
    assert load_data_config(Path("configs/futures/data.yaml")).label_horizons == (1, 3, 5, 10, 20)
    assert barra_cfg.universe_filters.use_source_base_univ_mask is True
    assert barra_cfg.universe_filters.exclude_bjse is True

    # 验证 flat_fee 只改变费率
    fees_cfg = load_stock_fees_config(Path("configs/stocks/fees.yaml"))
    assert fees_cfg.fee_mode == "asymmetric"
    assert fees_cfg.fee_rate == pytest.approx(0.003)

    bt_cfg = load_stock_backtest_config(Path("configs/stocks/backtest.yaml"))
    assert bt_cfg.dataset == "barra"
    assert bt_cfg.execution.entry_window == "vwap_open_30m"
    assert bt_cfg.signal_bridge.enabled is True
    assert set(bt_cfg.profiles) == {"default", "flat_fee", "quantile"}
    bt_fs, fees_fs = apply_stock_backtest_profile(bt_cfg, fees_cfg, "flat_fee")
    assert bt_fs == bt_cfg
    with pytest.raises(ConfigError, match="factorsim_match"):
        apply_stock_backtest_profile(bt_cfg, fees_cfg, "factorsim_match")
    assert fees_fs.fee_mode == "flat"
    assert fees_fs.effective_flat_fee_rate == pytest.approx(0.003)

    bad_src = tmp_path / "bad_src.yaml"
    bad_src.write_text(
        'raw_dir: "./r"\nderived_dir: "./d"\nsource: "unknown_src"\n',
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="source"):
        load_stock_data_config(bad_src, root=tmp_path)


def test_exec_price_default_clock_and_universe_sectors(tmp_path: Path):
    """验证 M1: ExecPriceConfig.default_clock 与 UniverseConfig.sectors 校验与解析。"""
    c_day = ExecPriceConfig(window_minutes=30, default_clock="day_open_30m")
    c_sess = ExecPriceConfig(window_minutes=30, default_clock="session_open_30m")
    assert c_day.default_clock == "day_open_30m"
    assert c_sess.default_clock == "session_open_30m"

    with pytest.raises(ConfigError, match="default_clock"):
        ExecPriceConfig(window_minutes=30, default_clock="close_to_close")

    u_yaml = tmp_path / "universe_sectors.yaml"
    u_yaml.write_text(
        """
liquidity:
  min_adv20_turnover: 10000000.0
  min_listed_days: 30
  min_days_to_expiry: 3
  sectors: ["农产品", "黑色金属"]
evaluation:
  min_names_per_day: 5
""",
        encoding="utf-8",
    )
    ucfg = load_universe_config(u_yaml)
    assert ucfg.sectors == ("农产品", "黑色金属")
    assert ucfg.to_dict()["sectors"] == ["农产品", "黑色金属"]


def test_futures_fees_yaml_covers_all_97_products():
    """验证 M1: configs/futures/fees.yaml 覆盖全部 97 个期货品种且规格合法。"""
    import polars as pl
    import yaml

    fees_path = Path("configs/futures/fees.yaml")
    assert fees_path.exists()
    raw = yaml.safe_load(fees_path.read_text(encoding="utf-8"))
    products = raw.get("products", {})
    assert isinstance(products, dict)
    assert len(products) >= 97

    for sym, spec in products.items():
        assert spec["fee_type"] in ("rate", "fixed"), f"{sym} fee_type 非法"
        assert float(spec["open"]) >= 0.0
        assert float(spec["close"]) >= 0.0
        assert float(spec["close_today"]) >= 0.0
        assert float(spec["tick_size"]) > 0.0
        assert float(spec["slip_ticks"]) >= 0.0
        assert float(spec["multiplier"]) > 0.0
        assert float(spec["margin_rate"]) > 0.0

    ind_path = Path("exports/industry_mapping/industry_mapping.parquet")
    if ind_path.exists():
        ind_syms = set(pl.read_parquet(ind_path)["underlying_symbol"].to_list())
        missing = ind_syms - set(products.keys())
        assert not missing, f"fees.yaml 缺失品种: {sorted(missing)}"


def test_execution_config_m2_fields_and_backtest_yaml():
    """验证 M2: ExecutionConfig 双时钟、双费率模式、滑点与默认 backtest.yaml 解析。"""
    cfg = load_backtest_config(Path("configs/futures/backtest.yaml"))
    assert cfg.execution.exec_clock == "default"
    assert cfg.execution.fee_mode == "realistic"
    assert cfg.execution.flat_fee_rate == 0.0
    assert cfg.execution.slip_bps == 0.0
    assert cfg.execution.use_panel_specs is True

    valid_flat = ExecutionConfig(
        exec_clock="day_open_30m",
        fee_mode="flat",
        flat_fee_rate=0.0003,
        slip_bps=1.5,
        use_panel_specs=False,
    )
    assert valid_flat.exec_clock == "day_open_30m"
    assert valid_flat.fee_mode == "flat"

    with pytest.raises(ConfigError):
        ExecutionConfig(exec_clock="invalid_clock")
    with pytest.raises(ConfigError):
        ExecutionConfig(fee_mode="unknown_mode")
    with pytest.raises(ConfigError):
        ExecutionConfig(flat_fee_rate=-1e-4)
    with pytest.raises(ConfigError):
        ExecutionConfig(slip_bps=-0.5)


@pytest.mark.parametrize(
    ("label", "horizon"), [("y_1", 1), ("y_20", 20), ("y_idio_20", 20), ("r_exec_next", 1)]
)
def test_label_horizon_and_strict_freeze(label: str, horizon: int) -> None:
    from factorlib.core.labels import assert_label_maturity, label_maturity_idx, parse_label_horizon

    assert parse_label_horizon(label) == horizon
    freeze = label_maturity_idx(3, horizon)
    assert freeze == 4 + horizon
    assert_label_maturity(3, freeze + 1, horizon)
    with pytest.raises(errors.LookaheadViolationError):
        assert_label_maturity(3, freeze, horizon)


@pytest.mark.parametrize("label", ["y_0", "y_5d", "foo_5", "y_01", "y_idio_0", "y_5\n", " y_5"])
def test_invalid_label_rejected(label: str) -> None:
    from factorlib.core.labels import parse_label_horizon

    with pytest.raises(ConfigError):
        parse_label_horizon(label)


@pytest.mark.parametrize(
    ("fragment", "bad_key"),
    [
        ("dataset: barra\ndataset: barra", "重复键"),
        ("portfolio: {optimizer: {solver: {priority: [MOSEK], priority: [CLARABEL]}}}", "重复键"),
        ("strategy: {}", "strategy"),
        ("profiles: {factorsim_match: {}}", "factorsim_match"),
        ("profiles: {flat_fee: {init_cash: 1}}", "init_cash"),
        ("profiles: {default: {fee_raet: 0.2}}", "fee_raet"),
        ("signal_bridge: {aligment: T_exec}", "aligment"),
        ("timeline: {start_day: null}", "start_day"),
        ("capital: {int_cash: 20}", "int_cash"),
        ("execution: {resreve_cash: 1.0}", "resreve_cash"),
        ("portfolio: {optimizer: {horizon_mode: false}}", "horizon_mode"),
        ("portfolio: {optimizer: {objective: {discount: 0.8}}}", "discount"),
        ("portfolio: {optimizer: {objective: {turnover_penalty: 0.3}}}", "turnover_penalty"),
        ("portfolio: {optimizer: {solver: {mosek_num_threads: 0}}}", "mosek_num_threads"),
        ("portfolio: {optimizer: {guard: {z_window: 200}}}", "z_window"),
        ("portfolio: {optimizer: {shaper: {persistence: 0.2}}}", "persistence"),
        (
            "portfolio: {optimizer: {objective: {asymmetric_trade_penalty: {buy: 1, sel: 0}}}}",
            "sel",
        ),
        ("portfolio: {optimizer: {constraints: {style_deviation_overrides: {SIZ: 0.2}}}}", "SIZ"),
    ],
)
def test_stock_yaml_rejects_invalid_keys(tmp_path: Path, fragment: str, bad_key: str) -> None:
    path = tmp_path / "backtest.yaml"
    path.write_text(fragment, encoding="utf-8")
    with pytest.raises(ConfigError, match=bad_key):
        load_stock_backtest_config(path)


def test_stock_cash_bounds_and_profile_precedence(tmp_path: Path) -> None:
    path = tmp_path / "backtest.yaml"
    base = """
portfolio:
  mode: quantile
  optimizer: {constraints: {cash_buffer_max: 0.02}}
capital: {init_cash: 123456}
execution: {reserve_cash: 0.98}
timeline: {start_date: '2023-01-03', end_date: '2024-04-05'}
signal_bridge: {source_dataset: external_parquet, external_signal_path: example.parquet, input_signal_alignment: T_exec}
profiles:
  default: {init_cash: 345678, reserve_cash: 0.97}
  flat_fee: {portfolio_mode: barra_qp, fee_mode: flat, fee_rate: 0.003}
"""
    path.write_text(base, encoding="utf-8")
    bt = load_stock_backtest_config(path)
    fees = stock_config.StockFeesConfig()
    flat, flat_fees = stock_config.apply_stock_backtest_profile(bt, fees, "flat_fee")
    assert flat == bt
    assert flat_fees.fee_mode == "flat"
    assert flat_fees.fee_rate == 0.003
    with pytest.raises(ConfigError, match="cash_buffer_max"):
        stock_config.apply_stock_backtest_profile(bt, fees, "default")
    path.write_text(base.replace("0.97", "0.99"), encoding="utf-8")
    merged, _ = stock_config.apply_stock_backtest_profile(
        load_stock_backtest_config(path), fees, "default"
    )
    assert merged.capital.init_cash == 345678
    assert merged.execution.reserve_cash == 0.99
    for value in ("0.97", "0", "-0.1", "1.1", ".nan", "true"):
        path.write_text(base.replace("0.98", value), encoding="utf-8")
        with pytest.raises(ConfigError, match="reserve_cash"):
            load_stock_backtest_config(path)


def test_stock_yaml_missing_benchmark_mode_requires_constituents(tmp_path: Path) -> None:
    path = tmp_path / "backtest.yaml"
    path.write_text(
        "portfolio: {mode: barra_qp, optimizer: {benchmark_weights_path: null}}\n",
        encoding="utf-8",
    )
    bt = load_stock_backtest_config(path)
    assert bt.portfolio.optimizer["benchmark_weight_mode"] == "constituent"
    assert stock_config.validate_stock_cash(0.98 - 5e-13, 0.02) > 0.02
    with pytest.raises(ConfigError, match="cash_buffer_max"):
        stock_config.validate_stock_cash(0.98 - 2e-12, 0.02)
