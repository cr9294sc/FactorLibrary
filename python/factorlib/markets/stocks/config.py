"""A 股市场配置定义、加载与校验。"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import date
from pathlib import Path
from typing import Any

from factorlib.core.config import CapitalConfig, _load_yaml, _parse_date, _resolve, _section
from factorlib.core.errors import ConfigError
from factorlib.core.labels import STOCK_LABEL_HORIZONS


@dataclass(frozen=True)
class StockUniverseConfig:
    min_adv20_turnover: float
    min_listed_days: int
    exclude_suspended: bool
    exclude_st: bool
    min_names_per_day: int

    def __post_init__(self) -> None:
        turnover = self.min_adv20_turnover
        if type(turnover) not in (int, float) or turnover < 0 or not math.isfinite(turnover):
            raise ConfigError("liquidity.min_adv20_turnover 必须为非负有限数")
        if type(self.min_listed_days) is not int or self.min_listed_days < 0:
            raise ConfigError("liquidity.min_listed_days 必须为非负整数")
        if not isinstance(self.exclude_suspended, bool):
            raise ConfigError("filters.exclude_suspended 必须为布尔值")
        if not isinstance(self.exclude_st, bool):
            raise ConfigError("filters.exclude_st 必须为布尔值")
        if type(self.min_names_per_day) is not int or self.min_names_per_day < 1:
            raise ConfigError("evaluation.min_names_per_day 必须为正整数")


@dataclass(frozen=True)
class StockUniverseFilterConfig:
    exclude_suspended: bool = True
    exclude_st: bool = True
    min_listed_days: int = 120
    use_source_base_univ_mask: bool = False
    exclude_bjse: bool = False

    def __post_init__(self) -> None:
        if self.min_listed_days < 0:
            raise ConfigError(
                f"universe_filters.min_listed_days 不得为负, 实际 {self.min_listed_days}"
            )


@dataclass(frozen=True)
class StockDataConfig:
    raw_dir: Path
    derived_dir: Path
    panel_version: str = "rq"
    benchmark_id: str = "000985.XSHG"
    price_basis: str = "hfq"  # hfq | raw
    entry_window: str = "open"  # open | vwap_open_30m
    exec_price_mode: str = "open_adj"  # open_adj | vwap_adj | vwap_open_30m_adj
    start_date: date = date(2015, 11, 1)
    end_date: date = date(2026, 11, 6)
    universe_filters: StockUniverseFilterConfig = field(default_factory=StockUniverseFilterConfig)
    label_horizons: tuple[int, ...] = STOCK_LABEL_HORIZONS
    source: str = "ricequant"  # ricequant | barra | local_backtest
    benchmark_csv: Path | None = None
    include_idiosyncratic_labels: bool = False
    dataset_id: str | None = None
    # FactorLab MCP 1d 变量全量对齐扩充字段（daily_basic 估值换手 / num_trades /
    # 三大指数成分权重 / 日内收益率）
    extended_fields: bool = False

    def __post_init__(self) -> None:
        if (
            not self.panel_version
            or self.panel_version in (".", "..")
            or Path(self.panel_version).name != self.panel_version
        ):
            raise ConfigError("panel_version 必须为单个版本目录名")
        if self.start_date > self.end_date:
            raise ConfigError("timeline.start_date 不得晚于 end_date")
        if self.source not in ("ricequant", "barra", "local_backtest"):
            raise ConfigError(
                f"stocks data.source 必须为 'ricequant' 或 'barra', 实际 {self.source!r}"
            )
        if self.price_basis not in ("hfq", "raw"):
            raise ConfigError(
                f"stocks data.price_basis 必须为 'hfq' 或 'raw', 实际 {self.price_basis!r}"
            )
        if self.entry_window not in ("open", "vwap_open_30m"):
            raise ConfigError(
                f"stocks data.entry_window 必须为 'open' 或 'vwap_open_30m', 实际 {self.entry_window!r}"
            )
        if self.exec_price_mode not in ("open_adj", "vwap_adj", "vwap_open_30m_adj"):
            raise ConfigError(
                "stocks data.exec_price_mode 必须为 'open_adj', 'vwap_adj' 或 'vwap_open_30m_adj', "
                f"实际 {self.exec_price_mode!r}"
            )
        if not self.benchmark_id:
            raise ConfigError("stocks data.benchmark_id 不能为空")
        if (
            not self.label_horizons
            or any(type(h) is not int or h <= 0 for h in self.label_horizons)
            or len(set(self.label_horizons)) != len(self.label_horizons)
        ):
            raise ConfigError("labels.horizons 必须为正整数列表")

    @property
    def panel_dir(self) -> Path:
        return self.derived_dir / self.panel_version

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["raw_dir"] = str(self.raw_dir)
        out["derived_dir"] = str(self.derived_dir)
        out["benchmark_csv"] = str(self.benchmark_csv) if self.benchmark_csv is not None else None
        out["start_date"] = self.start_date.isoformat()
        out["end_date"] = self.end_date.isoformat()
        out["label_horizons"] = list(self.label_horizons)
        return out

    def hash(self) -> str:
        return stock_config_hash(self.to_dict())


def stock_config_hash(config: dict[str, Any]) -> str:
    """落盘配置可迁移，目录变化不影响数据语义。"""
    payload = {
        k: v for k, v in config.items() if k not in {"raw_dir", "derived_dir", "benchmark_csv"}
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class StockFeesConfig:
    market: str = "stocks"
    lot_size: int = 100
    tick_size: float = 0.01
    commission_rate: float = 0.0001
    min_commission: float = 5.0
    stamp_duty_rate: float = 0.0005
    transfer_fee_rate: float = 0.00001
    slip_ticks: float = 1.0
    slip_bps: float = 0.0
    # 双费率模式：asymmetric = A 股真实非对称税费；flat = 双边统一单边费率（对账模式）
    fee_mode: str = "asymmetric"
    fee_rate: float = 0.0

    def __post_init__(self) -> None:
        if self.lot_size != 100:
            raise ConfigError(f"A 股交易单位 lot_size 必须严格等于 100, 实际 {self.lot_size}")
        if self.tick_size <= 0.0:
            raise ConfigError(f"stocks fees.tick_size 必须 > 0, 实际 {self.tick_size}")
        if self.min_commission < 0.0:
            raise ConfigError(f"stocks fees.min_commission 不得为负, 实际 {self.min_commission}")
        if self.fee_mode not in ("asymmetric", "flat"):
            raise ConfigError(
                f"stocks fees.fee_mode 必须为 'asymmetric' 或 'flat', 实际 {self.fee_mode!r}"
            )
        if not (0.0 <= float(self.fee_rate) < 1.0):
            raise ConfigError(f"stocks fees.fee_rate 必须位于 [0, 1), 实际 {self.fee_rate}")
        if self.fee_mode == "flat" and float(self.fee_rate) <= 0.0:
            raise ConfigError("stocks fees.fee_mode='flat' 时必须显式提供正的 fee_rate")
        for attr in (
            "commission_rate",
            "stamp_duty_rate",
            "transfer_fee_rate",
            "slip_ticks",
            "slip_bps",
        ):
            val = float(getattr(self, attr))
            if val < 0.0:
                raise ConfigError(f"stocks fees.{attr} 不得为负, 实际 {val}")

    @property
    def effective_flat_fee_rate(self) -> float:
        """传给 Rust 执行状态机的统一单边费率（`asymmetric` 模式返回 0.0）。"""
        return float(self.fee_rate) if self.fee_mode == "flat" else 0.0


@dataclass(frozen=True)
class StockPortfolioConfig:
    top_quantile: float = 0.10
    industry_neutral: bool = False
    max_single_weight: float = 0.05
    max_gross_leverage: float = 1.0
    rebalance_buffer: float = 0.005
    long_only: bool = True
    # 组合构建模式：quantile = 分位等权基线；barra_qp = 模块化融合凸优化（Barra 低秩 QP）
    mode: str = "quantile"
    # `barra_qp` 模式的嵌套优化器配置（由 `markets/stocks/optimizer.py` 的
    # `BarraOptimizerConfig.from_dict` 解析，此处仅做结构透传与顶层区间校验）
    optimizer: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (0.0 < self.top_quantile <= 1.0):
            raise ConfigError("stocks portfolio.top_quantile 必须在 (0, 1] 内")
        if not (0.0 < self.max_single_weight <= 1.0):
            raise ConfigError("stocks portfolio.max_single_weight 必须在 (0, 1] 内")
        if self.max_gross_leverage <= 0.0:
            raise ConfigError("stocks portfolio.max_gross_leverage 必须 > 0")
        if not (0.0 <= self.rebalance_buffer < 1.0):
            raise ConfigError("stocks portfolio.rebalance_buffer 必须在 [0, 1) 内")
        if self.mode not in ("quantile", "barra_qp"):
            raise ConfigError(
                f"stocks portfolio.mode 必须为 'quantile' 或 'barra_qp', 实际 {self.mode!r}"
            )
        if not isinstance(self.optimizer, dict):
            raise ConfigError("stocks portfolio.optimizer 必须为映射（YAML dict）")
        if self.mode == "barra_qp" and not self.optimizer:
            raise ConfigError(
                "stocks portfolio.mode='barra_qp' 时必须提供 portfolio.optimizer 配置块"
            )


@dataclass(frozen=True)
class StockExecutionConfig:
    lot_size: int = 100
    t_plus_one: bool = True
    allow_short: bool = False
    entry_window: str = "open"
    price_basis: str = "hfq"
    # 目标投资比例（0.9 = 90% 目标仓位 + 10% 现金预留）
    reserve_cash: float = 1.0

    def __post_init__(self) -> None:
        if self.lot_size != 100:
            raise ConfigError(f"stocks execution.lot_size 必须 == 100, 实际 {self.lot_size}")
        if type(self.reserve_cash) not in (int, float) or not (0.0 < self.reserve_cash <= 1.0):
            raise ConfigError(
                f"stocks execution.reserve_cash 必须位于 (0, 1]，实际 {self.reserve_cash}"
            )
        if self.entry_window not in ("open", "vwap_open_30m"):
            raise ConfigError(
                f"stocks execution.entry_window 必须为 'open' 或 'vwap_open_30m', 实际 {self.entry_window!r}"
            )
        if self.price_basis not in ("hfq", "raw"):
            raise ConfigError(
                f"stocks execution.price_basis 必须为 'hfq' 或 'raw', 实际 {self.price_basis!r}"
            )


@dataclass(frozen=True)
class StockBarraConfig:
    """`configs/stocks/barra.yaml`：Barra 风险库与动态特质方差契约。"""

    risk_dataset: str = "barra"
    risk_store_dir: Path | None = None
    return_clock: str = "vwap_open_30m"
    min_eigenvalue: float = 1.0e-10
    style_factors: tuple[str, ...] = (
        "BETA",
        "BTOP",
        "EARNYILD",
        "GROWTH",
        "LEVERAGE",
        "LIQUIDTY",
        "MOMENTUM",
        "RESVOL",
        "SIZE",
        "SIZENL",
    )
    industry_field: str = "barra_industry"
    mkt_cap_field: str = "mkt_cap"
    idiosyncratic_mode: str = "auto"
    specific_risk: dict[str, Any] = field(default_factory=dict)
    factor_covariance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.return_clock not in ("vwap_open_30m", "open_adj", "close_to_close"):
            raise ConfigError(
                f"barra.return_clock 必须为 'vwap_open_30m' / 'open_adj' / 'close_to_close', "
                f"实际 {self.return_clock!r}"
            )
        if not (0.0 < float(self.min_eigenvalue) < 1.0):
            raise ConfigError(
                f"barra.factor_covariance.min_eigenvalue 必须位于 (0, 1), 实际 {self.min_eigenvalue}"
            )
        if self.idiosyncratic_mode not in ("auto", "precomputed", "dynamic_wls"):
            raise ConfigError(
                "barra.idiosyncratic_return.mode 必须为 'auto' / 'precomputed' / 'dynamic_wls', "
                f"实际 {self.idiosyncratic_mode!r}"
            )
        if len(self.style_factors) != 10:
            raise ConfigError(
                f"barra.exposures.style_factors 必须为 10 个 CNE5 风格, 实际 {len(self.style_factors)}"
            )

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["risk_store_dir"] = str(self.risk_store_dir) if self.risk_store_dir else None
        out["style_factors"] = list(self.style_factors)
        return out


@dataclass(frozen=True)
class StockSignalBridgeConfig:
    """`configs/stocks/backtest.yaml` 的信号桥接配置段。"""

    enabled: bool = True
    source_dataset: str = "rq"  # rq | barra | external_parquet
    external_signal_path: Path | None = None
    input_signal_alignment: str = "T_close"  # T_close | T_exec
    min_symbol_match_ratio: float = 0.90

    def __post_init__(self) -> None:
        if self.input_signal_alignment not in ("T_close", "T_exec"):
            raise ConfigError(
                "signal_bridge.input_signal_alignment 必须为 'T_close' 或 'T_exec', "
                f"实际 {self.input_signal_alignment!r}"
            )
        if not (0.0 <= float(self.min_symbol_match_ratio) <= 1.0):
            raise ConfigError(
                "signal_bridge.min_symbol_match_ratio 必须位于 [0, 1], "
                f"实际 {self.min_symbol_match_ratio}"
            )


def validate_stock_cash(reserve_cash: float, cash_buffer_max: float) -> float:
    """reserve_cash 表示投资比例，不能通过截短现金下界改变目标仓位。"""
    if type(reserve_cash) not in (int, float) or not 0 < reserve_cash <= 1:
        raise ConfigError("execution.reserve_cash 必须在 (0, 1] 内")
    if type(cash_buffer_max) not in (int, float) or not 0 <= cash_buffer_max < 1:
        raise ConfigError("optimizer.constraints.cash_buffer_max 必须在 [0, 1) 内")
    cash_min = 1.0 - reserve_cash
    if cash_min > cash_buffer_max + 1e-12:
        raise ConfigError(f"1 - reserve_cash = {cash_min} 超过 cash_buffer_max = {cash_buffer_max}")
    return cash_min


@dataclass(frozen=True)
class StockBacktestConfig:
    capital: CapitalConfig = field(default_factory=CapitalConfig)
    portfolio: StockPortfolioConfig = field(default_factory=StockPortfolioConfig)
    execution: StockExecutionConfig = field(default_factory=StockExecutionConfig)
    dataset: str = "barra"
    signal_bridge: StockSignalBridgeConfig = field(default_factory=StockSignalBridgeConfig)
    start_date: date | None = None
    end_date: date | None = None
    profiles: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.dataset != "barra":
            raise ConfigError("stocks backtest.dataset 必须为 barra")
        if self.start_date and self.end_date and self.start_date > self.end_date:
            raise ConfigError("timeline.start_date 不得晚于 end_date")
        optimizer = self.portfolio.optimizer
        if optimizer:
            constraints = optimizer.get("constraints", optimizer)
            if not isinstance(constraints, dict):
                raise ConfigError("optimizer.constraints 必须为映射")
            validate_stock_cash(
                self.execution.reserve_cash, constraints.get("cash_buffer_max", 0.02)
            )

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        sb = out.get("signal_bridge")
        if isinstance(sb, dict) and sb.get("external_signal_path") is not None:
            sb["external_signal_path"] = str(sb["external_signal_path"])
        out["start_date"] = self.start_date.isoformat() if self.start_date is not None else None
        out["end_date"] = self.end_date.isoformat() if self.end_date is not None else None
        return out


def _parse_single_stock_dataset(
    raw: dict[str, Any],
    root: Path,
    *,
    dataset_id: str | None = None,
) -> StockDataConfig:
    for key in ("raw_dir", "derived_dir"):
        if key not in raw:
            label = f"stocks data.yaml[{dataset_id}]" if dataset_id else "stocks data.yaml"
            raise ConfigError(f"{label} 缺少必填项 {key}")

    tl = _section(raw, "timeline")
    uf = _section(raw, "universe_filters")
    lab = _section(raw, "labels")

    bench_csv = raw.get("benchmark_csv")
    kwargs: dict[str, Any] = {
        "raw_dir": _resolve(raw["raw_dir"], root),
        "derived_dir": _resolve(raw["derived_dir"], root),
        "panel_version": str(raw.get("panel_version", dataset_id or "rq")),
        "benchmark_id": str(raw.get("benchmark_id", "000985.XSHG")),
        "price_basis": str(raw.get("price_basis", "hfq")),
        "entry_window": str(raw.get("entry_window", "open")),
        "exec_price_mode": str(raw.get("exec_price_mode", "open_adj")),
        "universe_filters": StockUniverseFilterConfig(**uf),
        "source": str(raw.get("source", "ricequant")),
        "benchmark_csv": _resolve(bench_csv, root) if bench_csv else None,
        "include_idiosyncratic_labels": bool(lab.get("include_idiosyncratic", False)),
        "dataset_id": dataset_id or raw.get("dataset_id"),
        "extended_fields": bool(raw.get("extended_fields", False)),
    }
    if "start_date" in tl:
        kwargs["start_date"] = _parse_date(tl["start_date"], "timeline.start_date")
    if "end_date" in tl:
        kwargs["end_date"] = _parse_date(tl["end_date"], "timeline.end_date")
    if "horizons" in lab:
        if not isinstance(lab["horizons"], list):
            raise ConfigError("labels.horizons 必须为正整数列表")
        kwargs["label_horizons"] = tuple(lab["horizons"])
    return StockDataConfig(**kwargs)


def load_stock_datasets_config(
    path: Path,
    root: Path | None = None,
) -> tuple[str, dict[str, StockDataConfig]]:
    """加载多数据源版 ``configs/stocks/data.yaml``，返回 ``(default_dataset, datasets_map)``。"""
    root = Path(root) if root is not None else Path.cwd()
    raw = _load_yaml(path)

    if "datasets" not in raw:
        single = _parse_single_stock_dataset(raw, root)
        ds_key = single.dataset_id or single.panel_version
        return ds_key, {ds_key: single}

    datasets_raw = raw.get("datasets")
    if not isinstance(datasets_raw, dict) or not datasets_raw:
        raise ConfigError("stocks data.yaml 的 'datasets' 必须为非空映射")

    parsed: dict[str, StockDataConfig] = {}
    for ds_id, ds_node in datasets_raw.items():
        if not isinstance(ds_node, dict):
            raise ConfigError(f"stocks data.yaml datasets.{ds_id!r} 必须是映射")
        parsed[str(ds_id)] = _parse_single_stock_dataset(ds_node, root, dataset_id=str(ds_id))

    default_ds = str(raw.get("default_dataset") or next(iter(parsed.keys())))
    if default_ds not in parsed:
        raise ConfigError(
            f"stocks data.yaml default_dataset={default_ds!r} 未在 datasets 中定义: {sorted(parsed.keys())}"
        )
    return default_ds, parsed


def load_stock_data_config(
    path: Path,
    root: Path | None = None,
    *,
    dataset: str | None = None,
) -> StockDataConfig:
    """加载并校验 ``configs/stocks/data.yaml``（兼容单数据集与多数据集声明）。"""
    root = Path(root) if root is not None else Path.cwd()
    default_ds, datasets_map = load_stock_datasets_config(path, root=root)
    if dataset is None:
        return datasets_map[default_ds]
    if dataset in datasets_map:
        return datasets_map[dataset]
    # 支持按 panel_version 匹配 (例如 "rq" / "barra")
    for cfg in datasets_map.values():
        if cfg.panel_version == dataset:
            return cfg
    raise ConfigError(
        f"stocks data.yaml 未找到数据集 {dataset!r}，可选: {sorted(datasets_map.keys())}"
    )


def load_stock_fees_config(path: Path) -> StockFeesConfig:
    """加载并校验 ``configs/stocks/fees.yaml``（兼容 fees 子段与顶层 fee_mode/fee_rate）。"""
    raw = _load_yaml(path)
    fees = _section(raw, "fees")
    fee_mode = str(fees.get("fee_mode", raw.get("fee_mode", "asymmetric")))
    fee_rate = float(fees.get("fee_rate", raw.get("fee_rate", 0.0)))
    return StockFeesConfig(
        market=str(raw.get("market", "stocks")),
        lot_size=int(raw.get("lot_size", 100)),
        tick_size=float(raw.get("tick_size", 0.01)),
        commission_rate=float(fees.get("commission_rate", 0.0001)),
        min_commission=float(fees.get("min_commission", 5.0)),
        stamp_duty_rate=float(fees.get("stamp_duty_rate", 0.0005)),
        transfer_fee_rate=float(fees.get("transfer_fee_rate", 0.00001)),
        slip_ticks=float(fees.get("slip_ticks", 1.0)),
        slip_bps=float(fees.get("slip_bps", 0.0)),
        fee_mode=fee_mode,
        fee_rate=fee_rate,
    )


#: Barra CNE5 十个风格因子（大写短名，与 ``BarraRiskModelStore.factors`` 对齐）
STOCK_STYLE_FACTORS: tuple[str, ...] = (
    "BETA",
    "BTOP",
    "EARNYILD",
    "GROWTH",
    "LEVERAGE",
    "LIQUIDTY",
    "MOMENTUM",
    "RESVOL",
    "SIZE",
    "SIZENL",
)

STOCK_OPTIMIZER_SECTIONS = {
    "objective": {
        "alpha_scale",
        "risk_aversion",
        "include_specific_risk",
        "trade_penalty_scale",
        "asymmetric_trade_penalty",
        "persistence",
        "buy_hurdle",
        "hurdle_penalty",
    },
    "constraints": {
        "cash_buffer_max",
        "max_single_weight",
        "max_active_weight",
        "max_daily_turnover",
        "style_deviation_default",
        "style_deviation_overrides",
        "industry_deviation",
        "respect_t_close_suspend",
    },
    "solver": {
        "priority",
        "mosek_license_file",
        "mosek_num_threads",
        "allow_slack_fallback",
        "slack_penalty",
        "max_iterations",
    },
}
STOCK_GUARD_NAMES = {
    "adaptive_stress_guard": "enabled",
    "stress_lookback": "lookback_days",
    "stress_z_window": "zscore_window",
    "stress_cumret_threshold": "cumret_threshold",
    "stress_z_threshold": "stress_z_threshold",
    "vol_multiplier": "vol_multiplier",
    "power_scale": "power_scale",
    "size_tilt": "size_tilt",
}

_STOCK_PROFILES = {"default", "quantile", "flat_fee"}
_PROFILE_KEYS = {
    "portfolio_mode",
    "fee_mode",
    "fee_rate",
    "init_cash",
    "reserve_cash",
    "start_date",
    "end_date",
    "source_dataset",
    "external_signal_path",
    "input_signal_alignment",
}


def _check_stock_keys(raw: Any, keys: set[str], section: str) -> None:
    if not isinstance(raw, dict):
        raise ConfigError(f"{section} 必须为映射")
    for key in raw:
        if key not in keys:
            raise ConfigError(f"未知配置项 {section}.{key}")


def load_stock_universe_config(path: Path) -> StockUniverseConfig:
    raw = _load_yaml(path)
    _check_stock_keys(raw, {"liquidity", "filters", "evaluation"}, "universe")
    liquidity = _section(raw, "liquidity")
    filters = _section(raw, "filters")
    evaluation = _section(raw, "evaluation")
    _check_stock_keys(
        liquidity, {"min_adv20_turnover", "min_listed_days", "min_names_per_day"}, "liquidity"
    )
    _check_stock_keys(filters, {"exclude_suspended", "exclude_st"}, "filters")
    _check_stock_keys(evaluation, {"min_names_per_day"}, "evaluation")

    legacy_min = liquidity.get("min_names_per_day")
    if "min_names_per_day" in liquidity and (type(legacy_min) is not int or legacy_min < 1):
        raise ConfigError("liquidity.min_names_per_day 必须为正整数")
    # 保留缺失值，由 StockUniverseConfig.__post_init__ 按原顺序校验。
    values: dict[str, Any] = {
        "min_adv20_turnover": liquidity.get("min_adv20_turnover"),
        "min_listed_days": liquidity.get("min_listed_days"),
        "exclude_suspended": filters.get("exclude_suspended"),
        "exclude_st": filters.get("exclude_st"),
        "min_names_per_day": evaluation.get("min_names_per_day", legacy_min),
    }
    return StockUniverseConfig(**values)


def _validate_stock_optimizer(raw: dict[str, Any]) -> None:
    sections = {
        **STOCK_OPTIMIZER_SECTIONS,
        "guard": set(STOCK_GUARD_NAMES),
        "shaper": {"memory", "vol_weight", "ind_neutral_weight", "power", "center_rank"},
    }
    _check_stock_keys(
        raw,
        set(sections) | {"barra_config", "benchmark_weight_mode", "benchmark_weights_path"},
        "portfolio.optimizer",
    )
    for name, keys in sections.items():
        _check_stock_keys(raw.get(name, {}), keys, f"optimizer.{name}")
    if raw.get("benchmark_weight_mode", "constituent") not in (
        "constituent",
        "mkt_cap_proxy",
        "absolute_neutral",
    ):
        raise ConfigError("未知 benchmark_weight_mode")
    solver = raw.get("solver", {})
    if "priority" in solver:
        priority = solver["priority"]
        if (
            not isinstance(priority, list)
            or not priority
            or any(not isinstance(item, str) or not item.strip() for item in priority)
        ):
            raise ConfigError("solver.priority 必须为非空求解器名称列表")
    threads = solver.get("mosek_num_threads", 1)
    if type(threads) is not int or threads < 1:
        raise ConfigError("solver.mosek_num_threads 必须为正整数")
    for path in ("benchmark_weights_path", "barra_config", "mosek_license_file"):
        value = solver.get(path) if path == "mosek_license_file" else raw.get(path)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ConfigError(f"{path} 必须为非空路径或 null")
    objective = raw.get("objective", {})
    if "asymmetric_trade_penalty" in objective:
        penalty = objective["asymmetric_trade_penalty"]
        _check_stock_keys(penalty, {"buy", "sell"}, "asymmetric_trade_penalty")
        if len(penalty) != 2:
            raise ConfigError("asymmetric_trade_penalty 必须同时包含 buy 和 sell")
        for value in penalty.values():
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ConfigError("asymmetric_trade_penalty 必须为有限非负数")
    for name, value in (
        ("memory", raw.get("shaper", {}).get("memory", 0.75)),
        ("persistence", objective.get("persistence", 0.35)),
    ):
        if type(value) not in (int, float) or not 0 <= value < 1:
            raise ConfigError(f"{name} 必须位于 [0, 1)")
    scale = objective.get("trade_penalty_scale", 1.0)
    if type(scale) not in (int, float) or not math.isfinite(scale) or scale < 0:
        raise ConfigError("trade_penalty_scale 必须为有限非负数")
    styles = raw.get("constraints", {}).get("style_deviation_overrides", {})
    _check_stock_keys(styles, set(STOCK_STYLE_FACTORS), "style_deviation_overrides")
    for key, value in styles.items():
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ConfigError(f"style_deviation_overrides.{key} 必须为有限非负数")


def _check_profile(name: str, profile: dict[str, Any]) -> None:
    keys = {"portfolio_mode", "fee_mode", "fee_rate"} if name == "flat_fee" else _PROFILE_KEYS
    _check_stock_keys(profile, keys, f"profiles.{name}")
    if name == "flat_fee" and (
        profile.get("portfolio_mode", "barra_qp") != "barra_qp" or profile.get("fee_mode") != "flat"
    ):
        raise ConfigError("flat_fee 仅允许调整费率")


def load_stock_backtest_config(path: Path, root: Path | None = None) -> StockBacktestConfig:
    """加载并校验股票回测配置，成分权重覆盖范围在执行时按面板校验。"""
    raw = _load_yaml(path)
    base = Path(root) if root is not None else Path(".")
    sections = {
        "capital": {f.name for f in fields(CapitalConfig)},
        "portfolio": {f.name for f in fields(StockPortfolioConfig)},
        "execution": {f.name for f in fields(StockExecutionConfig)},
        "signal_bridge": {f.name for f in fields(StockSignalBridgeConfig)},
        "timeline": {"start_date", "end_date"},
        "profiles": _STOCK_PROFILES,
    }
    _check_stock_keys(raw, set(sections) | {"dataset"}, "stocks")
    for name, keys in sections.items():
        _check_stock_keys(raw.get(name, {}), keys, name)
    cap_sec = raw.get("capital", {})
    port_sec = raw.get("portfolio", {})
    exec_sec = raw.get("execution", {})
    sb_sec = raw.get("signal_bridge", {})
    tl_sec = raw.get("timeline", {})
    profiles_sec = raw.get("profiles", {})
    optimizer = port_sec.get("optimizer", {})
    _validate_stock_optimizer(optimizer)
    if optimizer:
        optimizer.setdefault("benchmark_weight_mode", "constituent")
    for name, profile in profiles_sec.items():
        _check_profile(name, profile)

    ext_sig_raw = sb_sec.get("external_signal_path")
    signal_bridge = StockSignalBridgeConfig(
        enabled=bool(sb_sec.get("enabled", True)),
        source_dataset=str(sb_sec.get("source_dataset", "rq")),
        external_signal_path=_resolve(ext_sig_raw, base) if ext_sig_raw else None,
        input_signal_alignment=str(sb_sec.get("input_signal_alignment", "T_close")),
        min_symbol_match_ratio=float(sb_sec.get("min_symbol_match_ratio", 0.90)),
    )

    sd_raw = tl_sec.get("start_date")
    ed_raw = tl_sec.get("end_date")
    start_d = _parse_date(sd_raw, "timeline.start_date") if sd_raw else None
    end_d = _parse_date(ed_raw, "timeline.end_date") if ed_raw else None

    return StockBacktestConfig(
        capital=CapitalConfig(**cap_sec),
        portfolio=StockPortfolioConfig(**port_sec),
        execution=StockExecutionConfig(**exec_sec),
        dataset=str(raw.get("dataset", "barra")),
        signal_bridge=signal_bridge,
        start_date=start_d,
        end_date=end_d,
        profiles=profiles_sec,
    )


def apply_stock_backtest_profile(
    bt_cfg: StockBacktestConfig,
    fees_cfg: StockFeesConfig,
    profile_name: str | None = None,
    *,
    root: Path | None = None,
) -> tuple[StockBacktestConfig, StockFeesConfig]:
    """将 ``backtest.yaml`` 中 ``profiles.<name>`` 预设合并至 ``StockBacktestConfig`` 与 ``StockFeesConfig``。"""
    name = profile_name or "default"
    if name not in _STOCK_PROFILES:
        raise ConfigError(f"未知 profile={name!r}")
    if name not in bt_cfg.profiles:
        if profile_name is None:
            return bt_cfg, fees_cfg
        raise ConfigError(
            f"stocks backtest.yaml 未定义预设 profile={name!r}, 可选: {sorted(bt_cfg.profiles.keys())}"
        )

    prof = bt_cfg.profiles[name]
    _check_profile(name, prof)
    base = Path(root) if root is not None else Path(".")

    cap = bt_cfg.capital
    if "init_cash" in prof and prof["init_cash"] is not None:
        cap = replace(cap, init_cash=float(prof["init_cash"]))

    port = bt_cfg.portfolio
    if name != "flat_fee" and prof.get("portfolio_mode") is not None:
        port = replace(port, mode=str(prof["portfolio_mode"]))

    exe = bt_cfg.execution
    if "reserve_cash" in prof:
        exe = replace(exe, reserve_cash=prof["reserve_cash"])

    sb = bt_cfg.signal_bridge
    sb_updates: dict[str, Any] = {}
    if "source_dataset" in prof and prof["source_dataset"] is not None:
        sb_updates["source_dataset"] = str(prof["source_dataset"])
    if "external_signal_path" in prof:
        ext_p = prof["external_signal_path"]
        sb_updates["external_signal_path"] = _resolve(ext_p, base) if ext_p else None
    if "input_signal_alignment" in prof and prof["input_signal_alignment"] is not None:
        sb_updates["input_signal_alignment"] = str(prof["input_signal_alignment"])
    if sb_updates:
        sb = replace(sb, **sb_updates)

    start_d = bt_cfg.start_date
    end_d = bt_cfg.end_date
    if "start_date" in prof:
        start_d = (
            _parse_date(prof["start_date"], f"profiles.{name}.start_date")
            if prof["start_date"]
            else None
        )
    if "end_date" in prof:
        end_d = (
            _parse_date(prof["end_date"], f"profiles.{name}.end_date") if prof["end_date"] else None
        )

    fee_updates: dict[str, Any] = {}
    if "fee_mode" in prof and prof["fee_mode"] is not None:
        fee_updates["fee_mode"] = str(prof["fee_mode"])
    if "fee_rate" in prof and prof["fee_rate"] is not None:
        fee_updates["fee_rate"] = float(prof["fee_rate"])
    if fee_updates:
        fees_cfg = replace(fees_cfg, **fee_updates)

    bt_cfg = replace(
        bt_cfg,
        capital=cap,
        portfolio=port,
        execution=exe,
        signal_bridge=sb,
        start_date=start_d,
        end_date=end_d,
    )
    return bt_cfg, fees_cfg


def load_stock_barra_config(path: Path, root: Path | None = None) -> StockBarraConfig:
    """加载并强校验 ``configs/stocks/barra.yaml``（Barra 风险库与特质风险契约）。"""
    raw = _load_yaml(path)
    base = Path(root) if root is not None else Path(".")
    exposures = _section(raw, "exposures")
    idio = _section(raw, "idiosyncratic_return")
    specific = _section(raw, "specific_risk")
    fcov = _section(raw, "factor_covariance")
    store_dir = raw.get("risk_store_dir")
    style = exposures.get("style_factors") or StockBarraConfig.style_factors
    return StockBarraConfig(
        risk_dataset=str(raw.get("risk_dataset", "barra")),
        risk_store_dir=_resolve(store_dir, base) if store_dir else None,
        return_clock=str(raw.get("return_clock", "vwap_open_30m")),
        min_eigenvalue=float(fcov.get("min_eigenvalue", 1.0e-10)),
        style_factors=tuple(str(s) for s in style),
        industry_field=str(exposures.get("industry_field", "barra_industry")),
        mkt_cap_field=str(exposures.get("mkt_cap_field", "mkt_cap")),
        idiosyncratic_mode=str(idio.get("mode", "auto")),
        specific_risk=dict(specific),
        factor_covariance=dict(fcov),
    )
