"""期货数据、品种池与回测配置。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from factorlib.core.config import CapitalConfig, _load_yaml, _parse_date, _resolve, _section
from factorlib.core.errors import ConfigError


@dataclass(frozen=True)
class DominantConfig:
    rule: int = 3
    rank: int = 1

    def __post_init__(self) -> None:
        if self.rule not in (0, 1, 2, 3):
            raise ConfigError(f"dominant.rule 必须在 0..3, 实际 {self.rule}")
        if self.rank not in (1, 2, 3):
            raise ConfigError(f"dominant.rank 必须在 1..3, 实际 {self.rank}")


@dataclass(frozen=True)
class AdjustConfig:
    method: str = "prev_close_ratio"
    verify_with_ex_factor: bool = True
    verify_tolerance: float = 0.0005

    def __post_init__(self) -> None:
        if self.method != "prev_close_ratio":
            raise ConfigError(f"目前仅支持 adjust.method=prev_close_ratio, 实际 {self.method!r}")
        if self.verify_tolerance <= 0:
            raise ConfigError("adjust.verify_tolerance 必须 > 0")


@dataclass(frozen=True)
class ExecPriceConfig:
    window_minutes: int = 30
    calc_method: str = "vwap_close_volume"
    default_clock: str = "day_open_30m"

    def __post_init__(self) -> None:
        if self.window_minutes <= 0:
            raise ConfigError("exec_price.window_minutes 必须 > 0")
        if self.calc_method != "vwap_close_volume":
            # 严禁使用 turnover/volume (郑商所成交额历史置零, 见审计 R3)
            raise ConfigError("exec_price.calc_method 只允许 vwap_close_volume")
        if self.default_clock not in ("day_open_30m", "session_open_30m"):
            raise ConfigError(
                f"exec_price.default_clock 只允许 'day_open_30m' 或 'session_open_30m', 实际 {self.default_clock!r}"
            )


@dataclass(frozen=True)
class MemberRankConfig:
    enabled: bool = True
    top_n: int = 20
    delta_lag: int = 5


@dataclass(frozen=True)
class FeaturesConfig:
    intraday_minute_features: bool = True
    roll_yield: bool = True
    warehouse_stocks: bool = True
    member_rank: MemberRankConfig = field(default_factory=MemberRankConfig)


@dataclass(frozen=True)
class MinuteFeaturesConfig:
    max_gap_minutes: int = 60
    night_start_hour: int = 18
    night_end_hour: int = 3


@dataclass(frozen=True)
class WarehouseConfig:
    chg_lag: int = 5
    z_window: int = 60
    z_min_samples: int = 30
    eps: float = 1.0

    def __post_init__(self) -> None:
        if not (0 < self.z_min_samples <= self.z_window):
            raise ConfigError("warehouse.z_min_samples 必须在 (0, z_window] 内")


@dataclass(frozen=True)
class DataConfig:
    raw_dir: Path
    derived_dir: Path
    panel_version: str = "v1"
    dominant: DominantConfig = field(default_factory=DominantConfig)
    adjust: AdjustConfig = field(default_factory=AdjustConfig)
    exec_price: ExecPriceConfig = field(default_factory=ExecPriceConfig)
    start_date: date = date(2010, 1, 1)
    end_date: date = date(2026, 8, 31)
    features: FeaturesConfig = field(default_factory=FeaturesConfig)
    minute_features: MinuteFeaturesConfig = field(default_factory=MinuteFeaturesConfig)
    warehouse: WarehouseConfig = field(default_factory=WarehouseConfig)
    label_horizons: tuple[int, ...] = (1, 3, 5, 10, 20)
    alt_data_lag_days: int = 0

    def __post_init__(self) -> None:
        if self.start_date > self.end_date:
            raise ConfigError("timeline.start_date 不得晚于 end_date")
        if not self.label_horizons or any(h <= 0 for h in self.label_horizons):
            raise ConfigError("labels.horizons 必须为正整数列表")
        if self.alt_data_lag_days not in (0, 1):
            raise ConfigError("alt_data_lag_days 只允许 0 或 1")

    @property
    def panel_dir(self) -> Path:
        """派生面板输出目录 ``derived_dir/panel_version``。"""
        return self.derived_dir / self.panel_version

    def to_dict(self) -> dict[str, Any]:
        """可 JSON 序列化的完整配置快照 (用于元数据哈希)。"""
        out = asdict(self)
        out["raw_dir"] = str(self.raw_dir)
        out["derived_dir"] = str(self.derived_dir)
        out["start_date"] = self.start_date.isoformat()
        out["end_date"] = self.end_date.isoformat()
        out["label_horizons"] = list(self.label_horizons)
        return out

    def hash(self) -> str:
        """配置语义哈希 (不含路径, 路径变化不改变面板语义)。"""
        payload = self.to_dict()
        payload.pop("raw_dir", None)
        payload.pop("derived_dir", None)
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class UniverseConfig:
    min_adv20_turnover: float = 50_000_000.0
    min_listed_days: int = 60
    min_days_to_expiry: int = 5
    min_names_per_day: int = 10
    sectors: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.min_listed_days < 0 or self.min_days_to_expiry < 0:
            raise ConfigError("universe 天数阈值不得为负")
        if self.min_names_per_day < 1:
            raise ConfigError("evaluation.min_names_per_day 必须 >= 1")
        if self.sectors is not None:
            cleaned = tuple(str(s).strip() for s in self.sectors if str(s).strip())
            object.__setattr__(self, "sectors", cleaned if cleaned else None)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["sectors"] = list(self.sectors) if self.sectors is not None else None
        return out


def load_data_config(path: Path, root: Path | None = None) -> DataConfig:
    """加载 ``data.yaml``。相对路径以 ``root`` (默认当前工作目录) 为基准解析。"""
    root = Path(root) if root is not None else Path.cwd()
    raw = _load_yaml(path)

    for key in ("raw_dir", "derived_dir"):
        if key not in raw:
            raise ConfigError(f"data.yaml 缺少必填项 {key}")

    dom = _section(raw, "dominant")
    adj = _section(raw, "adjust")
    ex = _section(raw, "exec_price")
    tl = _section(raw, "timeline")
    feats = _section(raw, "features")
    mf = _section(raw, "minute_features")
    wh = _section(raw, "warehouse")
    mr_extra = _section(raw, "member_rank")
    lab = _section(raw, "labels")

    mr_feat = feats.get("member_rank", {})
    if isinstance(mr_feat, bool):
        mr_feat = {"enabled": mr_feat}
    member = MemberRankConfig(
        enabled=bool(mr_feat.get("enabled", True)),
        top_n=int(mr_feat.get("top_n", 20)),
        delta_lag=int(mr_extra.get("delta_lag", 5)),
    )
    features = FeaturesConfig(
        intraday_minute_features=bool(feats.get("intraday_minute_features", True)),
        roll_yield=bool(feats.get("roll_yield", True)),
        warehouse_stocks=bool(feats.get("warehouse_stocks", True)),
        member_rank=member,
    )

    kwargs: dict[str, Any] = {
        "raw_dir": _resolve(raw["raw_dir"], root),
        "derived_dir": _resolve(raw["derived_dir"], root),
        "panel_version": str(raw.get("panel_version", "v1")),
        "dominant": DominantConfig(**dom),
        "adjust": AdjustConfig(**adj),
        "exec_price": ExecPriceConfig(**ex),
        "features": features,
        "minute_features": MinuteFeaturesConfig(**mf),
        "warehouse": WarehouseConfig(**wh),
    }
    if "start_date" in tl:
        kwargs["start_date"] = _parse_date(tl["start_date"], "timeline.start_date")
    if "end_date" in tl:
        kwargs["end_date"] = _parse_date(tl["end_date"], "timeline.end_date")
    if "alt_data_lag_days" in raw or "alt_data_lag_days" in tl:
        kwargs["alt_data_lag_days"] = int(
            tl.get("alt_data_lag_days", raw.get("alt_data_lag_days", 0))
        )
    if "horizons" in lab:
        kwargs["label_horizons"] = tuple(int(h) for h in lab["horizons"])
    return DataConfig(**kwargs)


def load_universe_config(path: Path) -> UniverseConfig:
    """加载 ``universe.yaml``。"""
    raw = _load_yaml(path)
    liq = _section(raw, "liquidity")
    ev = _section(raw, "evaluation")
    raw_sectors = liq.get("sectors", raw.get("sectors"))
    if raw_sectors is not None:
        if isinstance(raw_sectors, str):
            sectors: tuple[str, ...] | None = tuple(
                s.strip() for s in raw_sectors.split(",") if s.strip()
            )
        else:
            sectors = tuple(str(s).strip() for s in raw_sectors if str(s).strip())
    else:
        sectors = None
    return UniverseConfig(
        min_adv20_turnover=float(liq.get("min_adv20_turnover", 50_000_000.0)),
        min_listed_days=int(liq.get("min_listed_days", 60)),
        min_days_to_expiry=int(liq.get("min_days_to_expiry", 5)),
        min_names_per_day=int(ev.get("min_names_per_day", 10)),
        sectors=sectors,
    )


@dataclass(frozen=True)
class PortfolioConfig:
    """组合权重优化与风控约束配置。"""

    mode: str = "cs"  # cs: 横截面多空 | ts: 时序 CTA
    target_volatility: float = 0.10
    vol_lookback: int = 20
    cov_shrink_lookback: int = 60
    max_single_weight: float = 0.15
    max_gross_leverage: float = 3.0
    rebalance_buffer: float = 0.01

    def __post_init__(self) -> None:
        if self.mode not in ("cs", "ts"):
            raise ConfigError(f"portfolio.mode 必须为 'cs' 或 'ts', 实际 {self.mode!r}")
        if self.target_volatility <= 0:
            raise ConfigError("portfolio.target_volatility 必须 > 0")
        if self.vol_lookback < 2:
            raise ConfigError("portfolio.vol_lookback 必须 >= 2")
        if self.cov_shrink_lookback < 2:
            raise ConfigError("portfolio.cov_shrink_lookback 必须 >= 2")
        if not (0 < self.max_single_weight <= 1.0):
            raise ConfigError("portfolio.max_single_weight 必须在 (0, 1] 之间")
        if self.max_gross_leverage <= 0:
            raise ConfigError("portfolio.max_gross_leverage 必须 > 0")
        if not (0 <= self.rebalance_buffer < 1.0):
            raise ConfigError("portfolio.rebalance_buffer 必须在 [0, 1) 之间")


@dataclass(frozen=True)
class ExecutionConfig:
    """实盘执行与保证金撮合约束配置。"""

    max_margin_ratio: float = 0.50
    margin_safety_multiplier: float = 1.1
    lot_rounding: str = "round"  # round | floor
    exec_clock: str = "default"  # default | day_open_30m | session_open_30m
    fee_mode: str = "realistic"  # realistic | flat
    flat_fee_rate: float = 0.0
    slip_bps: float = 0.0
    use_panel_specs: bool = True

    def __post_init__(self) -> None:
        if not (0 < self.max_margin_ratio <= 1.0):
            raise ConfigError("execution.max_margin_ratio 必须在 (0, 1] 之间")
        if self.margin_safety_multiplier < 1.0:
            raise ConfigError("execution.margin_safety_multiplier 必须 >= 1.0")
        if self.lot_rounding not in ("round", "floor"):
            raise ConfigError(
                f"execution.lot_rounding 必须为 'round' 或 'floor', 实际 {self.lot_rounding!r}"
            )
        if self.exec_clock not in ("default", "day_open_30m", "session_open_30m"):
            raise ConfigError(
                "execution.exec_clock 必须为 'default', 'day_open_30m' 或 'session_open_30m', "
                f"实际 {self.exec_clock!r}"
            )
        if self.fee_mode not in ("realistic", "flat"):
            raise ConfigError(
                f"execution.fee_mode 必须为 'realistic' 或 'flat', 实际 {self.fee_mode!r}"
            )
        if self.flat_fee_rate < 0.0:
            raise ConfigError("execution.flat_fee_rate 不得为负数")
        if self.slip_bps < 0.0:
            raise ConfigError("execution.slip_bps 不得为负数")


@dataclass(frozen=True)
class BacktestConfig:
    """期货实盘语义回测整体配置。"""

    capital: CapitalConfig = field(default_factory=CapitalConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)


def load_backtest_config(path: Path) -> BacktestConfig:
    """加载并强校验 ``backtest.yaml``。"""
    raw = _load_yaml(path)
    cap_sec = _section(raw, "capital")
    port_sec = _section(raw, "portfolio")
    exec_sec = _section(raw, "execution")

    return BacktestConfig(
        capital=CapitalConfig(**cap_sec),
        portfolio=PortfolioConfig(**port_sec),
        execution=ExecutionConfig(**exec_sec),
    )
