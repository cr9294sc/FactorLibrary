"""期货市场 Profile 实现 (`FuturesProfile`, markets/futures/profile.py)。"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import factorlib_core
import numpy as np
import yaml

from factorlib.core.catalog import RECOMMENDED_POSTPROCESS_PRESETS
from factorlib.core.extensions import ExtensionPackMeta, discover_extension_packs
from factorlib.core.panel import Panel
from factorlib.core.probe import PostprocessSpec
from factorlib.markets.futures.backtest import FuturesBacktester
from factorlib.markets.futures.config import PortfolioConfig
from factorlib.markets.futures.etl.fields import AUX_BACKTEST_FIELDS
from factorlib.markets.futures.extensions import FuturesMinutePackBuilder
from factorlib.markets.futures.portfolio import build_futures_portfolio_weights
from factorlib.markets.futures.styles import compute_futures_styles
from factorlib.markets.profile import (
    Backtester,
    CostModelSpec,
    ExecutionRules,
    MinutePackBuilder,
    PanelSpec,
    ResearchPaths,
)


class FuturesProfile:
    """商品与金融期货研究域 `MarketProfile` 实现。"""

    name: str = "futures"

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else Path(".")

    def paths(self, version: str = "v1") -> ResearchPaths:
        derived_dir = self.root / "data" / "derived" / "futures"
        return ResearchPaths(
            market="futures",
            version=version,
            raw_dir=self.root / "exports",
            derived_dir=derived_dir,
            panel_dir=derived_dir / version,
            db_path=self.root / "data" / "registry" / "factors.sqlite",
            runs_dir=self.root / "runs",
            config_dir=self.root / "configs" / "futures",
            extensions_dir=self.root / "data" / "extensions" / "futures",
        )

    def config_path(self, kind: str) -> Path:
        mapping = {
            "data": "data.yaml",
            "universe": "universe.yaml",
            "fees": "fees.yaml",
            "backtest": "backtest.yaml",
            "gp": "gp_default.yaml",
            "ml": "ml_default.yaml",
        }
        fname = mapping.get(kind.strip().lower())
        if fname is None:
            raise ValueError(f"未知的配置类型 {kind!r}，可选: {sorted(mapping.keys())}")
        return self.paths().config_dir / fname

    def load_panel(self, spec: PanelSpec | None = None) -> Panel:
        s = spec or PanelSpec()
        panel_dir = s.panel_dir or self.paths(s.version).panel_dir
        panel = Panel.load(
            panel_dir,
            fields_subset=s.fields_subset,
            load_labels=s.load_labels,
            aux_field_names=AUX_BACKTEST_FIELDS,
        )
        panel.meta.setdefault("market", self.name)
        if s.extensions:
            self.attach_extensions(panel, s.extensions)
        return panel

    def list_extensions(self) -> list[ExtensionPackMeta]:
        ext_dir = self.paths().extensions_dir
        if ext_dir is None:
            return []
        return discover_extension_packs(ext_dir, market=self.name)

    def attach_extensions(
        self,
        panel: Panel,
        pack_ids: Sequence[str],
        *,
        overwrite: bool = False,
    ) -> Panel:
        ext_dir = self.paths().extensions_dir
        for pid in pack_ids:
            panel.attach_extension(pid, extensions_dir=ext_dir, overwrite=overwrite)
        return panel

    def minute_pack_builder(self) -> MinutePackBuilder:
        return FuturesMinutePackBuilder(root=self.root)

    def build_labels(self, panel: Panel, horizons: Sequence[int]) -> dict[str, np.ndarray]:
        """基于 panel 中的 `exec_vwap` 与 `exec_vwap_old` 调用 Rust 构造期货链式标签。"""
        T, N = panel.shape
        exec_p = (
            panel.get_any_field("exec_vwap")
            if panel.has_any_field("exec_vwap")
            else panel.get_field("close")
        )
        exec_old = (
            panel.get_any_field("exec_vwap_old") if panel.has_any_field("exec_vwap_old") else exec_p
        )
        step = np.full((T, N), np.nan, dtype=np.float64, order="F")
        if T >= 2:
            valid = (
                (exec_p[:-1] > 0.0)
                & (exec_old[1:] > 0.0)
                & np.isfinite(exec_p[:-1])
                & np.isfinite(exec_old[1:])
            )
            step[:-1] = np.where(valid, exec_old[1:] / exec_p[:-1] - 1.0, np.nan)
        raw = factorlib_core.compound_forward_labels(step, [int(h) for h in horizons])
        return {k: np.asfortranarray(v, dtype=np.float64) for k, v in raw.items()}

    def style_factors(self, panel: Panel) -> dict[str, np.ndarray]:
        return compute_futures_styles(panel)

    def compute_idiosyncratic_labels(
        self,
        panel: Panel,
        horizons: Sequence[int] = (5,),
        exec_clock: str = "day_open_30m",
    ) -> dict[str, np.ndarray]:
        """严格因果拟合期货 14 因子风险模型并返回纯特质收益标签字典。"""
        from factorlib.markets.futures.risk_model import FuturesRiskModel

        eff_clock = exec_clock
        if panel.meta.get("synthetic") and not panel.has_any_field("exec_vwap_day_open"):
            eff_clock = "default"
        rm = FuturesRiskModel.fit(panel, exec_clock=eff_clock)
        return rm.compute_idiosyncratic_labels(horizons=tuple(int(h) for h in horizons))

    def default_postprocess(self) -> PostprocessSpec:
        return list(RECOMMENDED_POSTPROCESS_PRESETS["standard"])

    def execution_rules(self) -> ExecutionRules:
        return ExecutionRules(
            t_plus_one=False,
            allow_short=True,
            lot_size=1,
            price_limit_aware=True,
            entry_window="vwap_open_30m",
            price_basis="raw",
        )

    def backtester(self) -> Backtester:
        fees_path = self.paths().config_dir / "fees.yaml"
        return FuturesBacktester(fees_config_path=fees_path)

    def cost_model(self) -> CostModelSpec:
        fees_path = self.paths().config_dir / "fees.yaml"
        raw: dict[str, Any] = {}
        if fees_path.exists():
            with fees_path.open("r", encoding="utf-8") as fh:
                raw = yaml.safe_load(fh) or {}
        default = raw.get("default", {})
        return CostModelSpec(
            market=self.name,
            fee_type=str(default.get("fee_type", "rate")),
            buy_fee_rate=float(default.get("open", 0.00005)),
            sell_fee_rate=float(default.get("close", 0.00005)),
            slip_ticks=float(default.get("slip_ticks", 1.0)),
            per_symbol=dict(raw.get("products", {})),
        )

    def build_weights(
        self,
        scores: np.ndarray,
        returns: np.ndarray,
        mask: np.ndarray,
        config: Any | None = None,
        panel: Panel | None = None,
    ) -> np.ndarray:
        del panel
        cfg = config if isinstance(config, PortfolioConfig) else PortfolioConfig()
        return build_futures_portfolio_weights(scores=scores, returns=returns, mask=mask, cfg=cfg)
