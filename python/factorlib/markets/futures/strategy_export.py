"""期货工作台 3-Tab 资产导出生成器 (markets/futures/strategy_export.py)。

生成三类可独立复现产物：
1. YAML 完整配置快照 (`render_futures_backtest_yaml`);
2. CLI 一键复现命令 (`render_futures_cli_command`);
3. 可在 Stage 4 `custom` 模式或独立脚本运行的 `StrategyBase` Python 策略代码 (`render_futures_strategy_py`)。
"""

from __future__ import annotations

import shlex
from collections.abc import Mapping
from typing import Any

import yaml


def _extract_sections(body: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    raw = dict(body or {})
    data = dict(raw.get("data") or {})
    raw_factors = raw.get("factors")
    if isinstance(raw_factors, list):
        factors = {
            "pool": raw_factors,
            "current_postprocess": list(raw.get("current_postprocess") or []),
        }
    elif isinstance(raw_factors, dict):
        factors = dict(raw_factors)
    else:
        factors = {"pool": [], "current_postprocess": list(raw.get("current_postprocess") or [])}
    pred = dict(raw.get("predictions") or {})
    pos = dict(raw.get("positions") or {})
    orders = dict(raw.get("orders") or {})
    return {
        "data": data,
        "factors": factors,
        "predictions": pred,
        "positions": pos,
        "orders": orders,
        "raw": raw,
    }


def render_futures_backtest_yaml(body: Mapping[str, Any] | None = None) -> str:
    """导出期货全链路六阶闭环 YAML 配置快照。"""
    sec = _extract_sections(body)
    d_cfg = sec["data"]
    f_cfg = sec["factors"]
    p_cfg = sec["predictions"]
    pos_cfg = sec["positions"]
    o_cfg = sec["orders"]

    style_bounds = {
        str(item["factor"]).upper(): float(item["bound"])
        for item in (pos_cfg.get("style_bounds") or [])
        if isinstance(item, dict) and item.get("factor") and item.get("bound") not in (None, "")
    }
    sector_bounds = {
        str(item["sector"]).strip(): float(item["bound"])
        for item in (pos_cfg.get("sector_bounds") or [])
        if isinstance(item, dict) and item.get("sector") and item.get("bound") not in (None, "")
    }

    payload = {
        "market": "futures",
        "data": {
            "version": str(d_cfg.get("version") or "v2"),
            "start_date": d_cfg.get("start_date"),
            "end_date": d_cfg.get("end_date"),
            "asset_class": str(d_cfg.get("asset_class") or "all"),
            "sectors": list(d_cfg.get("sectors") or []),
            "exec_clock": str(o_cfg.get("exec_clock") or d_cfg.get("exec_clock") or "day_open_30m"),
            "min_adv20_turnover": float(d_cfg.get("min_adv20_turnover") or 50_000_000.0),
            "min_listed_days": int(d_cfg.get("min_listed_days") or 60),
            "min_days_to_expiry": int(d_cfg.get("min_days_to_expiry") or 5),
        },
        "factors": f_cfg,
        "predictions": {
            "method": str(p_cfg.get("method") or "direct"),
            "strategy_style": str(
                p_cfg.get("strategy_style") or pos_cfg.get("strategy_style") or "cs"
            ),
            "target_label": str(d_cfg.get("target_label") or p_cfg.get("target_label") or "y_5"),
        },
        "positions": {
            "mode": str(pos_cfg.get("mode") or "rule"),
            "strategy_style": str(
                pos_cfg.get("strategy_style") or p_cfg.get("strategy_style") or "cs"
            ),
            "target_volatility": float(pos_cfg.get("target_volatility") or 0.12),
            "max_single_weight": float(pos_cfg.get("max_single_weight") or 0.12),
            "max_gross_leverage": float(pos_cfg.get("max_gross_leverage") or 2.0),
            "rebalance_buffer": float(pos_cfg.get("rebalance_buffer") or 0.0),
            "risk_aversion": float(pos_cfg.get("risk_aversion") or 1.0),
            "turnover_penalty": float(pos_cfg.get("turnover_penalty") or 0.002),
            "horizon_enabled": bool(pos_cfg.get("horizon_enabled", False)),
            "style_bounds": style_bounds,
            "sector_bounds": sector_bounds,
        },
        "execution": {
            "init_cash": float(
                o_cfg.get("initial_capital") or o_cfg.get("init_cash") or 20_000_000.0
            ),
            "exec_clock": str(o_cfg.get("exec_clock") or d_cfg.get("exec_clock") or "day_open_30m"),
            "max_margin_ratio": float(o_cfg.get("max_margin_ratio") or 0.50),
            "margin_safety_multiplier": float(o_cfg.get("margin_safety_multiplier") or 1.1),
            "lot_rounding": str(o_cfg.get("lot_rounding") or "round"),
            "fee_mode": str(o_cfg.get("fee_mode") or "realistic"),
            "flat_fee_rate": float(o_cfg.get("flat_fee_rate") or 0.0),
            "slip_bps": float(o_cfg.get("slip_bps") or 0.0),
            "use_panel_specs": bool(o_cfg.get("use_panel_specs", True)),
        },
    }
    return yaml.safe_dump(payload, allow_unicode=True, sort_keys=False)


def render_futures_cli_command(body: Mapping[str, Any] | None = None) -> str:
    """生成对应本次期货闭环实验的一键 CLI 复现命令。"""
    sec = _extract_sections(body)
    d_cfg = sec["data"]
    f_cfg = sec["factors"]
    p_cfg = sec["predictions"]
    pos_cfg = sec["positions"]
    o_cfg = sec["orders"]

    parts: list[str] = [".venv/bin/python", "scripts/run_futures_backtest.py"]
    parts.extend(["--version", str(d_cfg.get("version") or "v2")])
    if d_cfg.get("start_date"):
        parts.extend(["--start", str(d_cfg["start_date"])])
    if d_cfg.get("end_date"):
        parts.extend(["--end", str(d_cfg["end_date"])])
    asset_cls = str(d_cfg.get("asset_class") or "all").strip()
    if asset_cls and asset_cls != "all":
        parts.extend(["--asset-class", asset_cls])
    sectors = [str(s).strip() for s in (d_cfg.get("sectors") or []) if str(s).strip()]
    if sectors:
        parts.extend(["--sectors", shlex.quote(",".join(sectors))])

    pool = list(f_cfg.get("pool") or [])
    expr = str(sec["raw"].get("ad_hoc_expr") or "").strip()
    if not expr and pool:
        first = pool[0]
        if isinstance(first, dict) and str(first.get("type", "expression")).lower() == "expression":
            expr = str(first.get("code") or first.get("expression") or "").strip()
    if expr:
        parts.extend(["--factor", shlex.quote(expr)])

    style = (
        str(pos_cfg.get("strategy_style") or p_cfg.get("strategy_style") or "cs").strip().lower()
    )
    parts.extend(["--strategy-style", style])
    parts.extend(["--pos-mode", str(pos_cfg.get("mode") or "rule").strip().lower()])
    parts.extend(
        ["--exec-clock", str(o_cfg.get("exec_clock") or d_cfg.get("exec_clock") or "day_open_30m")]
    )
    fee_mode = str(o_cfg.get("fee_mode") or "realistic").strip().lower()
    parts.extend(["--fee-mode", fee_mode])
    if fee_mode == "flat":
        parts.extend(["--flat-fee-rate", str(o_cfg.get("flat_fee_rate") or 0.0003)])
    if float(o_cfg.get("slip_bps") or 0.0) > 0.0:
        parts.extend(["--slip-bps", str(o_cfg["slip_bps"])])
    parts.extend(["--target-vol", str(pos_cfg.get("target_volatility") or 0.12)])
    parts.extend(["--max-single-weight", str(pos_cfg.get("max_single_weight") or 0.12)])
    parts.extend(["--max-gross-leverage", str(pos_cfg.get("max_gross_leverage") or 2.0)])
    parts.extend(["--max-margin-ratio", str(o_cfg.get("max_margin_ratio") or 0.50)])
    parts.extend(
        ["--init-cash", str(o_cfg.get("initial_capital") or o_cfg.get("init_cash") or 20_000_000.0)]
    )
    return " ".join(parts)


def render_futures_strategy_py(body: Mapping[str, Any] | None = None) -> str:
    """导出可直接在 Stage 4 custom 模式或 CLI 执行的 ``futures_strategy.py`` 代码。"""
    sec = _extract_sections(body)
    pos_cfg = sec["positions"]
    p_cfg = sec["predictions"]

    style = (
        str(pos_cfg.get("strategy_style") or p_cfg.get("strategy_style") or "cs").strip().lower()
    )
    max_single = float(pos_cfg.get("max_single_weight") or 0.12)
    max_gross = float(pos_cfg.get("max_gross_leverage") or 2.0)
    target_vol = float(pos_cfg.get("target_volatility") or 0.12)

    return f'''"""FactorLibrary 导出的期货闭环 StrategyBase 策略 (futures_strategy.py)。

兼容 `FuturesPortfolioOptimizer(mode="custom")` 因果沙箱（仅访问 `<= t` 历史只读属性）。
"""

from __future__ import annotations

import numpy as np

try:
    from factorlib.core.optimizer_base import StrategyBase
except ImportError:
    class StrategyBase:  # type: ignore[no-redef]
        def __init__(self, config=None, dataloader=None):
            self.config = dict(config or {{}})
            self.dataloader = dataloader


class ExportedFuturesStrategy(StrategyBase):
    """期货{("横截面多空波动率平价" if style == "cs" else "时序 CTA 波动率定标")}策略。"""

    def __init__(self, config=None, dataloader=None) -> None:
        super().__init__(config=config, dataloader=dataloader)
        self.strategy_style = str(self.config.get("strategy_style", "{style}"))
        self.max_single = float(self.config.get("max_single_weight", {max_single}))
        self.max_gross = float(self.config.get("max_gross_leverage", {max_gross}))
        self.target_vol = float(self.config.get("target_volatility", {target_vol}))

    def generate_positions(self, signals, last_hold):  # noqa: ARG002
        if hasattr(signals, "items"):
            keys = list(signals.keys())
            raw = np.array([float(signals[k]) for k in keys], dtype=np.float64)
        else:
            keys = list(range(len(signals)))
            raw = np.asarray(signals, dtype=np.float64)

        valid = np.isfinite(raw)
        w = np.zeros_like(raw)
        if not np.any(valid):
            return dict(zip(keys, w.tolist(), strict=False))

        s = np.where(valid, raw, 0.0)
        if self.strategy_style == "cs":
            s[valid] = s[valid] - float(np.mean(s[valid]))

        if self.dataloader is not None and hasattr(self.dataloader, "vol"):
            vols = np.asarray(self.dataloader.vol, dtype=np.float64)
            all_syms = getattr(self.dataloader, "symbols", None)
            if all_syms is not None and len(all_syms) == vols.size:
                vol_map = dict(zip(all_syms, vols.tolist(), strict=False))
                aligned_vols = np.array(
                    [float(vol_map.get(k, 0.20)) for k in keys], dtype=np.float64
                )
                s = s / np.maximum(aligned_vols, 0.02)
            elif vols.size == len(keys):
                s = s / np.maximum(vols, 0.02)

        abs_sum = float(np.sum(np.abs(s)))
        if abs_sum > 1e-12:
            w = s * (min(self.max_gross, self.target_vol * 8.0) / abs_sum)
            w = np.clip(w, -self.max_single, self.max_single)
            gross = float(np.sum(np.abs(w)))
            if gross > self.max_gross > 0.0:
                w = w * (self.max_gross / gross)

        return dict(zip(keys, w.tolist(), strict=False))
'''


__all__ = [
    "render_futures_backtest_yaml",
    "render_futures_cli_command",
    "render_futures_strategy_py",
]
