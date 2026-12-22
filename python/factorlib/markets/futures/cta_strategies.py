"""商品与金融期货中低频时序 CTA 策略库与严格因果评估工具 (markets/futures/cta_strategies.py)。

全部策略继承 ``factorlib.core.optimizer_base.StrategyBase``，严格遵循无前视契约：
- 仅通过 ``self.dataloader``（``FuturesCausalDataLoader``）访问 ``<= t`` 历史切片；
- 价格类动量/均线/突破信号均基于同合约链式收益序列 ``settle_returns`` 构造无跳空累计对数价格指数，
  杜绝主连换月跳空差价污染趋势信号；
- 完整不依赖持久化可变实例状态，确保 ``FuturesPortfolioOptimizer(mode="custom")`` 单日
  ``solve_one_day`` 与全历史 ``build_weights`` 结果严格一致。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from factorlib.core.optimizer_base import StrategyBase
from factorlib.core.panel import Panel
from factorlib.markets.futures.adapter import FuturesMarketAdapter
from factorlib.markets.futures.optimizer import (
    FuturesCausalDataLoader,
    _clip_futures_weights,
    _resolve_futures_tradable_mask,
    _resolve_margin_and_multiplier_mats,
)
from factorlib.markets.futures.portfolio import _estimate_shrinkage_covariance
from factorlib.markets.futures.risk_model import FuturesRiskModel, compute_chained_daily_returns

INDEX_SYMBOLS: tuple[str, ...] = ("IH", "IF", "IC", "IM")
BOND_SYMBOLS: tuple[str, ...] = ("T", "TF", "TS", "TL")


def _soft_deadzone(u: np.ndarray, deadzone: float) -> np.ndarray:
    """将 ``[-1, 1]`` 连续分值施加软死区过滤 ``sign(u) * max(0, |u| - d) / (1 - d)``。"""
    d = float(np.clip(deadzone, 0.0, 0.95))
    arr = np.asarray(u, dtype=np.float64)
    if d <= 1e-12:
        return arr.copy()
    scale = 1.0 - d
    mag = np.maximum(np.abs(arr) - d, 0.0) / scale
    out = np.where(np.isfinite(arr), np.sign(arr) * mag, np.nan)
    return out


def _causal_rolling_pct_rank_tail(
    mat: np.ndarray,
    window: int,
    eval_steps: int,
    min_obs: int = 20,
) -> np.ndarray:
    """向量化计算矩阵最后 ``eval_steps`` 步严格因果滚动居中分位值 ``[-1, 1]``。"""
    n_rows, n_cols = mat.shape
    steps = max(1, min(int(eval_steps), max(1, n_rows)))
    out = np.full((steps, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return out

    win = max(5, int(window))
    eff_min = max(5, min(int(min_obs), win))
    start_u = n_rows - steps
    full_start = max(start_u, win - 1) if n_rows >= win else n_rows

    if full_start < n_rows:
        pad = mat[full_start - win + 1 : n_rows, :]
        # views shape: (n_full, n_cols, win)
        views = np.lib.stride_tricks.sliding_window_view(pad, win, axis=0)
        cur = views[:, :, -1]
        fin = np.isfinite(views)
        n_fin = np.sum(fin, axis=2)
        ok = np.isfinite(cur) & (n_fin >= eff_min)
        if np.any(ok):
            n_le = np.sum(fin & (views <= cur[:, :, None]), axis=2)
            p = (n_le.astype(np.float64) - 0.5) / np.maximum(n_fin.astype(np.float64), 1.0)
            row_off = full_start - start_u
            out[row_off:, :] = np.where(ok, 2.0 * p - 1.0, np.nan)

    for idx_u in range(0, full_start - start_u):
        u = start_u + idx_u
        seg = mat[max(0, u - win + 1) : u + 1, :]
        cur_u = mat[u, :]
        fin_u = np.isfinite(seg)
        n_fin_u = np.sum(fin_u, axis=0)
        ok_u = np.isfinite(cur_u) & (n_fin_u >= eff_min)
        if np.any(ok_u):
            n_le_u = np.sum(fin_u[:, ok_u] & (seg[:, ok_u] <= cur_u[ok_u][None, :]), axis=0)
            p_u = (n_le_u.astype(np.float64) - 0.5) / n_fin_u[ok_u].astype(np.float64)
            out[idx_u, ok_u] = 2.0 * p_u - 1.0
    return out


def _causal_ema_series(mat: np.ndarray, span: int) -> np.ndarray:
    """对 ``(L, M)`` 序列按严格因果时间先后做逐行 EMA 平滑并保留每行有效掩码。"""
    n_rows, n_cols = mat.shape
    if n_rows == 0 or n_cols == 0:
        return mat.copy()
    sp = max(1, int(span))
    if sp <= 1 or n_rows == 1:
        return mat.copy()

    alpha = 2.0 / float(sp + 1)
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    state = np.zeros(n_cols, dtype=np.float64)
    seen = np.zeros(n_cols, dtype=bool)
    for r in range(n_rows):
        row = mat[r, :]
        fin = np.isfinite(row)
        first = fin & (~seen)
        if np.any(first):
            state[first] = row[first]
            seen[first] = True
        upd = fin & seen & (~first)
        if np.any(upd):
            state[upd] = alpha * row[upd] + (1.0 - alpha) * state[upd]
        out[r, fin] = state[fin]
    return out


def _safe_col_std(mat: np.ndarray, *, min_obs: int = 3, default: float = np.nan) -> np.ndarray:
    """零 RuntimeWarning 的二维按列样本标准差，有效样本不足时返回 ``default``。"""
    _, n_cols = mat.shape
    out = np.full(n_cols, float(default), dtype=np.float64)
    if mat.shape[0] == 0 or n_cols == 0:
        return out
    fin = np.isfinite(mat)
    cnt = np.sum(fin, axis=0)
    ok = cnt >= max(2, int(min_obs))
    if not np.any(ok):
        return out
    sub = mat[:, ok]
    sub_f = fin[:, ok]
    n_ok = cnt[ok].astype(np.float64)
    sums = np.sum(np.where(sub_f, sub, 0.0), axis=0)
    means = sums / n_ok
    sq = np.sum(np.where(sub_f, np.square(sub - means[None, :]), 0.0), axis=0)
    out[ok] = np.sqrt(np.maximum(sq / np.maximum(n_ok - 1.0, 1.0), 0.0))
    return out


def _causal_ema_last(mat: np.ndarray, span: int) -> np.ndarray:
    """对 ``(L, M)`` 尾部窗口序列按严格时间先后做 EMA 平滑并返回末行 ``(M,)``。"""
    n_rows, n_cols = mat.shape
    if n_rows == 0 or n_cols == 0:
        return np.zeros(n_cols, dtype=np.float64)
    sp = max(1, int(span))
    if sp <= 1 or n_rows == 1:
        row = mat[-1, :]
        return np.where(np.isfinite(row), row, 0.0)

    alpha = 2.0 / float(sp + 1)
    state = np.zeros(n_cols, dtype=np.float64)
    seen = np.zeros(n_cols, dtype=bool)
    for r in range(n_rows):
        row = mat[r, :]
        fin = np.isfinite(row)
        first = fin & (~seen)
        if np.any(first):
            state[first] = row[first]
            seen[first] = True
        upd = fin & seen & (~first)
        if np.any(upd):
            state[upd] = alpha * row[upd] + (1.0 - alpha) * state[upd]
    last_fin = np.isfinite(mat[-1, :])
    return np.where(last_fin, state, np.nan)


def _chained_log_price_window(ret_win: np.ndarray) -> np.ndarray:
    """由链式同合约日收益率窗口生成无跳空累计对数价格指数 ``(L + 1, M)``。"""
    n_rows, n_cols = ret_win.shape
    log_px = np.zeros((n_rows + 1, n_cols), dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return log_px
    clipped = np.clip(np.where(np.isfinite(ret_win), ret_win, 0.0), -0.80, 3.0)
    log_px[1:, :] = np.cumsum(np.log1p(clipped), axis=0)
    return log_px


def _compute_ann_vols(
    ret_win: np.ndarray,
    active_idx: np.ndarray,
    *,
    vol_lookback: int = 20,
    min_ann_vol: float = 0.05,
) -> np.ndarray:
    """从链式日收益计算活跃品种的滚动年化波动率下限保护估计。"""
    k = active_idx.size
    if k == 0 or ret_win.shape[0] == 0:
        return np.full(k, max(0.20, min_ann_vol), dtype=np.float64)
    lb = max(5, int(vol_lookback))
    sub = ret_win[-min(ret_win.shape[0], lb) :, active_idx]
    vols = np.full(k, max(0.20, min_ann_vol), dtype=np.float64)
    for j in range(k):
        col = sub[:, j]
        fin = col[np.isfinite(col)]
        if fin.size >= 5:
            vols[j] = max(float(np.std(fin, ddof=1) * np.sqrt(252.0)), float(min_ann_vol))
    return vols


def _allocate_cta_weights(
    signals_act: np.ndarray,
    active_idx: np.ndarray,
    n_total: int,
    *,
    returns_win: np.ndarray,
    sectors: tuple[str, ...] | None,
    margin_rates: np.ndarray | None,
    tradable: np.ndarray,
    sizing_mode: str = "vol_target_lw_rp",
    vol_lookback: int = 20,
    cov_lookback: int = 120,
    target_volatility: float = 0.10,
    base_gross_leverage: float = 1.5,
    max_single_weight: float = 0.10,
    max_gross_leverage: float = 2.0,
    max_margin_ratio: float = 0.45,
    margin_safety_multiplier: float = 1.1,
    min_ann_vol: float = 0.05,
    sector_risk_budget: bool = True,
) -> np.ndarray:
    """将截面连续信号映射为满足风控与杠杆/保证金约束的目标权重矩阵行向量。"""
    w_full = np.zeros(n_total, dtype=np.float64)
    if active_idx.size == 0:
        return w_full

    sig = np.nan_to_num(np.asarray(signals_act, dtype=np.float64), nan=0.0)
    if np.all(np.abs(sig) < 1e-12):
        return w_full

    ann_vols = _compute_ann_vols(
        returns_win, active_idx, vol_lookback=vol_lookback, min_ann_vol=min_ann_vol
    )
    raw_w = sig / ann_vols

    # 板块风险预算：抑制品种数扎堆板块（如 农产品/能化）对组合总风险的过度主导
    if sector_risk_budget and sectors is not None and len(sectors) >= n_total:
        sec_counts: dict[str, int] = {}
        act_secs = [str(sectors[idx]) for idx in active_idx]
        for s_name, s_val in zip(act_secs, sig, strict=True):
            if abs(s_val) > 1e-12 and s_name:
                sec_counts[s_name] = sec_counts.get(s_name, 0) + 1
        if sec_counts:
            sec_mult = np.array(
                [1.0 / np.sqrt(float(max(1, sec_counts.get(s_name, 1)))) for s_name in act_secs],
                dtype=np.float64,
            )
            raw_w = raw_w * sec_mult

    gross_raw = float(np.sum(np.abs(raw_w)))
    if gross_raw < 1e-12:
        return w_full

    if str(sizing_mode).strip().lower() == "vol_target_lw_rp":
        cov_sub = returns_win[-min(returns_win.shape[0], max(20, int(cov_lookback))) :, active_idx]
        cov_mat = _estimate_shrinkage_covariance(cov_sub, list(active_idx), ann_vols)
        port_var = float(raw_w @ cov_mat @ raw_w)
        port_vol = float(np.sqrt(max(port_var, 1e-12)))
        if port_vol > 1e-6:
            scale = min(
                float(target_volatility) / port_vol,
                float(max_gross_leverage) / gross_raw,
            )
            w_act = raw_w * scale
        else:
            w_act = raw_w * (min(float(base_gross_leverage), float(max_gross_leverage)) / gross_raw)
    else:
        # 简单反波动率固定槽位预算：按 1/vol 容量归一化，信号强弱决定实际总杠杆利用率
        unit_cap = 1.0 / ann_vols
        if sector_risk_budget and sectors is not None and len(sectors) >= n_total:
            act_secs = [str(sectors[idx]) for idx in active_idx]
            sec_tot: dict[str, int] = {}
            for s_name in act_secs:
                if s_name:
                    sec_tot[s_name] = sec_tot.get(s_name, 0) + 1
            if sec_tot:
                unit_cap = unit_cap * np.array(
                    [1.0 / np.sqrt(float(max(1, sec_tot.get(sn, 1)))) for sn in act_secs],
                    dtype=np.float64,
                )
        cap_sum = float(np.sum(unit_cap))
        if cap_sum > 1e-12:
            w_act = raw_w * (float(base_gross_leverage) / cap_sum)
        else:
            w_act = raw_w

    w_full[active_idx] = w_act
    return _clip_futures_weights(
        w_full,
        max_single_weight=max_single_weight,
        max_gross_leverage=max_gross_leverage,
        margin_rates=margin_rates,
        margin_safety_multiplier=margin_safety_multiplier,
        max_margin_ratio=max_margin_ratio,
        tradable=tradable,
    )


def apply_causal_roll_buffer(
    weights: np.ndarray,
    panel: Panel,
    *,
    exec_clock: str = "day_open_30m",
    rebalance_buffer: float = 0.008,
    roll_buffer_dte: float = 35.0,
    roll_buffer_mult: float = 2.5,
    roll_inertia_ratio: float = 0.35,
    max_gross_leverage: float = 2.0,
) -> np.ndarray:
    """严格因果应用常规换手缓冲与临近换月窗平滑抑制（仅依赖 ``<= t`` 数据）。"""
    T, N = weights.shape
    out = np.asfortranarray(weights, dtype=np.float64).copy()
    if T <= 1 or float(rebalance_buffer) <= 0.0:
        return out

    dte_mat = (
        np.asarray(panel.get_any_field("days_to_expiry"), dtype=np.float64)
        if panel.has_any_field("days_to_expiry")
        else None
    )
    roll_mat = (
        np.asarray(panel.get_any_field("is_roll"), dtype=np.float64) > 0.5
        if panel.has_any_field("is_roll")
        else None
    )
    uni_mat = (
        np.asarray(panel.get_any_field("is_unilateral"), dtype=np.float64) > 0.5
        if panel.has_any_field("is_unilateral")
        else np.zeros((T, N), dtype=bool)
    )

    buf_base = max(0.0, float(rebalance_buffer))
    r_mult = max(1.0, float(roll_buffer_mult))
    r_dte = float(roll_buffer_dte)
    r_ratio = float(np.clip(roll_inertia_ratio, 0.0, 1.0))

    for t in range(1, T):
        trad = _resolve_futures_tradable_mask(panel, t, exec_clock=exec_clock)
        prev = out[t - 1, :]
        tgt = out[t, :].copy()

        near_roll = np.zeros(N, dtype=bool)
        if roll_mat is not None:
            near_roll |= roll_mat[t, :]
        if dte_mat is not None:
            dte_t = dte_mat[t, :]
            near_roll |= np.isfinite(dte_t) & (dte_t <= r_dte)

        eff_buf = np.where(near_roll, buf_base * r_mult, buf_base)
        hold_mask = trad & (np.abs(tgt - prev) < eff_buf)
        # 临近换月窗口对同方向小比例微调增强持仓惯性，避免换月前后无效加减仓
        if r_ratio > 0.0:
            same_sign = (tgt * prev) > 0.0
            small_rel = np.abs(tgt - prev) <= (r_ratio * np.abs(prev))
            hold_mask |= trad & near_roll & same_sign & small_rel

        locked_uni = uni_mat[t, :] & (np.abs(prev) > 1e-12)
        next_row = np.where(~trad, np.where(locked_uni, prev, 0.0), np.where(hold_mask, prev, tgt))

        gross = float(np.sum(np.abs(next_row)))
        if float(max_gross_leverage) > 0.0 and gross > float(max_gross_leverage):
            next_row = next_row * (float(max_gross_leverage) / gross)
        out[t, :] = next_row

    return np.asfortranarray(out, dtype=np.float64)


class _FuturesCtaBase(StrategyBase):
    """共享期货因果 CTA 策略辅助基类。"""

    def _safe_get_field(self, name: str, window: int) -> np.ndarray | None:
        if self.dataloader is None or not hasattr(self.dataloader, "get_field"):
            return None
        try:
            return np.asarray(self.dataloader.get_field(name, window=window), dtype=np.float64)
        except (KeyError, ValueError):
            return None

    def _resolve_active_context(
        self, signals: Any
    ) -> tuple[list[Any], np.ndarray, list[str], tuple[str, ...]] | None:
        if hasattr(signals, "items"):
            keys = list(signals.keys())
        else:
            keys = list(range(len(signals)))
        if not keys or self.dataloader is None:
            return None

        dl_syms = list(getattr(self.dataloader, "symbols", ()) or ())
        sym_to_col = {str(s): idx for idx, s in enumerate(dl_syms)}
        active_cols: list[int] = []
        active_syms: list[str] = []
        for k in keys:
            col = sym_to_col.get(str(k))
            if col is not None:
                active_cols.append(col)
                active_syms.append(str(k))
        if not active_cols:
            return None

        sectors = tuple(getattr(self.dataloader, "sectors", ()) or ())
        return keys, np.asarray(active_cols, dtype=np.int64), active_syms, sectors

    def _finalize_weights(
        self,
        keys: list[Any],
        signals_act: np.ndarray,
        active_idx: np.ndarray,
    ) -> dict[Any, float]:
        out = dict.fromkeys(keys, 0.0)
        dl = self.dataloader
        if dl is None or active_idx.size == 0:
            return out

        dl_syms = list(getattr(dl, "symbols", ()) or ())
        n_total = len(dl_syms)
        cov_lb = max(20, int(self.config.get("cov_lookback", 120)))
        vol_lb = max(5, int(self.config.get("vol_lookback", 20)))
        ret_hist = np.asarray(dl.settle_returns, dtype=np.float64)
        ret_win = ret_hist[-min(ret_hist.shape[0], max(cov_lb, vol_lb)) :, :]
        sectors = tuple(getattr(dl, "sectors", ()) or ())
        margin_rates = (
            np.asarray(dl.margin_rates, dtype=np.float64) if hasattr(dl, "margin_rates") else None
        )
        tradable = (
            np.asarray(dl.tradable_mask, dtype=bool)
            if hasattr(dl, "tradable_mask")
            else np.ones(n_total, dtype=bool)
        )

        w_full = _allocate_cta_weights(
            signals_act,
            active_idx,
            n_total,
            returns_win=ret_win,
            sectors=sectors,
            margin_rates=margin_rates,
            tradable=tradable,
            sizing_mode=str(self.config.get("sizing_mode", "vol_target_lw_rp")),
            vol_lookback=vol_lb,
            cov_lookback=cov_lb,
            target_volatility=float(self.config.get("target_volatility", 0.10)),
            base_gross_leverage=float(self.config.get("base_gross_leverage", 1.5)),
            max_single_weight=float(self.config.get("max_single_weight", 0.10)),
            max_gross_leverage=float(self.config.get("max_gross_leverage", 2.0)),
            max_margin_ratio=float(self.config.get("max_margin_ratio", 0.45)),
            margin_safety_multiplier=float(self.config.get("margin_safety_multiplier", 1.1)),
            min_ann_vol=float(self.config.get("min_ann_vol", 0.05)),
            sector_risk_budget=bool(self.config.get("sector_risk_budget", True)),
        )

        sym_to_col = {str(s): idx for idx, s in enumerate(dl_syms)}
        for k in keys:
            col = sym_to_col.get(str(k))
            if col is not None:
                out[k] = float(w_full[col])
        return out


class GeneralizedMemberHoldingsStrategy(_FuturesCtaBase):
    """按全市场统一规则 + 连续因果分位映射的泛化会员持仓 CTA 策略。

    针对传统研报逐品种查表 (``report_composite``) 过拟合问题做出两项结构化泛化：
    1. 基于 2011–2021 样本内因果实证，抛弃对非股指品种高频强反转的脆弱假设，
       改为跨板块统一的慢速净持仓流向顺势信号（``mr_net_ratio`` + ``mr_crowd2`` + ``mr_c3_60``）；
    2. 先对原始指标施加严格因果 EMA 平滑，再计算当前截面的单步连续因果滚动分位 + 软死区，
       将评估延迟压缩约 25× 同时消除离散二值阈值跳变与换手噪音。
    """

    DEFAULTS: dict[str, Any] = {
        "quantile_window": 200,
        "min_obs": 40,
        "deadzone": 0.15,
        "ema_span": 20,
        "net_ratio_weight": 0.45,
        "crowd2_weight": 0.35,
        "consist_weight": 0.20,
        "sizing_mode": "inv_vol_simple",
        "vol_lookback": 20,
        "cov_lookback": 120,
        "target_volatility": 0.10,
        "base_gross_leverage": 1.5,
        "max_single_weight": 0.10,
        "max_gross_leverage": 2.0,
        "max_margin_ratio": 0.45,
        "margin_safety_multiplier": 1.1,
        "min_ann_vol": 0.05,
        "sector_risk_budget": True,
    }

    def __init__(self, config: Mapping[str, Any] | None = None, dataloader: Any = None) -> None:
        merged = {**self.DEFAULTS, **dict(config or {})}
        super().__init__(config=merged, dataloader=dataloader)

    def compute_active_signals(
        self,
        active_cols: np.ndarray,
        active_syms: list[str],  # noqa: ARG002
        sectors: tuple[str, ...],  # noqa: ARG002
    ) -> np.ndarray:
        q_win = max(20, int(self.config["quantile_window"]))
        min_obs = max(10, min(int(self.config["min_obs"]), q_win))
        deadzone = float(self.config["deadzone"])
        ema_span = max(1, int(self.config["ema_span"]))
        # 仅对 [-(q_win + ema_span * 3):] 做因果 EMA，并在最后 1 步评估滚动分位（加速 ~25x）
        fetch_win = q_win + ema_span * 3 + 2

        def _smoothed_pct_rank_last(field_name: str) -> np.ndarray | None:
            mat = self._safe_get_field(field_name, fetch_win)
            if mat is None or mat.shape[0] == 0:
                return None
            sub = mat[:, active_cols]
            ema_mat = _causal_ema_series(sub, ema_span)
            rank_last = _causal_rolling_pct_rank_tail(ema_mat, q_win, 1, min_obs)[0]
            return _soft_deadzone(rank_last, deadzone)

        parts: list[tuple[np.ndarray, float]] = []
        r_net = _smoothed_pct_rank_last("mr_net_ratio")
        if r_net is not None:
            parts.append((r_net, float(self.config.get("net_ratio_weight", 0.45))))

        r_c2 = _smoothed_pct_rank_last("mr_crowd2")
        if r_c2 is not None:
            parts.append((r_c2, float(self.config.get("crowd2_weight", 0.35))))

        r_c3 = _smoothed_pct_rank_last("mr_c3_60")
        if r_c3 is None:
            r_c3 = _smoothed_pct_rank_last("mr_c3_20")
        if r_c3 is not None:
            parts.append((r_c3, float(self.config.get("consist_weight", 0.20))))

        if not parts:
            return np.zeros(active_cols.size, dtype=np.float64)

        num = np.zeros(active_cols.size, dtype=np.float64)
        den = np.zeros(active_cols.size, dtype=np.float64)
        for arr, w_p in parts:
            if w_p <= 0.0:
                continue
            fin = np.isfinite(arr)
            num += np.where(fin, w_p * arr, 0.0)
            den += np.where(fin, w_p, 0.0)
        sig = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)
        return np.clip(sig, -1.0, 1.0)

    def generate_positions(self, signals: Any, last_hold: Any) -> dict[Any, float]:  # noqa: ARG002
        ctx = self._resolve_active_context(signals)
        if ctx is None:
            keys = list(signals.keys()) if hasattr(signals, "items") else list(range(len(signals)))
            return dict.fromkeys(keys, 0.0)
        keys, active_cols, active_syms, sectors = ctx
        sig_act = self.compute_active_signals(active_cols, active_syms, sectors)
        return self._finalize_weights(keys, sig_act, active_cols)


class MultiHorizonTrendCtaStrategy(_FuturesCtaBase):
    """多周期时序趋势核心 + 展期/仓单/席位拥挤度与微结构门控过滤 CTA 策略。"""

    DEFAULTS: dict[str, Any] = {
        "tsmom_horizons": (20, 60, 120),
        "ema_pairs": ((10, 40), (20, 80)),
        "donchian_windows": (20, 60),
        "vol_lookback": 20,
        "cov_lookback": 120,
        "use_carry_filter": False,
        "carry_strength": 0.35,
        "use_inventory_filter": False,
        "inventory_strength": 0.30,
        "use_micro_crowd_filter": False,
        "crowd_damp": 0.65,
        "micro_damp": 0.65,
        "crowd_quantile_window": 120,
        "sizing_mode": "inv_vol_simple",
        "target_volatility": 0.10,
        "base_gross_leverage": 1.5,
        "max_single_weight": 0.10,
        "max_gross_leverage": 2.0,
        "max_margin_ratio": 0.45,
        "margin_safety_multiplier": 1.1,
        "min_ann_vol": 0.05,
        "sector_risk_budget": True,
    }

    def __init__(self, config: Mapping[str, Any] | None = None, dataloader: Any = None) -> None:
        merged = {**self.DEFAULTS, **dict(config or {})}
        super().__init__(config=merged, dataloader=dataloader)

    def _compute_trend_core(self, active_cols: np.ndarray) -> np.ndarray:
        dl = self.dataloader
        ret_full = np.asarray(dl.settle_returns, dtype=np.float64)
        max_h = max(
            [int(h) for h in self.config["tsmom_horizons"]]
            + [int(s) for _, s in self.config["ema_pairs"]] * 2
            + [int(w) for w in self.config["donchian_windows"]]
            + [40]
        )
        ret_win = ret_full[-min(ret_full.shape[0], max_h + 5) :, active_cols]
        n_r, k = ret_win.shape
        if n_r < 10 or k == 0:
            return np.zeros(k, dtype=np.float64)

        log_px = _chained_log_price_window(ret_win)
        # 日度链式收益 20d 波动率
        v_lb = min(n_r, max(10, int(self.config["vol_lookback"])))
        v_slice = ret_win[-v_lb:, :]
        daily_vol = _safe_col_std(v_slice, min_obs=3, default=0.012)
        daily_vol = np.maximum(daily_vol, 0.0025)

        # 1) 多周期 TSMOM: z = cum_log_ret / (daily_vol * sqrt(h)) -> tanh(z / 1.5)
        tsmom_list: list[np.ndarray] = []
        for h in self.config["tsmom_horizons"]:
            h_i = int(h)
            if n_r >= max(5, h_i // 2):
                eff_h = min(h_i, n_r)
                cum_r = log_px[-1, :] - log_px[-1 - eff_h, :]
                z_h = cum_r / (daily_vol * np.sqrt(float(eff_h)))
                tsmom_list.append(np.tanh(z_h / 1.5))
        s_tsmom = np.mean(tsmom_list, axis=0) if tsmom_list else np.zeros(k, dtype=np.float64)

        # 2) 多组 EMA 均线交叉 (严格基于无跳空链式对数价格)
        ema_list: list[np.ndarray] = []
        for fast_s, slow_s in self.config["ema_pairs"]:
            f_i, s_i = int(fast_s), int(slow_s)
            if log_px.shape[0] < max(8, f_i + 2):
                continue
            af = 2.0 / float(f_i + 1)
            as_ = 2.0 / float(s_i + 1)
            ef = log_px[0, :].copy()
            es = log_px[0, :].copy()
            for r in range(1, log_px.shape[0]):
                val = log_px[r, :]
                ef = af * val + (1.0 - af) * ef
                es = as_ * val + (1.0 - as_) * es
            diff = ef - es
            norm = daily_vol * np.sqrt(float(max(1, s_i - f_i)))
            ema_list.append(np.tanh(diff / np.maximum(norm, 1e-6) / 1.2))
        s_ema = np.mean(ema_list, axis=0) if ema_list else np.zeros(k, dtype=np.float64)

        # 3) Donchian 通道相对位置 2 * (P_t - min) / (max - min) - 1
        don_list: list[np.ndarray] = []
        for w_d in self.config["donchian_windows"]:
            w_i = min(int(w_d), log_px.shape[0] - 1)
            if w_i < 5:
                continue
            win_px = log_px[-(w_i + 1) :, :]
            hi = np.max(win_px, axis=0)
            lo = np.min(win_px, axis=0)
            span = hi - lo
            pos = np.where(
                span > 1e-8, 2.0 * (win_px[-1, :] - lo) / np.maximum(span, 1e-8) - 1.0, 0.0
            )
            don_list.append(np.clip(pos, -1.0, 1.0))
        s_don = np.mean(don_list, axis=0) if don_list else np.zeros(k, dtype=np.float64)

        return np.clip((s_tsmom + s_ema + s_don) / 3.0, -1.0, 1.0)

    def _apply_filters(
        self,
        s_trend: np.ndarray,
        active_cols: np.ndarray,
        active_syms: list[str],
        sectors: tuple[str, ...],
    ) -> np.ndarray:
        sig = s_trend.copy()
        trend_sign = np.sign(sig)

        # 1) 期限结构展期 Carry 门控: 顺贴水做多 / 顺升水做空增强, 逆期限结构降权
        if bool(self.config.get("use_carry_filter", False)):
            ry_mat = self._safe_get_field("ry_ann", 1)
            if ry_mat is None:
                ry_mat = self._safe_get_field("ry_main_sub", 1)
            if ry_mat is not None and ry_mat.shape[0] > 0:
                ry_row = ry_mat[-1, active_cols]
                carry_bull = np.where(np.isfinite(ry_row), np.tanh(ry_row / 0.15), 0.0)
                carry_align = trend_sign * carry_bull
                c_str = float(self.config.get("carry_strength", 0.35))
                g_carry = np.clip(1.0 + c_str * carry_align, 0.65, 1.35)
                sig = sig * g_carry

        # 2) 仓单库存 Inventory 门控: 低库存且去库共振增强, 高库存累库抑制追多
        if bool(self.config.get("use_inventory_filter", False)):
            wh_z = self._safe_get_field("wh_z60", 1)
            wh_chg = self._safe_get_field("wh_chg5", 1)
            inv_num = np.zeros_like(sig)
            inv_den = np.zeros_like(sig)
            if wh_z is not None and wh_z.shape[0] > 0:
                z_row = wh_z[-1, active_cols]
                ok = np.isfinite(z_row)
                inv_num += np.where(ok, -np.tanh(z_row / 1.5), 0.0)
                inv_den += np.where(ok, 1.0, 0.0)
            if wh_chg is not None and wh_chg.shape[0] > 0:
                c_row = wh_chg[-1, active_cols]
                ok = np.isfinite(c_row)
                inv_num += np.where(ok, -np.tanh(c_row / 0.10), 0.0)
                inv_den += np.where(ok, 1.0, 0.0)
            inv_bull = np.where(inv_den > 0.5, inv_num / np.maximum(inv_den, 1.0), 0.0)
            inv_align = trend_sign * inv_bull
            i_str = float(self.config.get("inventory_strength", 0.30))
            g_inv = np.clip(1.0 + i_str * inv_align, 0.70, 1.30)
            sig = sig * g_inv

        # 3) 席位拥挤度反身性止盈 + 日内分钟微结构尾部降仓
        if bool(self.config.get("use_micro_crowd_filter", False)):
            q_win = max(20, int(self.config.get("crowd_quantile_window", 120)))
            c1 = self._safe_get_field("mr_crowd1", q_win + 1)
            c3 = self._safe_get_field("mr_crowd3", q_win + 1)
            pcts: list[np.ndarray] = []
            for mat in (c1, c3):
                if mat is not None and mat.shape[0] > 0:
                    pr = _causal_rolling_pct_rank_tail(mat[:, active_cols], q_win, 1, min_obs=20)[0]
                    pcts.append(pr)
            if pcts:
                crowd_stack = np.vstack(pcts)
                fin = np.isfinite(crowd_stack)
                c_pct = np.where(
                    np.any(fin, axis=0),
                    np.sum(np.where(fin, crowd_stack, 0.0), axis=0)
                    / np.maximum(np.sum(fin, axis=0), 1.0),
                    0.0,
                )
                is_idx = np.array(
                    [
                        (sym.upper() in INDEX_SYMBOLS)
                        or (active_cols[i] < len(sectors) and sectors[active_cols[i]] == "金融")
                        for i, sym in enumerate(active_syms)
                    ],
                    dtype=bool,
                )
                # 非金融品种极端同向拥挤 (c_pct > 0.7 即85分位以上做多, 或 < -0.7 做空) 主动减仓
                overcrowded = (~is_idx) & (
                    ((sig > 0.0) & (c_pct > 0.70)) | ((sig < 0.0) & (c_pct < -0.70))
                )
                c_damp = float(self.config.get("crowd_damp", 0.65))
                sig = np.where(overcrowded, sig * c_damp, sig)

            # 分钟线上下行半方差非对称性与夜盘跳空反转风险过滤
            rv_up = self._safe_get_field("rv_up", 1)
            rv_dn = self._safe_get_field("rv_down", 1)
            m_damp = float(self.config.get("micro_damp", 0.65))
            if (
                rv_up is not None
                and rv_dn is not None
                and rv_up.shape[0] > 0
                and rv_dn.shape[0] > 0
            ):
                u_v = rv_up[-1, active_cols]
                d_v = rv_dn[-1, active_cols]
                ok_rv = np.isfinite(u_v) & np.isfinite(d_v) & ((u_v + d_v) > 1e-12)
                # (rv_up - rv_down)/(rv_up + rv_down): >0 偏上行突破波动, <0 偏下行抛压冲击
                asym = np.where(ok_rv, (u_v - d_v) / np.maximum(u_v + d_v, 1e-12), 0.0)
                # 多头遇到剧烈下行波 (-asym > 0.45) 或空头遇到剧烈上行逼空 (asym > 0.45)
                adverse_rv = (trend_sign * asym) < -0.45
                sig = np.where(adverse_rv, sig * m_damp, sig)

            sp_nd = self._safe_get_field("spread_night_day", 25)
            if sp_nd is not None and sp_nd.shape[0] >= 10:
                cur_sp = sp_nd[-1, active_cols]
                hist_sp = sp_nd[:-1, active_cols]
                std_sp = _safe_col_std(hist_sp, min_obs=5, default=np.nan)
                ok_sp = np.isfinite(cur_sp) & np.isfinite(std_sp) & (std_sp > 1e-8)
                z_sp = np.where(ok_sp, cur_sp / np.maximum(std_sp, 1e-8), 0.0)
                adverse_gap = (trend_sign * z_sp) < -2.0
                sig = np.where(adverse_gap, sig * m_damp, sig)

        return np.clip(sig, -1.25, 1.25)

    def compute_active_signals(
        self, active_cols: np.ndarray, active_syms: list[str], sectors: tuple[str, ...]
    ) -> np.ndarray:
        s_trend = self._compute_trend_core(active_cols)
        return self._apply_filters(s_trend, active_cols, active_syms, sectors)

    def generate_positions(self, signals: Any, last_hold: Any) -> dict[Any, float]:  # noqa: ARG002
        ctx = self._resolve_active_context(signals)
        if ctx is None:
            keys = list(signals.keys()) if hasattr(signals, "items") else list(range(len(signals)))
            return dict.fromkeys(keys, 0.0)
        keys, active_cols, active_syms, sectors = ctx
        sig_act = self.compute_active_signals(active_cols, active_syms, sectors)
        return self._finalize_weights(keys, sig_act, active_cols)


class BlendedFuturesCtaStrategy(_FuturesCtaBase):
    """多周期条件过滤趋势 CTA 与泛化会员持仓 CTA 的低相关融合策略。"""

    DEFAULTS: dict[str, Any] = {
        "trend_weight": 0.70,
        "member_weight": 0.30,
        "trend_config": {
            "use_carry_filter": True,
            "use_inventory_filter": True,
            "use_micro_crowd_filter": True,
        },
        "member_config": {},
        "sizing_mode": "vol_target_lw_rp",
        "vol_lookback": 20,
        "cov_lookback": 120,
        "target_volatility": 0.10,
        "base_gross_leverage": 1.5,
        "max_single_weight": 0.10,
        "max_gross_leverage": 2.0,
        "max_margin_ratio": 0.45,
        "margin_safety_multiplier": 1.1,
        "min_ann_vol": 0.05,
        "sector_risk_budget": True,
    }

    def __init__(self, config: Mapping[str, Any] | None = None, dataloader: Any = None) -> None:
        merged = {**self.DEFAULTS, **dict(config or {})}
        super().__init__(config=merged, dataloader=dataloader)

    def generate_positions(self, signals: Any, last_hold: Any) -> dict[Any, float]:  # noqa: ARG002
        ctx = self._resolve_active_context(signals)
        if ctx is None:
            keys = list(signals.keys()) if hasattr(signals, "items") else list(range(len(signals)))
            return dict.fromkeys(keys, 0.0)
        keys, active_cols, active_syms, sectors = ctx

        t_cfg = {**dict(self.config), **dict(self.config.get("trend_config") or {})}
        m_cfg = {**dict(self.config), **dict(self.config.get("member_config") or {})}
        trend_strat = MultiHorizonTrendCtaStrategy(config=t_cfg, dataloader=self.dataloader)
        member_strat = GeneralizedMemberHoldingsStrategy(config=m_cfg, dataloader=self.dataloader)

        s_trend = trend_strat.compute_active_signals(active_cols, active_syms, sectors)
        s_member = member_strat.compute_active_signals(active_cols, active_syms, sectors)

        tw = max(0.0, float(self.config.get("trend_weight", 0.70)))
        mw = max(0.0, float(self.config.get("member_weight", 0.30)))
        denom = max(tw + mw, 1e-12)
        blended = (tw * s_trend + mw * s_member) / denom
        return self._finalize_weights(keys, blended, active_cols)


def evaluate_strategy_causally(
    strategy_cls: type[StrategyBase],
    config: Mapping[str, Any],
    panel: Panel,
    *,
    exec_clock: str = "day_open_30m",
    risk_model: FuturesRiskModel | None = None,
    adapter: FuturesMarketAdapter | None = None,
    scores: np.ndarray | None = None,
    max_single_weight: float | None = None,
    max_gross_leverage: float | None = None,
    max_margin_ratio: float | None = None,
    margin_safety_multiplier: float = 1.1,
    rebalance_buffer: float = 0.0,
    roll_buffer_dte: float = 35.0,
    roll_buffer_mult: float = 2.5,
) -> np.ndarray:
    """在全面板上严格因果驱动 ``StrategyBase`` 逐日步进，生成 ``(T, N)`` 权重矩阵。

    复用 ``FuturesCausalDataLoader``（仅暴露 ``<= t`` 切片）与 ``_resolve_futures_tradable_mask``，
    避免每步重复 ``exec()`` 源码编译与冗余 14 因子协方差重构，输出与
    ``FuturesPortfolioOptimizer(mode="custom")`` 等价。
    """
    T, N = panel.shape
    adp = adapter or FuturesMarketAdapter()
    rm = risk_model or FuturesRiskModel.fit(panel, exec_clock=exec_clock)
    mult_mat, mr_mat = _resolve_margin_and_multiplier_mats(panel, adp)
    score_mat = (
        np.ones((T, N), dtype=np.float64, order="F")
        if scores is None
        else np.asarray(scores, dtype=np.float64)
    )
    loader = FuturesCausalDataLoader(
        panel,
        score_mat,
        rm,
        mr_mat,
        mult_mat,
        exec_clock=exec_clock,
    )
    inst = strategy_cls(config=dict(config), dataloader=loader)

    max_sw = float(
        max_single_weight
        if max_single_weight is not None
        else config.get("max_single_weight", 0.12)
    )
    max_gl = float(
        max_gross_leverage
        if max_gross_leverage is not None
        else config.get("max_gross_leverage", 2.0)
    )
    max_mr = float(
        max_margin_ratio if max_margin_ratio is not None else config.get("max_margin_ratio", 0.50)
    )

    weights = np.zeros((T, N), dtype=np.float64, order="F")
    sym_to_idx = {s: j for j, s in enumerate(panel.symbols)}
    for t in range(T):
        w_prev = weights[t - 1, :] if t > 0 else np.zeros(N, dtype=np.float64)
        trad = _resolve_futures_tradable_mask(panel, t, exec_clock=exec_clock)
        loader.set_step(t, w_prev, trad)
        valid_t = trad & np.isfinite(score_mat[t])
        idx_arr = np.flatnonzero(valid_t)
        if idx_arr.size == 0:
            raw_w = np.where(~trad, w_prev, 0.0)
        else:
            sig_arg = {panel.symbols[j]: float(score_mat[t, j]) for j in idx_arr}
            hold_arg = {
                panel.symbols[j]: float(w_prev[j]) for j in range(N) if abs(w_prev[j]) > 1e-12
            } or None
            pos_out = inst.generate_positions(sig_arg, hold_arg)
            raw_w = np.zeros(N, dtype=np.float64)
            if pos_out is not None and hasattr(pos_out, "items"):
                for ks, val in pos_out.items():
                    j_idx = sym_to_idx.get(str(ks))
                    if j_idx is not None and val is not None and np.isfinite(float(val)):
                        raw_w[j_idx] = float(val)
            raw_w = np.where(~trad, w_prev, raw_w)
            raw_w = _clip_futures_weights(
                raw_w,
                max_single_weight=max_sw,
                max_gross_leverage=max_gl,
                margin_rates=mr_mat[t],
                margin_safety_multiplier=margin_safety_multiplier,
                max_margin_ratio=max_mr,
            )
        weights[t, :] = raw_w

    if float(rebalance_buffer) > 0.0:
        weights = apply_causal_roll_buffer(
            weights,
            panel,
            exec_clock=exec_clock,
            rebalance_buffer=rebalance_buffer,
            roll_buffer_dte=roll_buffer_dte,
            roll_buffer_mult=roll_buffer_mult,
            max_gross_leverage=max_gl,
        )
    return np.asfortranarray(weights, dtype=np.float64)


def compute_chained_pnl_proxy(
    panel: Panel, weights: np.ndarray, *, exec_clock: str = "day_open_30m"
) -> np.ndarray:
    """用无未来函数同合约链式执行收益 ``r[t]`` 计算组合日度毛收益（用于多策略审计前快速对齐或基准校验）。"""
    ret = compute_chained_daily_returns(panel, exec_clock=exec_clock)
    T, _ = panel.shape
    out = np.zeros(T, dtype=np.float64)
    for t in range(1, T):
        r_t = np.where(np.isfinite(ret[t]), ret[t], 0.0)
        out[t] = float(np.dot(weights[t - 1], r_t))
    return out


__all__ = [
    "BOND_SYMBOLS",
    "BlendedFuturesCtaStrategy",
    "GeneralizedMemberHoldingsStrategy",
    "INDEX_SYMBOLS",
    "MultiHorizonTrendCtaStrategy",
    "apply_causal_roll_buffer",
    "compute_chained_pnl_proxy",
    "evaluate_strategy_causally",
]
