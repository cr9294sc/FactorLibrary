"""A 股分位等权多头组合构建器 (markets/stocks/portfolio.py)。

按重构计划 M1.6 设计：
- 分位等权多头（默认 Top 10%）；
- 支持可选行业中性选股 (`industry_neutral=True` 时在每个申万一级行业内按分位精选)；
- 单只个股权重上限 (`max_single_weight`) 与总杠杆归一化；
- 换手缓冲带 (`rebalance_buffer`)；
- **严禁使用全截面协方差矩阵**（避免大截面 N=5000 的病态求逆与内存膨胀）。
"""

from __future__ import annotations

import math

import numpy as np

from factorlib.core.portfolio import apply_turnover_buffer, clip_and_normalize_weights
from factorlib.markets.stocks.config import StockPortfolioConfig


def build_stocks_portfolio_weights(
    scores: np.ndarray,
    returns: np.ndarray,
    mask: np.ndarray,
    cfg: StockPortfolioConfig | None = None,
    sector: np.ndarray | None = None,
    *,
    rule_method: str = "quantile",
    top_n: int | None = None,
    weighting: str = "equal",
    rebal_days: int = 1,
) -> np.ndarray:
    """构建 A 股规则型多头目标权重矩阵 W (T x N, order='F')。

    支持：
    - `rule_method`: "quantile" (Top 分位分层) | "topn" (Top-N 持仓) | "signal_weight" (正信号加权)
    - `weighting`: "equal" (等权) | "signal" (按信号强度比例加权)
    - `rebal_days`: 调仓周期（交易日，默认 1 表示逐日调仓）
    - `cfg.industry_neutral`: 是否在每个行业内独立选股
    - `cfg.max_single_weight` 与 `cfg.rebalance_buffer`: 单票上限与换手缓冲带
    """
    del returns  # 股票组合构建不使用全协方差或历史波动率矩阵
    if cfg is None:
        cfg = StockPortfolioConfig()

    T, N = scores.shape
    if mask.shape != (T, N):
        raise ValueError(f"scores {scores.shape} 与 mask {mask.shape} 维度必须完全一致")
    if sector is not None and sector.shape != (T, N):
        raise ValueError(f"sector {sector.shape} 与 scores {scores.shape} 维度必须完全一致")

    method = str(rule_method or "quantile").strip().lower()
    w_mode = str(weighting or "equal").strip().lower()
    step_days = max(1, int(rebal_days or 1))

    eff_quantile = float(cfg.top_quantile)
    if method == "quantile" and top_n is not None and int(top_n) >= 2:
        eff_quantile = 1.0 / float(int(top_n))
    eff_quantile = max(0.001, min(1.0, eff_quantile))

    weights = np.zeros((T, N), dtype=np.float64, order="F")

    for t in range(T):
        s_row = scores[t, :]
        valid_mask = mask[t, :] & np.isfinite(s_row)
        active_idx = np.flatnonzero(valid_mask)
        k_active = len(active_idx)
        if k_active == 0:
            continue

        # 非调仓日沿用上一交易日有效持仓并重新归一化
        if t > 0 and step_days > 1 and (t % step_days != 0) and np.any(weights[t - 1, :] > 0.0):
            prev_valid = np.where(valid_mask, weights[t - 1, :], 0.0)
            prev_sum = float(np.sum(prev_valid))
            if prev_sum > 1e-12:
                weights[t, :] = prev_valid * (float(cfg.max_gross_leverage) / prev_sum)
                continue

        s_act = s_row[active_idx]
        if method == "signal_weight":
            med = float(np.nanmedian(s_act))
            pos_mask = s_act >= med
            selected_arr = active_idx[pos_mask] if np.any(pos_mask) else active_idx
        elif method == "topn":
            k_target = max(1, min(k_active, int(top_n or 50)))
            if cfg.industry_neutral and sector is not None:
                sec_row = sector[t, active_idx]
                finite_sec = np.isfinite(sec_row)
                if np.any(finite_sec):
                    codes = np.where(finite_sec, np.rint(sec_row).astype(np.int32), -1)
                    order = np.lexsort((-s_act, codes))
                    sorted_codes = codes[order]
                    sorted_idx = active_idx[order]
                    _, group_starts, group_counts = np.unique(
                        sorted_codes, return_index=True, return_counts=True
                    )
                    ratio = float(k_target) / float(k_active)
                    sel_parts = [
                        sorted_idx[st_i : st_i + max(1, int(math.ceil(cnt * ratio)))]
                        for st_i, cnt in zip(
                            group_starts.tolist(), group_counts.tolist(), strict=False
                        )
                    ]
                    selected_arr = (
                        np.concatenate(sel_parts) if sel_parts else np.empty(0, dtype=np.int64)
                    )
                else:
                    order = np.argsort(-s_act, kind="mergesort")
                    selected_arr = active_idx[order[:k_target]]
            else:
                order = np.argsort(-s_act, kind="mergesort")
                selected_arr = active_idx[order[:k_target]]
        else:
            if cfg.industry_neutral and sector is not None:
                sec_row = sector[t, active_idx]
                finite_sec = np.isfinite(sec_row)
                if np.any(finite_sec):
                    codes = np.where(finite_sec, np.rint(sec_row).astype(np.int32), -1)
                    order = np.lexsort((-s_act, codes))
                    sorted_codes = codes[order]
                    sorted_idx = active_idx[order]
                    _, group_starts, group_counts = np.unique(
                        sorted_codes, return_index=True, return_counts=True
                    )
                    sel_parts = [
                        sorted_idx[st_i : st_i + max(1, int(math.ceil(cnt * eff_quantile)))]
                        for st_i, cnt in zip(
                            group_starts.tolist(), group_counts.tolist(), strict=False
                        )
                    ]
                    selected_arr = (
                        np.concatenate(sel_parts) if sel_parts else np.empty(0, dtype=np.int64)
                    )
                else:
                    k_top = max(1, int(math.ceil(k_active * eff_quantile)))
                    order = np.argsort(-s_act, kind="mergesort")
                    selected_arr = active_idx[order[:k_top]]
            else:
                k_top = max(1, int(math.ceil(k_active * eff_quantile)))
                order = np.argsort(-s_act, kind="mergesort")
                selected_arr = active_idx[order[:k_top]]

        n_sel = len(selected_arr)
        if n_sel == 0:
            continue

        if w_mode == "signal" or method == "signal_weight":
            s_sel = s_row[selected_arr]
            s_min = float(np.nanmin(s_sel))
            shifted = np.maximum(s_sel - s_min + 1e-6, 1e-6)
            sh_sum = float(np.sum(shifted))
            if sh_sum > 1e-12:
                raw_w = shifted * (float(cfg.max_gross_leverage) / sh_sum)
            else:
                raw_w = np.full(
                    n_sel, float(cfg.max_gross_leverage) / float(n_sel), dtype=np.float64
                )
        else:
            raw_w = np.full(n_sel, float(cfg.max_gross_leverage) / float(n_sel), dtype=np.float64)

        capped_w = clip_and_normalize_weights(
            raw_w,
            max_single_weight=cfg.max_single_weight,
            max_gross_leverage=cfg.max_gross_leverage,
            long_only=cfg.long_only,
        )

        target_w_full = np.zeros(N, dtype=np.float64)
        target_w_full[selected_arr] = capped_w

        if t == 0:
            weights[0, :] = target_w_full
        else:
            weights[t, :] = apply_turnover_buffer(
                weights[t - 1, :],
                target_w_full,
                valid_mask,
                rebalance_buffer=cfg.rebalance_buffer,
                max_gross_leverage=cfg.max_gross_leverage,
            )

    return np.asfortranarray(weights, dtype=np.float64)
