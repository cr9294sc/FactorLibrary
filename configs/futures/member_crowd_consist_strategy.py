"""基于期货会员持仓的拥挤度与一致性 CTA 择时策略模板 (configs/futures/member_crowd_consist_strategy.py)。

严格遵循因果闭环契约（仅读取 `self.dataloader.get_field(..., window)` <= t 历史切片）：
- 拥挤度策略（商品/国债做极端反转，股指做短线趋势延续）:
  `mr_crowd1 / mr_crowd2 / mr_crowd3` 分位数极端过滤 + 连续 m 日涨跌方向确认；
- 一致性策略（机构头部席位同步调仓做趋势跟随）:
  支持 6 类子信号 (`long_corr`, `short_corr`, `long_res`, `short_res`, `dual_res`, `power`)
  与三档预计算窗口 (`20`, `60`, `120`)；
- 支持两种配置模式：
  1. `mode = "uniform"`: 全品种统一超参基准（推荐先做防过拟合锁箱检验）；
  2. `mode = "report_composite"`: 对照研报第 10–11 节逐品种配置复现股指/国债/商品复合策略；
- 均支持规则一 (`hold_until_reverse` 持有至反向) 与规则二 (`daily_immediate` 每日即时调仓)，
  且完全不依赖持久化实例变量，单日 `solve-day` 与全历史 `build_weights` 结果严格一致。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from factorlib.core.optimizer_base import StrategyBase

INDEX_SYMBOLS: tuple[str, ...] = ("IH", "IF", "IC", "IM")
BOND_SYMBOLS: tuple[str, ...] = ("T", "TL")
COMMODITY_REPORT_SYMBOLS: tuple[str, ...] = ("AG", "CU", "RB", "M", "MA", "TA", "V", "FU")

# 研报 §10.1 入选拥挤度指标: symbol -> (crowd_field, hold_mode, quantile_window)
REPORT_CROWD_MAP: dict[str, tuple[str, str, int]] = {
    "IH": ("mr_crowd1", "hold_until_reverse", 200),
    "IF": ("mr_crowd1", "hold_until_reverse", 120),
    "IM": ("mr_crowd1", "hold_until_reverse", 60),
    "T": ("mr_crowd1", "daily_immediate", 250),
    "TL": ("mr_crowd1", "daily_immediate", 250),
    "AG": ("mr_crowd3", "hold_until_reverse", 200),
    "MA": ("mr_crowd3", "hold_until_reverse", 60),
    "TA": ("mr_crowd1", "hold_until_reverse", 300),
    "V": ("mr_crowd3", "hold_until_reverse", 20),
    "FU": ("mr_crowd1", "hold_until_reverse", 180),
}

# 研报 §10.2 入选一致性因子 (映射到预计算 20/60/120 窗口):
# symbol -> (consist_signal, consist_window, hold_mode, quantile_window)
REPORT_CONSIST_MAP: dict[str, tuple[str, int, str, int]] = {
    "IH": ("short_corr", 20, "daily_immediate", 60),
    "IF": ("long_corr", 20, "daily_immediate", 60),
    "IM": ("short_corr", 20, "hold_until_reverse", 60),
    "TL": ("long_res", 20, "daily_immediate", 60),
    "AG": ("long_res", 60, "daily_immediate", 120),
    "CU": ("long_res", 20, "daily_immediate", 60),
    "RB": ("long_res", 20, "daily_immediate", 60),
    "M": ("long_res", 120, "daily_immediate", 180),
    "MA": ("short_corr", 60, "hold_until_reverse", 120),
    "TA": ("dual_res", 20, "hold_until_reverse", 60),
    "V": ("dual_res", 20, "hold_until_reverse", 60),
    "FU": ("power", 20, "daily_immediate", 60),
}


def _nanquantile_2d_cols(
    mat: np.ndarray, q_low: float, q_high: float, min_obs: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """用 C 级 np.sort 向量化计算二维矩阵 (W, M) 每列的 [q_low, q_high] 分位数，零警告无 Python 循环。"""
    _, n_cols = mat.shape
    if n_cols == 0 or mat.shape[0] == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty, np.zeros(0, dtype=bool)
    n_fin = np.sum(np.isfinite(mat), axis=0)
    ok = n_fin >= min_obs
    ql = np.full(n_cols, np.nan, dtype=np.float64)
    qh = np.full(n_cols, np.nan, dtype=np.float64)
    if not np.any(ok):
        return ql, qh, ok
    sub_s = np.sort(mat[:, ok], axis=0)  # NaN 固定排至末尾
    cnt = n_fin[ok] - 1
    for q_val, dst in ((q_low, ql), (q_high, qh)):
        pos = cnt * float(q_val)
        lo_i = np.floor(pos).astype(np.int64)
        hi_i = np.ceil(pos).astype(np.int64)
        frac = pos - lo_i
        cols_ok = np.arange(cnt.size)
        v_lo = sub_s[lo_i, cols_ok]
        v_hi = sub_s[hi_i, cols_ok]
        dst[ok] = v_lo + frac * (v_hi - v_lo)
    return ql, qh, ok


def _vectorized_tail_quantile_flags(
    mat: np.ndarray,
    q_win: int,
    q_high: float,
    q_low: float,
    eval_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """向量化计算矩阵最后 ``eval_steps`` 步的滚动因果高低分位突破布尔矩阵 `(eval_steps, M)`。"""
    n_rows, n_cols = mat.shape
    steps = max(1, min(int(eval_steps), n_rows))
    start_u = n_rows - steps
    hi_out = np.zeros((steps, n_cols), dtype=bool)
    lo_out = np.zeros((steps, n_cols), dtype=bool)
    min_obs = max(10, q_win // 3)

    if n_cols == 0 or n_rows == 0:
        return hi_out, lo_out

    cur_vals = mat[start_u:, :]
    full_tail_start = max(start_u, q_win - 1) if n_rows >= q_win else n_rows
    if full_tail_start < n_rows:
        pad_slice = mat[full_tail_start - q_win + 1 : n_rows, :]
        # views shape: (n_full, n_cols, q_win)
        views = np.lib.stride_tricks.sliding_window_view(pad_slice, q_win, axis=0)
        n_fin = np.sum(np.isfinite(views), axis=2)
        row_off = full_tail_start - start_u
        cv_sub = cur_vals[row_off:, :]
        valid_sub = np.isfinite(cv_sub) & (n_fin >= min_obs)
        if np.any(valid_sub):
            s_views = np.sort(views, axis=2)  # C SIMD 排序，NaN 在末尾
            cnt = np.maximum(n_fin - 1, 0)
            rr = np.arange(s_views.shape[0])[:, None]
            cc = np.arange(n_cols)[None, :]
            pos_l = cnt * float(q_low)
            lo_il = np.floor(pos_l).astype(np.int64)
            hi_il = np.ceil(pos_l).astype(np.int64)
            ql_mat = s_views[rr, cc, lo_il] + (pos_l - lo_il) * (
                s_views[rr, cc, hi_il] - s_views[rr, cc, lo_il]
            )
            pos_h = cnt * float(q_high)
            lo_ih = np.floor(pos_h).astype(np.int64)
            hi_ih = np.ceil(pos_h).astype(np.int64)
            qh_mat = s_views[rr, cc, lo_ih] + (pos_h - lo_ih) * (
                s_views[rr, cc, hi_ih] - s_views[rr, cc, lo_ih]
            )
            hi_out[row_off:, :] = valid_sub & (cv_sub >= qh_mat)
            lo_out[row_off:, :] = valid_sub & (cv_sub <= ql_mat)

    for idx_u in range(0, full_tail_start - start_u):
        u = start_u + idx_u
        seg = mat[max(0, u - q_win + 1) : u + 1, :]
        ql, qh, ok_cols = _nanquantile_2d_cols(seg, q_low, q_high, min_obs)
        valid_u = ok_cols & np.isfinite(cur_vals[idx_u, :])
        hi_out[idx_u, valid_u] = cur_vals[idx_u, valid_u] >= qh[valid_u]
        lo_out[idx_u, valid_u] = cur_vals[idx_u, valid_u] <= ql[valid_u]
    return hi_out, lo_out


def _apply_hold_rule_batch(raw_sig: np.ndarray, hold_mode: str) -> np.ndarray:
    """对 `(eval_steps, M)` 原始信号矩阵批量应用规则一/规则二返回最后一步仓位 `(M,)`。"""
    if raw_sig.shape[0] == 0 or raw_sig.shape[1] == 0:
        return np.zeros(raw_sig.shape[1], dtype=np.float64)
    if hold_mode == "daily_immediate":
        return raw_sig[-1, :].astype(np.float64, copy=True)
    pos = np.zeros(raw_sig.shape[1], dtype=np.float64)
    for r in range(raw_sig.shape[0]):
        row = raw_sig[r, :]
        nz = np.abs(row) > 0.5
        if np.any(nz):
            pos[nz] = row[nz]
    return pos


class MemberCrowdConsistCtaStrategy(StrategyBase):
    """基于会员持仓拥挤度与一致性的双模式 CTA 择时策略 (`StrategyBase`)。"""

    DEFAULTS: dict[str, Any] = {
        "mode": "uniform",  # "uniform" | "report_composite"
        "asset_group": "all",  # "all" | "index" | "bond" | "commodity"
        "symbols": [],
        "sub_strategy": "composite",  # "composite" | "crowd" | "consist"
        "crowd_field": "mr_crowd1",  # "mr_crowd1" | "mr_crowd2" | "mr_crowd3"
        "consist_window": 20,  # 20 | 60 | 120
        "consist_signal": "power",  # power | dual_res | long_res | short_res | long_corr | short_corr
        "quantile_window": 120,
        "q_high": 0.85,
        "q_low": 0.15,
        "price_confirm_days": 2,
        "hold_mode": "hold_until_reverse",  # "hold_until_reverse" | "daily_immediate"
        "state_lookback": 60,
        "gross_leverage": 1.0,
        "index_symbols": list(INDEX_SYMBOLS),
    }

    def __init__(self, config: dict[str, Any] | None = None, dataloader: Any = None) -> None:
        merged = {**self.DEFAULTS, **dict(config or {})}
        super().__init__(config=merged, dataloader=dataloader)

    def _safe_get_field(self, name: str, window: int) -> np.ndarray | None:
        if self.dataloader is None or not hasattr(self.dataloader, "get_field"):
            return None
        try:
            return np.asarray(self.dataloader.get_field(name, window=window), dtype=np.float64)
        except (KeyError, ValueError):
            return None

    def _target_symbol_set(self, active_syms: list[str], mode: str) -> set[str]:
        explicit = [
            str(s).strip().upper() for s in (self.config.get("symbols") or []) if str(s).strip()
        ]
        if explicit:
            return set(explicit) & set(active_syms)

        grp = str(self.config.get("asset_group") or "all").strip().lower()
        if grp == "index":
            return set(INDEX_SYMBOLS) & set(active_syms)
        if grp == "bond":
            return set(BOND_SYMBOLS) & set(active_syms)
        if grp == "commodity":
            if mode == "report_composite":
                return set(COMMODITY_REPORT_SYMBOLS) & set(active_syms)
            non_com = set(INDEX_SYMBOLS) | set(BOND_SYMBOLS)
            return {s for s in active_syms if s not in non_com}
        if mode == "report_composite":
            rep_all = set(REPORT_CROWD_MAP.keys()) | set(REPORT_CONSIST_MAP.keys())
            return rep_all & set(active_syms)
        return set(active_syms)

    def _eval_crowd_group(
        self,
        *,
        syms: list[str],
        col_indices: list[int],
        crowd_field: str,
        q_win: int,
        hold_mode: str,
        index_set: set[str],
        field_cache: dict[str, np.ndarray | None],
    ) -> dict[str, float]:
        mat_full = field_cache.get(crowd_field)
        if mat_full is None or not syms:
            return {s: 0.0 for s in syms}

        state_lb = max(15, int(self.config.get("state_lookback", 60)))
        eval_steps = state_lb if hold_mode == "hold_until_reverse" else 1
        need_rows = min(mat_full.shape[0], q_win + eval_steps - 1)
        sub_mat = mat_full[-need_rows:, col_indices]
        steps = min(eval_steps, sub_mat.shape[0])

        q_hi = float(self.config.get("q_high", 0.85))
        q_lo = float(self.config.get("q_low", 0.15))
        m_days = max(0, int(self.config.get("price_confirm_days", 2)))
        hi_flag, lo_flag = _vectorized_tail_quantile_flags(sub_mat, q_win, q_hi, q_lo, steps)

        up_ok = np.ones((steps, len(syms)), dtype=bool)
        dn_ok = np.ones((steps, len(syms)), dtype=bool)
        close_full = field_cache.get("close")
        if m_days > 0 and close_full is not None:
            px = close_full[-min(close_full.shape[0], steps + m_days) :, col_indices]
            rets = np.full_like(px, np.nan)
            if px.shape[0] >= 2:
                prev = px[:-1, :]
                cur = px[1:, :]
                ok_p = np.isfinite(prev) & np.isfinite(cur) & (prev > 0.0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    rets[1:, :] = np.where(ok_p, (cur / np.maximum(prev, 1e-12)) - 1.0, np.nan)
            offset = px.shape[0] - steps
            for r in range(steps):
                p_u = offset + r
                if p_u < m_days:
                    up_ok[r, :] = False
                    dn_ok[r, :] = False
                else:
                    win_r = rets[p_u - m_days + 1 : p_u + 1, :]
                    up_ok[r, :] = np.all(np.isfinite(win_r) & (win_r > 0.0), axis=0)
                    dn_ok[r, :] = np.all(np.isfinite(win_r) & (win_r < 0.0), axis=0)

        trig_hi = hi_flag & up_ok
        trig_lo = lo_flag & dn_ok
        is_idx_arr = np.array([s.upper() in index_set for s in syms], dtype=bool)[None, :]
        raw_sig = np.where(
            is_idx_arr,
            np.where(trig_hi, 1.0, np.where(trig_lo, -1.0, 0.0)),
            np.where(trig_hi, -1.0, np.where(trig_lo, 1.0, 0.0)),
        )
        pos_arr = _apply_hold_rule_batch(raw_sig, hold_mode)
        return {s: float(pos_arr[i]) for i, s in enumerate(syms)}

    def _eval_consist_group(
        self,
        *,
        syms: list[str],
        col_indices: list[int],
        sig_type: str,
        win: int,
        q_win: int,
        hold_mode: str,
        field_cache: dict[str, np.ndarray | None],
    ) -> dict[str, float]:
        if not syms:
            return {}
        state_lb = max(15, int(self.config.get("state_lookback", 60)))
        eval_steps = state_lb if hold_mode == "hold_until_reverse" else 1
        q_hi = float(self.config.get("q_high", 0.85))
        q_lo = float(self.config.get("q_low", 0.15))

        def _get_sub(fname: str) -> np.ndarray | None:
            m = field_cache.get(fname)
            if m is None:
                return None
            need = min(m.shape[0], q_win + eval_steps - 1)
            return m[-need:, col_indices]

        if sig_type == "power":
            sub = _get_sub(f"mr_c3_{win}")
            if sub is None:
                return {s: 0.0 for s in syms}
            steps = min(eval_steps, sub.shape[0])
            hi, lo = _vectorized_tail_quantile_flags(sub, q_win, q_hi, q_lo, steps)
            raw = np.where(hi, 1.0, np.where(lo, -1.0, 0.0))
        elif sig_type == "long_corr":
            sub = _get_sub(f"mr_c1_long_{win}")
            if sub is None:
                return {s: 0.0 for s in syms}
            steps = min(eval_steps, sub.shape[0])
            hi, lo = _vectorized_tail_quantile_flags(sub, q_win, q_hi, q_lo, steps)
            raw = np.where(hi, 1.0, np.where(lo, -1.0, 0.0))
        elif sig_type == "short_corr":
            sub = _get_sub(f"mr_c1_short_{win}")
            if sub is None:
                return {s: 0.0 for s in syms}
            steps = min(eval_steps, sub.shape[0])
            hi, lo = _vectorized_tail_quantile_flags(sub, q_win, q_hi, q_lo, steps)
            raw = np.where(hi, -1.0, np.where(lo, 1.0, 0.0))
        else:
            c1_l = _get_sub(f"mr_c1_long_{win}")
            c1_s = _get_sub(f"mr_c1_short_{win}")
            sl_l = _get_sub(f"mr_slope_long_{win}")
            sl_s = _get_sub(f"mr_slope_short_{win}")
            long_trig = np.zeros((eval_steps, len(syms)), dtype=bool)
            short_trig = np.zeros((eval_steps, len(syms)), dtype=bool)
            if c1_l is not None and sl_l is not None:
                n_l = min(c1_l.shape[0], sl_l.shape[0])
                st_l = min(eval_steps, n_l)
                hi_c, _ = _vectorized_tail_quantile_flags(c1_l[-n_l:], q_win, q_hi, q_lo, st_l)
                hi_s, _ = _vectorized_tail_quantile_flags(sl_l[-n_l:], q_win, q_hi, q_lo, st_l)
                long_trig = hi_c & hi_s
            if c1_s is not None and sl_s is not None:
                n_s = min(c1_s.shape[0], sl_s.shape[0])
                st_s = min(eval_steps, n_s)
                hi_cs, _ = _vectorized_tail_quantile_flags(c1_s[-n_s:], q_win, q_hi, q_lo, st_s)
                _, lo_ss = _vectorized_tail_quantile_flags(sl_s[-n_s:], q_win, q_hi, q_lo, st_s)
                short_trig = hi_cs & lo_ss

            if sig_type == "long_res":
                raw = np.where(long_trig, 1.0, 0.0)
            elif sig_type == "short_res":
                raw = np.where(short_trig, -1.0, 0.0)
            else:
                n_d = min(long_trig.shape[0], short_trig.shape[0])
                raw = np.where(long_trig[-n_d:], 1.0, 0.0) + np.where(short_trig[-n_d:], -1.0, 0.0)

        pos_arr = _apply_hold_rule_batch(raw, hold_mode)
        return {s: float(pos_arr[i]) for i, s in enumerate(syms)}

    def generate_positions(self, signals: Any, last_hold: Any) -> dict[Any, float]:  # noqa: ARG002
        if hasattr(signals, "items"):
            keys = list(signals.keys())
        else:
            keys = list(range(len(signals)))

        out = {k: 0.0 for k in keys}
        if not keys or self.dataloader is None:
            return out

        dl_syms = list(getattr(self.dataloader, "symbols", ()) or ())
        sym_to_col = {str(s): idx for idx, s in enumerate(dl_syms)}
        active_str = [str(k) for k in keys if str(k) in sym_to_col]
        if not active_str:
            return out

        mode = str(self.config.get("mode", "uniform")).strip().lower()
        sub_strategy = str(self.config.get("sub_strategy", "composite")).strip().lower()
        gross_lev = max(0.0, float(self.config.get("gross_leverage", 1.0)))
        index_set = {str(s).upper() for s in (self.config.get("index_symbols") or INDEX_SYMBOLS)}

        target_syms = self._target_symbol_set(active_str, mode)
        if not target_syms:
            return out

        state_lb = max(15, int(self.config.get("state_lookback", 60)))
        m_days = max(0, int(self.config.get("price_confirm_days", 2)))
        base_q = max(20, int(self.config.get("quantile_window", 120)))

        # 精确确定所需字段集合与回看行数，避免无谓拷贝全量特征
        needed_fields: set[str] = set()
        max_q_needed = base_q
        if mode == "report_composite":
            for sym in target_syms:
                if sub_strategy in ("composite", "crowd") and sym in REPORT_CROWD_MAP:
                    c_field, _, q_w = REPORT_CROWD_MAP[sym]
                    needed_fields.add(c_field)
                    if m_days > 0:
                        needed_fields.add("close")
                    max_q_needed = max(max_q_needed, q_w)
                if sub_strategy in ("composite", "consist") and sym in REPORT_CONSIST_MAP:
                    sig_t, c_win, _, q_w = REPORT_CONSIST_MAP[sym]
                    max_q_needed = max(max_q_needed, q_w)
                    if sig_t == "power":
                        needed_fields.add(f"mr_c3_{c_win}")
                    elif sig_t == "long_corr":
                        needed_fields.add(f"mr_c1_long_{c_win}")
                    elif sig_t == "short_corr":
                        needed_fields.add(f"mr_c1_short_{c_win}")
                    else:
                        needed_fields.update(
                            [
                                f"mr_c1_long_{c_win}",
                                f"mr_c1_short_{c_win}",
                                f"mr_slope_long_{c_win}",
                                f"mr_slope_short_{c_win}",
                            ]
                        )
        else:
            c_field = str(self.config.get("crowd_field", "mr_crowd1"))
            c_win = int(self.config.get("consist_window", 20))
            if c_win not in (20, 60, 120):
                c_win = 20
            sig_t = str(self.config.get("consist_signal", "power"))
            if sub_strategy in ("composite", "crowd"):
                needed_fields.add(c_field)
                if m_days > 0:
                    needed_fields.add("close")
            if sub_strategy in ("composite", "consist"):
                if sig_t == "power":
                    needed_fields.add(f"mr_c3_{c_win}")
                elif sig_t == "long_corr":
                    needed_fields.add(f"mr_c1_long_{c_win}")
                elif sig_t == "short_corr":
                    needed_fields.add(f"mr_c1_short_{c_win}")
                else:
                    needed_fields.update(
                        [
                            f"mr_c1_long_{c_win}",
                            f"mr_c1_short_{c_win}",
                            f"mr_slope_long_{c_win}",
                            f"mr_slope_short_{c_win}",
                        ]
                    )

        fetch_win = max_q_needed + state_lb + m_days + 2
        field_cache = {fname: self._safe_get_field(fname, fetch_win) for fname in needed_fields}

        crowd_pool: list[str] = []
        consist_pool: list[str] = []
        crowd_dirs: dict[str, float] = {}
        consist_dirs: dict[str, float] = {}

        if mode == "report_composite":
            for sym in sorted(target_syms):
                col_idx = sym_to_col[sym]
                if sub_strategy in ("composite", "crowd") and sym in REPORT_CROWD_MAP:
                    c_field, h_mode, q_w = REPORT_CROWD_MAP[sym]
                    crowd_pool.append(sym)
                    crowd_dirs.update(
                        self._eval_crowd_group(
                            syms=[sym],
                            col_indices=[col_idx],
                            crowd_field=c_field,
                            q_win=q_w,
                            hold_mode=h_mode,
                            index_set=index_set,
                            field_cache=field_cache,
                        )
                    )
                if sub_strategy in ("composite", "consist") and sym in REPORT_CONSIST_MAP:
                    sig_t, c_win, h_mode, q_w = REPORT_CONSIST_MAP[sym]
                    consist_pool.append(sym)
                    consist_dirs.update(
                        self._eval_consist_group(
                            syms=[sym],
                            col_indices=[col_idx],
                            sig_type=sig_t,
                            win=c_win,
                            q_win=q_w,
                            hold_mode=h_mode,
                            field_cache=field_cache,
                        )
                    )
        else:
            c_field = str(self.config.get("crowd_field", "mr_crowd1"))
            c_win = int(self.config.get("consist_window", 20))
            if c_win not in (20, 60, 120):
                c_win = 20
            sig_t = str(self.config.get("consist_signal", "power"))
            q_win = max(20, int(self.config.get("quantile_window", 120)))
            h_mode = str(self.config.get("hold_mode", "hold_until_reverse"))

            tgt_list = sorted(target_syms)
            tgt_cols = [sym_to_col[s] for s in tgt_list]
            if sub_strategy in ("composite", "crowd"):
                crowd_pool = tgt_list
                crowd_dirs = self._eval_crowd_group(
                    syms=tgt_list,
                    col_indices=tgt_cols,
                    crowd_field=c_field,
                    q_win=q_win,
                    hold_mode=h_mode,
                    index_set=index_set,
                    field_cache=field_cache,
                )
            if sub_strategy in ("composite", "consist"):
                consist_pool = tgt_list
                consist_dirs = self._eval_consist_group(
                    syms=tgt_list,
                    col_indices=tgt_cols,
                    sig_type=sig_t,
                    win=c_win,
                    q_win=q_win,
                    hold_mode=h_mode,
                    field_cache=field_cache,
                )

        # 按研报 §11 等权与复合规则合成（保留空仓日资金，仅做固定槽位等权缩放）
        weights: dict[str, float] = {sym: 0.0 for sym in target_syms}
        has_crowd = sub_strategy in ("composite", "crowd") and len(crowd_pool) > 0
        has_consist = sub_strategy in ("composite", "consist") and len(consist_pool) > 0
        if has_crowd and has_consist:
            for sym in crowd_pool:
                weights[sym] += 0.5 * crowd_dirs[sym] / float(len(crowd_pool))
            for sym in consist_pool:
                weights[sym] += 0.5 * consist_dirs[sym] / float(len(consist_pool))
        elif has_crowd:
            for sym in crowd_pool:
                weights[sym] = crowd_dirs[sym] / float(len(crowd_pool))
        elif has_consist:
            for sym in consist_pool:
                weights[sym] = consist_dirs[sym] / float(len(consist_pool))

        for k in keys:
            s_k = str(k)
            if s_k in weights:
                out[k] = float(weights[s_k] * gross_lev)
        return out
