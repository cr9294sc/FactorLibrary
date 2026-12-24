"""双市场统一 `1d` 时序 Dataset 构建器与 Fold 内防泄漏预处理器 (dl/dataset.py)。

严格遵循架构设计 §5.1、§5.3 与 M8.2 规范：
1. **特征物理隔离与按需扩展消费**：仅从 `FeatureSet` 白名单及 `panel.fields`（含按需挂载的
   `1m` 日频扩展包特征）抽取特征，严禁读取 `aux_fields` 与 `labels`；对底座只读数组强制拷贝，
   确保绝不原地修改共享面板，也不触发 PyTorch 只读警告；
2. **因果截面标准化 + Fold 内部缩放器**：
   - 每日截面独立执行 MAD 去极值 (`5 * 1.4826 * MAD`) 与 Rank-Gauss / CS Z-Score；
   - 任何涉及训练期分布参数估计的截断边界与标准化统计量（`FoldScaler`）仅在每个 Fold 的
     `train_indices` 内部 `fit`，再静态变换 `valid` 与 `test`，彻底切断跨界数据泄漏；
3. **标签去 Beta**：支持逐日截面 `demean`（去均值）与 `sector`（去行业/板块均值）中性化；
4. **Purged & Embargoed 切分与嵌套 Lockbox**：复用 `ml/splits.PurgedWalkForwardSplitter`，
   并在短样本/显式折数模式下核对标签成熟日早于下一阶段首日；
5. **高内存效率滑窗采样**：仅缓存跨折共享的 `(T, N, C)` float32 立方体，按日批（Day Batch）或
   池化（Pooled）动态切片 `[t - L + 1 .. t]` 滑窗，支持大截面 A 股训练而不爆显存。
"""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from factorlib.core.labels import (
    assert_label_maturity,
    label_maturity_idx,
    require_label_horizon,
    validate_trading_dates,
)
from factorlib.core.panel import Panel
from factorlib.core.preprocess import (
    CausalRollingZScore,
    build_ex_ante_mask,
    causal_rolling_zscore,
    loss_mask,
    preprocess_feature_matrix,
    resolve_preprocessing_steps,
)
from factorlib.ml.dataset import check_chunk_days
from factorlib.ml.splits import PurgedWalkForwardSplitter, WalkForwardFold

logger = logging.getLogger(__name__)


def _to_iso_date_str(val: Any) -> str:
    if isinstance(val, (dt.date, dt.datetime)):
        return val.strftime("%Y-%m-%d")
    s = str(val).strip()
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    return s[:10]


def _extract_year(val: Any) -> int:
    s = _to_iso_date_str(val)
    if len(s) >= 4 and s[:4].isdigit():
        return int(s[:4])
    return 2024


def causal_rolling_ts_zscore(
    mat: np.ndarray,
    valid_mask: np.ndarray,
    window: int = 20,
    min_periods: int = 5,
    clip: float = 5.0,
) -> np.ndarray:
    """严格因果历史滚动时序 Z-Score：t 日仅依赖 `[max(0, t-W+1) .. t]` 历史观测。"""
    w = max(2, int(window))
    return causal_rolling_zscore(
        mat,
        np.asarray(valid_mask, dtype=bool),
        window=w,
        min_periods=max(2, min(w, int(min_periods))),
        clip=clip,
        dtype=np.float64,
    )


def _normalization_steps(method: str) -> tuple[str, ...]:
    mode = str(method).strip().lower()
    if mode == "none":
        return ()
    if mode not in ("rank_gauss", "cs_zscore"):
        raise ValueError(f"不支持的 DL 特征截面归一化模式: {method!r}")
    return ("mad_winsorize", mode)


def cross_sectional_normalize_feature(
    mat: np.ndarray,
    valid_mask: np.ndarray,
    *,
    method: str = "rank_gauss",
    n_mad: float = 5.0,
    clip: float = 4.0,
    min_names: int = 3,
    causal_ts_window: int | None = None,
) -> np.ndarray:
    """单特征严格逐日因果归一化（绝不读取未来交易日）。"""
    mask = np.asarray(valid_mask, dtype=bool)
    if causal_ts_window is not None and causal_ts_window > 1:
        mat = causal_rolling_ts_zscore(mat, mask, window=causal_ts_window)
    out, _ = preprocess_feature_matrix(
        mat,
        mask,
        steps=_normalization_steps(method),
        n_mad=n_mad,
        clip=clip,
        min_names=min_names,
        eps=1e-4,
        dtype=np.float64,
    )
    return np.asfortranarray(out)


def neutralize_label_cross_section(
    label_mat: np.ndarray,
    valid_mask: np.ndarray,
    *,
    method: str = "demean",
    sector_mat: np.ndarray | None = None,
    min_names: int = 3,
) -> np.ndarray:
    """对预测目标标签执行逐日截面去 Beta 中性化 (`none` | `demean` | `sector`)。"""
    lbl = np.array(label_mat, dtype=np.float64, copy=True)
    lbl[~np.isfinite(lbl)] = np.nan
    mask = np.asarray(valid_mask, dtype=bool)
    norm_method = str(method).strip().lower()

    if norm_method == "none":
        lbl[~mask] = np.nan
        return lbl
    if norm_method not in ("demean", "sector"):
        raise ValueError(f"不支持的标签中性化方式: {method!r}")

    t_len, n_cols = lbl.shape
    out = np.full((t_len, n_cols), np.nan, dtype=np.float64)

    for t in range(t_len):
        vm = mask[t, :] & np.isfinite(lbl[t, :])
        idx = np.where(vm)[0]
        if len(idx) < min_names:
            continue
        vals = lbl[t, idx]
        day_mean = float(np.mean(vals))

        if norm_method == "sector" and sector_mat is not None:
            sec_row = sector_mat[t, idx]
            valid_sec = np.isfinite(sec_row) & (sec_row >= 0)
            res = vals - day_mean
            if np.any(valid_sec):
                v_pos = np.where(valid_sec)[0]
                sec_codes = sec_row[v_pos].astype(np.int64)
                _, inv = np.unique(sec_codes, return_inverse=True)
                cnts = np.bincount(inv)
                sums = np.bincount(inv, weights=vals[v_pos])
                grp_means = np.where(cnts >= 2, sums / np.maximum(cnts, 1), day_mean)
                res[v_pos] = vals[v_pos] - grp_means[inv]
            out[t, idx] = res
        else:
            out[t, idx] = vals - day_mean

    return out


_EXACT_LIMIT = 2_000_000
_HIST_BINS = 4096


def _training_blocks(
    channel: np.ndarray,
    mask: np.ndarray,
    rows: np.ndarray,
    chunk_days: int,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    for start in range(0, rows.size, chunk_days):
        days = rows[start : start + chunk_days]
        block = channel[days]
        yield block, mask[days] & np.isfinite(block)


def _channel_bounds(
    channel: np.ndarray,
    mask: np.ndarray,
    rows: np.ndarray,
    chunk_days: int,
    percentiles: tuple[float, float],
) -> tuple[float, float] | None:
    """小样本保留单通道精确值，大样本用同一全局范围分桶。"""
    buffer = np.empty(min(rows.size * channel.shape[1], _EXACT_LIMIT), dtype=np.float64)
    count = 0
    minimum, maximum = np.inf, -np.inf
    for block, valid in _training_blocks(channel, mask, rows, chunk_days):
        values = block[valid]
        if not values.size:
            continue
        minimum = min(minimum, float(values.min()))
        maximum = max(maximum, float(values.max()))
        if count + values.size <= _EXACT_LIMIT:
            buffer[count : count + values.size] = values
        count += values.size
    if count < 4:
        return None
    if minimum == maximum:
        return minimum, maximum
    if count <= _EXACT_LIMIT:
        lo, hi = np.percentile(buffer[:count], percentiles, overwrite_input=True)
    else:
        del buffer
        edges = np.linspace(minimum, maximum, _HIST_BINS + 1)
        histogram = np.zeros(_HIST_BINS, dtype=np.int64)
        for block, valid in _training_blocks(channel, mask, rows, chunk_days):
            histogram += np.histogram(block[valid], bins=edges)[0]
        cumulative = histogram.cumsum()
        ranks = np.asarray(percentiles) * ((count - 1) / 100)
        bins = np.searchsorted(cumulative, ranks, side="right")
        fractions = 1 + (ranks - cumulative[bins]) / histogram[bins]
        lo, hi = edges[bins] + fractions * (edges[bins + 1] - edges[bins])
    return (float(lo), float(hi)) if hi > lo else (minimum, maximum)


def _clipped_moments(
    channel: np.ndarray,
    mask: np.ndarray,
    rows: np.ndarray,
    chunk_days: int,
    lo: float,
    hi: float,
) -> tuple[float, float]:
    # Chan 合并的统计单元固定为交易日，改变读取块大小不会改变浮点求和顺序。
    count = 0
    mean = m2 = 0.0
    for block, valid in _training_blocks(channel, mask, rows, chunk_days):
        for day, selected in zip(block, valid, strict=True):
            values = day[selected].astype(np.float64, copy=False)
            n = values.size
            if not n:
                continue
            np.clip(values, lo, hi, out=values)
            day_mean = float(values.mean())
            values -= day_mean
            delta = day_mean - mean
            total = count + n
            m2 += float(values @ values) + delta * delta * count * n / total
            mean += delta * n / total
            count = total
    return mean, float(np.sqrt(m2 / count))


@dataclass
class FoldScaler:
    """仅在本折训练日拟合，分位点和截断后统计量逐通道计算。"""

    q_low: np.ndarray | None = None
    q_high: np.ndarray | None = None
    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    low_pct: float = 0.5
    high_pct: float = 99.5
    clip_z: float = 6.0

    def fit(
        self,
        x_cube: np.ndarray,
        valid_mask: np.ndarray,
        train_indices: np.ndarray,
        *,
        chunk_days: int = 64,
    ) -> FoldScaler:
        check_chunk_days(chunk_days)
        rows = np.asarray(train_indices)
        if not rows.size:
            raise ValueError("FoldScaler.fit 收到空的 train_indices")
        if (
            rows.ndim != 1
            or rows.dtype.kind not in "iu"
            or np.any(rows < 0)
            or np.any(rows >= len(x_cube))
        ):
            raise ValueError("train_indices 必须是一维有效交易日索引")
        if x_cube.ndim != 3 or valid_mask.shape != x_cube.shape[:2] or valid_mask.dtype != np.bool_:
            raise ValueError("FoldScaler 需要 (T,N,C) 特征和 (T,N) 布尔掩码")
        if not 0 <= self.low_pct <= self.high_pct <= 100:
            raise ValueError("分位点必须满足 0 <= low_pct <= high_pct <= 100")

        n_ch = x_cube.shape[-1]
        q_lo = np.full(n_ch, -10.0)
        q_hi = np.full(n_ch, 10.0)
        means = np.zeros(n_ch)
        stds = np.ones(n_ch)
        for c in range(n_ch):
            channel = x_cube[..., c]
            bounds = _channel_bounds(
                channel, valid_mask, rows, chunk_days, (self.low_pct, self.high_pct)
            )
            if bounds is None:
                continue
            q_lo[c], q_hi[c] = bounds
            means[c], sd = _clipped_moments(channel, valid_mask, rows, chunk_days, *bounds)
            stds[c] = sd if sd > 1e-8 else 1.0
        self.q_low, self.q_high = q_lo, q_hi
        self.mean, self.std = means, stds
        return self

    def transform_slice(self, x_slice: np.ndarray) -> np.ndarray:
        if self.q_low is None or self.q_high is None or self.mean is None or self.std is None:
            raise RuntimeError("FoldScaler 尚未 fit，无法调用 transform")
        if not x_slice.ndim or x_slice.shape[-1] != len(self.mean):
            raise ValueError("特征通道数与 FoldScaler 不一致")
        out = np.array(x_slice, dtype=np.float32, copy=True)
        finite = np.isfinite(out)
        np.clip(out, self.q_low, self.q_high, out=out)
        np.subtract(out, self.mean, out=out)
        np.divide(out, self.std, out=out)
        np.clip(out, -self.clip_z, self.clip_z, out=out)
        out[~finite] = 0.0
        return out

    def transform(self, x_cube: np.ndarray, *, chunk_days: int = 64) -> np.ndarray:
        check_chunk_days(chunk_days)
        out = np.empty(x_cube.shape, dtype=np.float32)
        for start in range(0, len(x_cube), chunk_days):
            days = slice(start, start + chunk_days)
            out[days] = self.transform_slice(x_cube[days])
        return out


@dataclass(frozen=True)
class DLPreparedData:
    """双市场统一 DL `1d` 预处理结果面板容器（不含跨折状态，安全共享读视图）。"""

    market: str
    feature_names: list[str]
    target_label: str
    dates: np.ndarray
    symbols: list[str]
    x_raw_norm: np.ndarray  # (T, N, C) float32，每日因果截面归一化结果，待 FoldScaler 拟合
    raw_valid_mask: np.ndarray  # (T, N, C) bool
    y_mat: np.ndarray  # (T, N) float64
    signal_mask: np.ndarray  # (T, N) bool，特征覆盖与历史预热均达标
    loss_mask: np.ndarray  # (T, N) bool，折内成熟日校验后用于监督
    panel_mask: np.ndarray  # (T, N) bool，原始面板 valid_mask
    sector_mat: np.ndarray | None  # (T, N) float64
    n_sectors: int
    default_sector_ids: np.ndarray  # (N,) int64

    @property
    def valid_mask(self) -> np.ndarray:
        """兼容旧版监督样本掩码，缩放和推理使用 signal_mask。"""
        return self.loss_mask

    def fit_scaler(self, train_indices: np.ndarray, *, chunk_days: int = 64) -> FoldScaler:
        return FoldScaler().fit(
            self.x_raw_norm, self.signal_mask, train_indices, chunk_days=chunk_days
        )

    @property
    def shape(self) -> tuple[int, int, int]:
        return (
            int(self.x_raw_norm.shape[0]),
            int(self.x_raw_norm.shape[1]),
            int(self.x_raw_norm.shape[2]),
        )


def resolve_sector_ids_causal(
    panel: Panel,
    *,
    train_end_row: int | None = None,
) -> tuple[np.ndarray, int]:
    """仅利用截至 `train_end_row` 的已知分类信息提取标的一级板块/行业整数编码 `(N,)`。"""
    n_cols = panel.N
    sec_field = (
        "sector"
        if "sector" in panel.fields
        else ("industry_code" if "industry_code" in panel.fields else None)
    )
    if sec_field is None:
        return np.zeros(n_cols, dtype=np.int64), 1

    end_r = panel.T if train_end_row is None else max(1, min(panel.T, int(train_end_row) + 1))
    sub = panel.fields[sec_field][:end_r, :]

    codes: list[int] = []
    for j in range(n_cols):
        col = sub[:, j]
        fin = col[np.isfinite(col) & (col >= 0)]
        codes.append(round(float(fin[-1])) if len(fin) > 0 else 0)

    uniq = sorted(set(codes))
    mapping = {val: idx for idx, val in enumerate(uniq)}
    mapped = np.array([mapping[v] for v in codes], dtype=np.int64)
    return mapped, max(1, len(uniq))


def _apply_history_requirement(
    covered: np.ndarray, seq_len: int, min_hist_steps: int
) -> np.ndarray:
    if not 1 <= min_hist_steps <= seq_len:
        raise ValueError("min_hist_steps 必须在 [1, seq_len] 内")
    if min_hist_steps == 1:
        return covered
    counts = np.cumsum(covered, axis=0, dtype=np.int32)
    counts[seq_len:] -= counts[:-seq_len]
    return covered & (counts >= min_hist_steps)


def prepare_dl_panel_data(
    panel: Panel,
    *,
    feature_names: Sequence[str],
    target_label: str = "y_5",
    market: str = "futures",
    feature_norm: str = "rank_gauss",
    label_neutralize: str = "demean",
    causal_ts_window: int | None = None,
    min_names: int = 3,
    seq_len: int = 20,
    min_hist_steps: int = 1,
    min_feature_coverage: float = 0.5,
    chunk_days: int = 64,
    pre_standardized: bool = False,
    feature_sources: Mapping[str, str] | None = None,
    memory_budget_bytes: int | None = None,
) -> DLPreparedData:
    """从 `Panel` 严格无前视地构造 1d DL 特征立方体与中性化标签。"""
    require_label_horizon(panel.labels, target_label)

    # 严格屏蔽 aux_fields 与 labels，确保特征仅来自合法观测字段（含已挂载 1m 扩展特征）
    blocked = set(panel.aux_fields.keys()) | set(panel.labels.keys())
    selected: list[str] = []
    for name in feature_names:
        if name in blocked and name not in panel.fields:
            raise ValueError(f"特征 {name!r} 属于未来/回测隔离字段，禁止进入 DL 输入特征集")
        if name in panel.fields and name not in selected:
            selected.append(name)

    if not selected:
        fallback_order = (
            "close",
            "close_hfq",
            "close_adj",
            "vwap_open_30m_adj",
            "volume",
            "log_amount",
            "log_mkt_cap",
            "c2c_ret",
            "vwap30_ret",
            "spec_ret_vwap30",
            "spec_vol_ewma",
            "ry_ann",
            "wh_z60",
            "mr_net_ratio",
            "turnover_rate",
        )
        selected = [f for f in fallback_order if f in panel.fields]
    if not selected:
        selected = [k for k in panel.fields if k not in ("sector", "industry_code")][:6]
    if not selected:
        raise ValueError("Panel 中未找到任何可用输入特征")

    check_chunk_days(chunk_days)
    steps = _normalization_steps(feature_norm)
    t_len, n_cols = panel.shape
    cube_bytes = t_len * n_cols * len(selected) * np.dtype(np.float32).itemsize
    if memory_budget_bytes is not None and cube_bytes > memory_budget_bytes:
        raise MemoryError(
            f"DL 特征立方体需要 {cube_bytes} 字节，超过内存预算 {memory_budget_bytes} 字节，"
            "请减少特征或按云端规则执行"
        )
    panel_mask = np.array(panel.valid_mask, dtype=bool, copy=True)
    x_cube = np.empty((t_len, n_cols, len(selected)), dtype=np.float32)
    raw_valid = np.empty(x_cube.shape, dtype=bool)
    window = causal_ts_window or 0
    starts = range(0, t_len, chunk_days)
    for c, name in enumerate(selected):
        raw = panel.fields[name]
        np.isfinite(raw, out=raw_valid[..., c])
        raw_valid[..., c] &= panel_mask
        if window > 1:
            rolling = CausalRollingZScore(window, min_periods=min(5, window))
            for start in starts:
                days = slice(start, start + chunk_days)
                x_cube[days, :, c] = rolling.update(raw[days], panel_mask[days])

    def coverage(mask: np.ndarray, *, use_cube: bool) -> np.ndarray:
        result = np.empty_like(mask)
        for start in starts:
            days = slice(start, start + chunk_days)
            features = x_cube[days] if use_cube else tuple(panel.fields[f][days] for f in selected)
            result[days] = build_ex_ante_mask(
                mask[days], features, min_feature_coverage=min_feature_coverage
            )
        return result

    covered = coverage(panel_mask, use_cube=window > 1)
    signal = _apply_history_requirement(covered, seq_len, min_hist_steps)
    for c, name in enumerate(selected):
        # 按原始来源核验一次，避免滚动标准化掩盖错误的来源声明。
        raw = panel.fields[name]
        applied = resolve_preprocessing_steps(
            raw,
            signal,
            requested_steps=steps,
            pre_standardized=pre_standardized,
            feature_source=(feature_sources or {}).get(name, "panel_field"),
        )
        source = x_cube[..., c] if window > 1 else raw
        for start in starts:
            days = slice(start, start + chunk_days)
            x_cube[days, :, c] = preprocess_feature_matrix(
                source[days],
                signal[days],
                steps=applied,
                min_names=min_names,
                clip=4.0,
                eps=1e-4,
                chunk_days=chunk_days,
                dtype=np.float32,
            )[0]
    # 过小截面可能使某一通道无法归一化，补零前再次核对可用覆盖率。
    signal = coverage(signal, use_cube=True)

    sec_mat: np.ndarray | None = None
    if "sector" in panel.fields:
        sec_mat = np.array(panel.fields["sector"], dtype=np.float64, copy=True)
    elif "industry_code" in panel.fields:
        sec_mat = np.array(panel.fields["industry_code"], dtype=np.float64, copy=True)

    y_neut = neutralize_label_cross_section(
        panel.labels[target_label],
        signal,
        method=label_neutralize,
        sector_mat=sec_mat,
        min_names=min_names,
    )
    default_sec, n_sec = resolve_sector_ids_causal(panel, train_end_row=None)

    return DLPreparedData(
        market=str(market).strip().lower(),
        feature_names=selected,
        target_label=target_label,
        dates=np.array([_to_iso_date_str(d) for d in panel.dates]),
        symbols=list(panel.symbols),
        x_raw_norm=x_cube,
        raw_valid_mask=raw_valid,
        y_mat=y_neut,
        signal_mask=signal,
        loss_mask=loss_mask(signal, y_neut),
        panel_mask=panel_mask,
        sector_mat=sec_mat,
        n_sectors=n_sec,
        default_sector_ids=default_sec,
    )


def assert_folds_no_leakage(
    folds: Sequence[WalkForwardFold],
    *,
    purge_window: int,
    horizon: int,
) -> None:
    """核对配置、实际标签成熟日与测试日不重叠。"""
    if purge_window < label_maturity_idx(0, horizon):
        raise ValueError(
            f"防泄漏校验失败：purge_window ({purge_window}) 必须 >= horizon + 1 ({horizon + 1})"
        )
    seen_test: set[int] = set()
    for f in folds:
        if len(f.train_indices) == 0 or len(f.val_indices) == 0 or len(f.test_indices) == 0:
            raise ValueError(f"第 {f.fold_idx} 折存在空切分区间")
        f.assert_maturity(horizon)
        for ti in f.test_indices.tolist():
            if ti in seen_test:
                raise ValueError(f"第 {f.fold_idx} 折存在重复 OOS test 索引: {ti}")
            seen_test.add(ti)


def build_dl_folds(
    dates: Sequence[Any] | np.ndarray,
    *,
    horizon: int = 5,
    purge_window: int = 5,
    n_folds: int = 4,
    train_window: str = "expanding",
    embargo_window: int = 0,
    lockbox_start_date: str | None = None,
    lockbox_ratio: float = 0.0,
    prefer_yearly: bool = True,
) -> tuple[list[WalkForwardFold], WalkForwardFold | None]:
    """构建 Selection 期 `WalkForwardFold` 列表与可选的嵌套 Lockbox 盲测折。

    - 在多年期面板上优先调用 `PurgedWalkForwardSplitter`；
    - 当日历年数不足（如合成演示面板或高密滚动小面板）时，自动退化为均匀等步长
      Purged 时序切分，并始终强制执行 `assert_folds_no_leakage`。
    """
    if embargo_window < 0 or purge_window < 0:
        raise ValueError("embargo_window 与 purge_window 必须非负")
    eff_purge = max(label_maturity_idx(0, horizon), int(purge_window))
    iso_dates = np.array([_to_iso_date_str(d) for d in dates])
    validate_trading_dates(iso_dates)
    total_t = len(iso_dates)
    gap = eff_purge + embargo_window
    min_days = 15 + 8 + 3 + 2 * gap
    if total_t < min_days:
        raise ValueError(
            f"面板交易日数 T={total_t} 过短，无法完成至少 1 折 Purged Walk-Forward 切分"
        )

    # 切分外层盲测 Lockbox 边界
    lock_start_row: int | None = None
    if lockbox_start_date:
        cutoff = _to_iso_date_str(lockbox_start_date)
        pos = np.where(iso_dates >= cutoff)[0]
        if len(pos) == 0:
            raise ValueError("Lockbox 起点超出交易日历")
        lock_start_row = int(pos[0])
    elif lockbox_ratio > 0.0:
        cand_lock = int(total_t * (1.0 - min(0.4, max(0.05, float(lockbox_ratio)))))
        lock_start_row = cand_lock

    # 选型所用的 OOS 收益也必须在进入盲测前成熟。
    if lock_start_row is not None and lock_start_row - eff_purge < min_days:
        raise ValueError("Lockbox 前历史不足以完成选型折隔离")
    sel_dates = iso_dates[: lock_start_row - eff_purge] if lock_start_row is not None else iso_dates
    sel_t = len(sel_dates)

    folds: list[WalkForwardFold] = []
    years = sorted({_extract_year(d) for d in sel_dates})
    if prefer_yearly and len(years) >= max(4, n_folds):
        splitter = PurgedWalkForwardSplitter(
            start_predict_year=years[2],
            end_predict_year=years[-1],
            train_window=train_window,
            min_train_years=1,
            purge_window=eff_purge,
            horizon=horizon,
            validation_size_days=min(126, max(15, sel_t // 8)),
            embargo_window=embargo_window,
            strict_min_years=False,
        )
        raw_folds = splitter.split(sel_dates)
        for f in raw_folds:
            if f.n_train < 30 or f.n_val < 8 or f.n_test < 5:
                logger.warning("跳过 %d 年 DL 折，净化后训练、验证或测试期过短", f.predict_year)
                continue
            folds.append(f)
        folds = [replace(f, fold_idx=i) for i, f in enumerate(folds[-n_folds:])]

    else:
        # 通用等步长 Chronological Purged Folds（保证任意足够长面板上都严格成立）
        n_f = max(2, int(n_folds))
        val_len = max(8, min(60, (sel_t - 2 * gap) // 6))
        first_test = max(sel_t // 3, 15 + val_len + 2 * gap)
        remain = sel_t - first_test
        if remain < n_f * 3:
            logger.warning("DL 测试期仅余 %d 日，不足以切分 %d 折，已减少折数", remain, n_f)
            n_f = remain // 3
        step = remain // n_f

        for k in range(n_f):
            test_start = first_test + k * step
            test_end = sel_t if k == n_f - 1 else min(sel_t, test_start + step)
            val_end = test_start - gap
            val_start = val_end - val_len
            train_end = val_start - gap
            train_start = (
                0 if train_window == "expanding" else max(0, train_end - max(first_test, step * 2))
            )

            tr_idx = np.arange(train_start, train_end, dtype=np.int64)
            pt_idx = np.arange(train_end, train_end + eff_purge, dtype=np.int64)
            emb_val = np.arange(train_end + eff_purge, val_start, dtype=np.int64)
            val_idx = np.arange(val_start, val_end, dtype=np.int64)
            pv_idx = np.arange(val_end, val_end + eff_purge, dtype=np.int64)
            emb_te = np.arange(val_end + eff_purge, test_start, dtype=np.int64)
            te_idx = np.arange(test_start, test_end, dtype=np.int64)
            folds.append(
                WalkForwardFold(
                    fold_idx=len(folds),
                    predict_year=_extract_year(iso_dates[test_start]),
                    train_indices=tr_idx,
                    val_indices=val_idx,
                    test_indices=te_idx,
                    train_dates=iso_dates[tr_idx],
                    val_dates=iso_dates[val_idx],
                    test_dates=iso_dates[te_idx],
                    purge_train_indices=pt_idx,
                    purge_val_indices=pv_idx,
                    embargo_val_indices=emb_val,
                    embargo_test_indices=emb_te,
                )
            )

    lockbox_fold: WalkForwardFold | None = None
    if lock_start_row is not None:
        val_len = max(10, min(80, (lock_start_row - 2 * gap) // 5))
        val_end = lock_start_row - gap
        val_start = max(0, val_end - val_len)
        train_end = val_start - gap
        if train_end >= 20 and val_end - val_start >= 6 and total_t - lock_start_row >= 5:
            tr_idx = np.arange(0, train_end, dtype=np.int64)
            val_idx = np.arange(val_start, val_end, dtype=np.int64)
            te_idx = np.arange(lock_start_row, total_t, dtype=np.int64)
            lockbox_fold = WalkForwardFold(
                fold_idx=len(folds),
                predict_year=_extract_year(iso_dates[lock_start_row]),
                train_indices=tr_idx,
                val_indices=val_idx,
                test_indices=te_idx,
                train_dates=iso_dates[tr_idx],
                val_dates=iso_dates[val_idx],
                test_dates=iso_dates[te_idx],
                purge_train_indices=np.arange(train_end, train_end + eff_purge, dtype=np.int64),
                purge_val_indices=np.arange(val_end, val_end + eff_purge, dtype=np.int64),
                embargo_val_indices=np.arange(train_end + eff_purge, val_start, dtype=np.int64),
                embargo_test_indices=np.arange(val_end + eff_purge, lock_start_row, dtype=np.int64),
            )
        else:
            logger.warning("跳过 Lockbox 折，净化后训练、验证或测试期过短")

    if not folds:
        raise ValueError("当前数据长度不足以切分出有效的 Walk-Forward Fold")
    if lock_start_row is not None:
        assert_label_maturity(int(folds[-1].test_indices[-1]), lock_start_row, horizon)

    all_to_check = [*folds, lockbox_fold] if lockbox_fold is not None else folds
    assert_folds_no_leakage(all_to_check, purge_window=eff_purge, horizon=horizon)
    return folds, lockbox_fold


def gather_feature_windows(
    x_cube: np.ndarray,
    day_indices: np.ndarray,
    seq_len: int,
    *,
    scaler: FoldScaler | None = None,
) -> np.ndarray:
    """只缩放真实历史，序列左侧补零不参与变换。"""
    _, n_cols, n_ch = x_cube.shape
    length = max(1, int(seq_len))
    x_win = np.zeros((len(day_indices), n_cols, length, n_ch), dtype=np.float32)
    for bi, day in enumerate(day_indices):
        stop = int(day) + 1
        if not 1 <= stop <= len(x_cube):
            raise ValueError("day_indices 超出面板交易日范围")
        history = x_cube[max(0, stop - length) : stop]
        if scaler is not None:
            history = scaler.transform_slice(history)
        x_win[bi, :, -len(history) :] = history.transpose(1, 0, 2)
    return x_win


def gather_day_windows(
    x_scaled: np.ndarray,
    y_mat: np.ndarray,
    valid_mask: np.ndarray,
    day_indices: np.ndarray,
    seq_len: int,
    *,
    raw_valid_mask: np.ndarray | None = None,
    min_hist_steps: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """兼容旧版监督批次接口。推理只使用 gather_feature_windows。"""
    windows = gather_feature_windows(x_scaled, day_indices, seq_len)
    selected = valid_mask[day_indices].copy()
    if raw_valid_mask is not None:
        covered = raw_valid_mask.mean(axis=-1) >= 0.5
        selected &= _apply_history_requirement(covered, seq_len, min_hist_steps)[day_indices]
    targets = y_mat[day_indices]
    supervised = loss_mask(selected, targets)
    return windows, np.where(supervised, targets, 0.0).astype(np.float32), supervised
