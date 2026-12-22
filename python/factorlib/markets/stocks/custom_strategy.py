"""A 股自定义 `StrategyBase` 策略加载与严格因果执行桥 (markets/stocks/custom_strategy.py)。

支持在 Stage 4 工作台直接上传、粘贴或加载本地 `strategy.py`（如 `LowVolIndustryNeutralStrategy` /
`PatientRebalancer`），在无 `external_sim` 与无 `pandas` 依赖的 Python 3.12 环境中提供严格因果的
`StrategyBase`、`DataLoader` 及 `pandas.Series/DataFrame/Index` 兼容垫片（绝不暴露 `> t` 的未来截面数据），
并逐日调用 `generate_positions(signals, last_hold)` 生成目标持仓权重矩阵。
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import os
import sys
import types
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from factorlib.core.panel import Panel
from factorlib.markets.stocks.risk_store_adapter import BARRA_STYLE_FACTORS
from factorlib.markets.stocks.backtest import _resolve_exec_and_close_prices
from factorlib.markets.stocks.optimizer import PositionDriftTracker, _average_rank_1d

try:
    import pandas as _real_pd  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - 精简环境中按需启用纯 NumPy pandas 垫片
    _real_pd = None


# ==============================================================================
# 轻量纯 NumPy pandas 兼容垫片（仅在环境未安装 pandas 时注入）
# ==============================================================================


class _CompatIndex:
    def __init__(self, data: Sequence[Any] | np.ndarray, name: str | None = None) -> None:
        if isinstance(data, _CompatIndex):
            self._vals = list(data._vals)
        elif isinstance(data, np.ndarray):
            self._vals = data.tolist()
        else:
            self._vals = list(data)
        self.name = name
        self._pos = {v: i for i, v in enumerate(self._vals)}

    def __len__(self) -> int:
        return len(self._vals)

    def __iter__(self):
        return iter(self._vals)

    def __getitem__(self, item: Any) -> Any:
        if isinstance(item, slice):
            return _CompatIndex(self._vals[item], name=self.name)
        if isinstance(item, (list, np.ndarray)):
            arr = np.asarray(item)
            if arr.dtype == bool:
                return _CompatIndex([self._vals[i] for i in np.flatnonzero(arr)], name=self.name)
            return _CompatIndex([self._vals[int(i)] for i in arr], name=self.name)
        if isinstance(item, (bool, np.bool_)):
            return self._vals[int(item)]
        return self._vals[item]

    @property
    def is_unique(self) -> bool:
        return len(self._vals) == len(set(self._vals))

    def duplicated(self, keep: str = "first") -> np.ndarray:
        seen = set()
        res = []
        for v in self._vals:
            if v in seen:
                res.append(True)
            else:
                seen.add(v)
                res.append(False)
        return np.array(res, dtype=bool)

    def drop_duplicates(self, keep: str = "first") -> _CompatIndex:
        seen = set()
        out = []
        for v in self._vals:
            if v not in seen:
                seen.add(v)
                out.append(v)
        return _CompatIndex(out, name=self.name)

    def isin(self, other: Any) -> np.ndarray:
        other_set = set(other)
        return np.array([v in other_set for v in self._vals], dtype=bool)

    def to_list(self) -> list[Any]:
        return list(self._vals)

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, _CompatIndex):
            return self._vals == other._vals
        return False


class _CompatGroupBy:
    def __init__(self, series: _CompatSeries, keys: np.ndarray) -> None:
        self._series = series
        self._keys = np.asarray(keys)

    def transform(self, func: str = "mean") -> _CompatSeries:
        vals = self._series._data.copy()
        out = np.full_like(vals, np.nan, dtype=np.float64)
        for k in np.unique(self._keys):
            mask = self._keys == k
            sub = vals[mask]
            fin = sub[np.isfinite(sub)]
            if fin.size == 0:
                continue
            if func == "mean":
                out[mask] = float(np.mean(fin))
            elif func == "sum":
                out[mask] = float(np.sum(fin))
            elif func == "std":
                out[mask] = float(np.std(fin, ddof=1)) if fin.size > 1 else 0.0
            else:
                out[mask] = float(np.mean(fin))
        return _CompatSeries(out, index=self._series.index)


class _CompatSeries:
    def __init__(
        self,
        data: Any,
        index: Sequence[Any] | _CompatIndex | None = None,
        dtype: Any = None,
    ) -> None:
        if isinstance(data, _CompatSeries):
            arr = data._data.copy()
            idx = data.index if index is None else _CompatIndex(index)
        elif isinstance(data, Mapping):
            keys = list(data.keys()) if index is None else list(index)
            idx = _CompatIndex(keys)
            arr = np.array([data.get(k, np.nan) for k in keys], dtype=np.float64)
        elif np.isscalar(data):
            idx = _CompatIndex(index if index is not None else [])
            arr = np.full(len(idx), float(data), dtype=np.float64)
        else:
            arr = np.asarray(data, dtype=np.float64 if dtype is None else dtype).ravel().copy()
            idx = _CompatIndex(index) if index is not None else _CompatIndex(list(range(arr.size)))
        self._data = arr
        self._index = idx

    @property
    def index(self) -> _CompatIndex:
        return self._index

    @index.setter
    def index(self, val: Sequence[Any] | _CompatIndex) -> None:
        self._index = val if isinstance(val, _CompatIndex) else _CompatIndex(val)

    def __len__(self) -> int:
        return int(self._data.size)

    def __array__(self, dtype: Any = None) -> np.ndarray:
        return np.asarray(self._data, dtype=dtype) if dtype is not None else self._data

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        if method != "__call__":
            return NotImplemented
        raw_inputs = [x._data if isinstance(x, _CompatSeries) else x for x in inputs]
        res = getattr(ufunc, method)(*raw_inputs, **kwargs)
        if isinstance(res, np.ndarray) and res.ndim == 1 and res.size == self._data.size:
            return _CompatSeries(res, index=self._index, dtype=res.dtype)
        return res

    @property
    def values(self) -> np.ndarray:
        return self._data

    def to_numpy(self) -> np.ndarray:
        return self._data.copy()

    def copy(self) -> _CompatSeries:
        return _CompatSeries(self._data.copy(), index=self.index)

    def astype(self, dtype: Any) -> _CompatSeries:
        return _CompatSeries(self._data.astype(dtype), index=self.index)

    def items(self):
        return zip(self.index._vals, self._data.tolist(), strict=False)

    def count(self) -> int:
        return int(np.count_nonzero(np.isfinite(self._data)))

    def sum(self) -> float:
        return float(np.nansum(self._data))

    def mean(self) -> float:
        fin = self._data[np.isfinite(self._data)]
        return float(np.mean(fin)) if fin.size else float("nan")

    def notna(self) -> _CompatSeries:
        return _CompatSeries(np.isfinite(self._data).astype(bool), index=self.index, dtype=bool)

    def isna(self) -> _CompatSeries:
        return _CompatSeries((~np.isfinite(self._data)).astype(bool), index=self.index, dtype=bool)

    def any(self) -> bool:
        return bool(np.any(self._data))

    def replace(self, to_replace: Any, value: Any) -> _CompatSeries:
        arr = self._data.copy()
        targets = to_replace if isinstance(to_replace, (list, tuple, set)) else [to_replace]
        rep = np.nan if value is None else float(value)
        for t in targets:
            if t == np.inf:
                arr[np.isposinf(arr)] = rep
            elif t == -np.inf:
                arr[np.isneginf(arr)] = rep
            elif isinstance(t, float) and np.isnan(t):
                arr[np.isnan(arr)] = rep
            else:
                arr[arr == t] = rep
        return _CompatSeries(arr, index=self.index)

    def fillna(self, value: Any) -> _CompatSeries:
        arr = self._data.copy()
        bad = ~np.isfinite(arr)
        if isinstance(value, _CompatSeries):
            aligned = value.reindex(self.index)
            arr[bad] = aligned._data[bad]
        else:
            arr[bad] = float(value)
        return _CompatSeries(arr, index=self.index)

    def reindex(self, new_index: Sequence[Any] | _CompatIndex) -> _CompatSeries:
        idx = new_index if isinstance(new_index, _CompatIndex) else _CompatIndex(new_index)
        pos_map = self.index._pos
        out = np.full(len(idx), np.nan, dtype=np.float64)
        for i, key in enumerate(idx._vals):
            j = pos_map.get(key)
            if j is not None:
                out[i] = self._data[j]
        return _CompatSeries(out, index=idx)

    def rank(self, pct: bool = False, ascending: bool = True) -> _CompatSeries:
        arr = self._data
        out = np.full_like(arr, np.nan, dtype=np.float64)
        valid = np.isfinite(arr)
        cnt = int(np.count_nonzero(valid))
        if cnt > 0:
            src = arr[valid] if ascending else -arr[valid]
            r = _average_rank_1d(src)
            out[valid] = (r / float(cnt)) if pct else r
        return _CompatSeries(out, index=self.index)

    def clip(self, lower: float | None = None, upper: float | None = None) -> _CompatSeries:
        arr = self._data.copy()
        valid = np.isfinite(arr)
        if lower is not None:
            arr[valid] = np.maximum(arr[valid], float(lower))
        if upper is not None:
            arr[valid] = np.minimum(arr[valid], float(upper))
        return _CompatSeries(arr, index=self.index)

    def abs(self) -> _CompatSeries:
        return _CompatSeries(np.abs(self._data), index=self.index)

    def std(self, ddof: int = 1) -> float:
        fin = self._data[np.isfinite(self._data)]
        return float(np.std(fin, ddof=ddof)) if fin.size > ddof else float("nan")

    def var(self, ddof: int = 1) -> float:
        fin = self._data[np.isfinite(self._data)]
        return float(np.var(fin, ddof=ddof)) if fin.size > ddof else float("nan")

    def median(self) -> float:
        fin = self._data[np.isfinite(self._data)]
        return float(np.median(fin)) if fin.size else float("nan")

    def min(self) -> float:
        fin = self._data[np.isfinite(self._data)]
        return float(np.min(fin)) if fin.size else float("nan")

    def max(self) -> float:
        fin = self._data[np.isfinite(self._data)]
        return float(np.max(fin)) if fin.size else float("nan")

    def quantile(self, q: float = 0.5) -> float:
        fin = self._data[np.isfinite(self._data)]
        return float(np.quantile(fin, float(q))) if fin.size else float("nan")

    def dropna(self) -> _CompatSeries:
        valid = np.isfinite(self._data)
        return _CompatSeries(self._data[valid], index=self.index[valid])

    def sort_values(self, ascending: bool = True, na_position: str = "last") -> _CompatSeries:
        arr = self._data
        valid = np.isfinite(arr)
        v_idx = np.flatnonzero(valid)
        n_idx = np.flatnonzero(~valid)
        v_vals = arr[v_idx]
        order = np.argsort(v_vals if ascending else -v_vals, kind="mergesort")
        ordered_valid = v_idx[order]
        perm = (
            np.concatenate([n_idx, ordered_valid])
            if na_position == "first"
            else np.concatenate([ordered_valid, n_idx])
        )
        return _CompatSeries(arr[perm], index=self.index[perm])

    def nlargest(self, n: int = 5) -> _CompatSeries:
        return self.dropna().sort_values(ascending=False).head(int(n))

    def nsmallest(self, n: int = 5) -> _CompatSeries:
        return self.dropna().sort_values(ascending=True).head(int(n))

    def head(self, n: int = 5) -> _CompatSeries:
        k = max(0, int(n))
        return _CompatSeries(self._data[:k].copy(), index=self.index[:k])

    def tail(self, n: int = 5) -> _CompatSeries:
        k = max(0, int(n))
        if k == 0:
            return _CompatSeries(np.empty(0, dtype=np.float64), index=_CompatIndex([]))
        return _CompatSeries(self._data[-k:].copy(), index=self.index[-k:])

    def shift(self, periods: int = 1, fill_value: float = np.nan) -> _CompatSeries:
        p = int(periods)
        out = np.full(self._data.size, float(fill_value), dtype=np.float64)
        if p == 0:
            out[:] = self._data
        elif p > 0 and p < self._data.size:
            out[p:] = self._data[:-p]
        elif p < 0 and (-p) < self._data.size:
            out[:p] = self._data[-p:]
        return _CompatSeries(out, index=self.index)

    def diff(self, periods: int = 1) -> _CompatSeries:
        return self - self.shift(periods=periods)

    def pct_change(self, periods: int = 1) -> _CompatSeries:
        prev = self.shift(periods=periods)._data
        with np.errstate(divide="ignore", invalid="ignore"):
            out = (self._data - prev) / prev
        return _CompatSeries(out, index=self.index)

    def rolling(self, window: int, min_periods: int | None = None) -> _CompatRolling:
        return _CompatRolling(self, int(window), min_periods=min_periods)

    def ffill(self) -> _CompatSeries:
        arr = self._data.copy()
        last = np.nan
        for i in range(arr.size):
            if np.isfinite(arr[i]):
                last = arr[i]
            elif np.isfinite(last):
                arr[i] = last
        return _CompatSeries(arr, index=self.index)

    def bfill(self) -> _CompatSeries:
        arr = self._data.copy()
        nxt = np.nan
        for i in range(arr.size - 1, -1, -1):
            if np.isfinite(arr[i]):
                nxt = arr[i]
            elif np.isfinite(nxt):
                arr[i] = nxt
        return _CompatSeries(arr, index=self.index)

    def where(self, cond: Any, other: Any = np.nan) -> _CompatSeries:
        c = np.asarray(cond._data if isinstance(cond, _CompatSeries) else cond, dtype=bool)
        if isinstance(other, _CompatSeries):
            rhs = other.reindex(self.index)._data
        elif np.isscalar(other):
            rhs = np.full(self._data.size, float(other), dtype=np.float64)
        else:
            rhs = np.asarray(other, dtype=np.float64)
        return _CompatSeries(np.where(c, self._data, rhs), index=self.index)

    def mask(self, cond: Any, other: Any = np.nan) -> _CompatSeries:
        c = np.asarray(cond._data if isinstance(cond, _CompatSeries) else cond, dtype=bool)
        return self.where(~c, other=other)

    def isin(self, values: Any) -> _CompatSeries:
        val_set = set(values)
        arr = np.array([v in val_set for v in self._data], dtype=bool)
        return _CompatSeries(arr, index=self.index, dtype=bool)

    def to_list(self) -> list[Any]:
        return self._data.tolist()

    def tolist(self) -> list[Any]:
        return self._data.tolist()

    def to_dict(self) -> dict[Any, Any]:
        return dict(zip(self.index._vals, self._data.tolist(), strict=False))

    def unique(self) -> np.ndarray:
        return np.unique(self._data)

    def nunique(self, dropna: bool = True) -> int:
        arr = self._data[np.isfinite(self._data)] if dropna else self._data
        return int(np.unique(arr).size)

    def groupby(self, by: Any) -> _CompatGroupBy:
        keys = by._data if isinstance(by, _CompatSeries) else np.asarray(by)
        return _CompatGroupBy(self, keys)

    def _bin_op(self, other: Any, op: Callable[[np.ndarray, Any], np.ndarray]) -> _CompatSeries:
        if isinstance(other, _CompatSeries):
            rhs = (
                other.reindex(self.index)._data
                if other.index._vals != self.index._vals
                else other._data
            )
            return _CompatSeries(op(self._data, rhs), index=self.index)
        return _CompatSeries(op(self._data, other), index=self.index)

    def __add__(self, other: Any) -> _CompatSeries:
        return self._bin_op(other, lambda a, b: a + b)

    def __radd__(self, other: Any) -> _CompatSeries:
        return self._bin_op(other, lambda a, b: b + a)

    def __sub__(self, other: Any) -> _CompatSeries:
        return self._bin_op(other, lambda a, b: a - b)

    def __rsub__(self, other: Any) -> _CompatSeries:
        return self._bin_op(other, lambda a, b: b - a)

    def __mul__(self, other: Any) -> _CompatSeries:
        return self._bin_op(other, lambda a, b: a * b)

    def __rmul__(self, other: Any) -> _CompatSeries:
        return self._bin_op(other, lambda a, b: b * a)

    def __truediv__(self, other: Any) -> _CompatSeries:
        return self._bin_op(other, lambda a, b: a / b)

    def __rtruediv__(self, other: Any) -> _CompatSeries:
        return self._bin_op(other, lambda a, b: b / a)

    def __pow__(self, other: Any) -> _CompatSeries:
        return self._bin_op(other, lambda a, b: a**b)

    def __neg__(self) -> _CompatSeries:
        return _CompatSeries(-self._data, index=self.index)

    def __abs__(self) -> _CompatSeries:
        return _CompatSeries(np.abs(self._data), index=self.index)

    def __gt__(self, other: Any) -> _CompatSeries:
        return self._bin_op(other, lambda a, b: a > b)

    def __ge__(self, other: Any) -> _CompatSeries:
        return self._bin_op(other, lambda a, b: a >= b)

    def __lt__(self, other: Any) -> _CompatSeries:
        return self._bin_op(other, lambda a, b: a < b)

    def __le__(self, other: Any) -> _CompatSeries:
        return self._bin_op(other, lambda a, b: a <= b)

    def __eq__(self, other: Any) -> _CompatSeries:  # type: ignore[override]
        return self._bin_op(other, lambda a, b: a == b)

    def __ne__(self, other: Any) -> _CompatSeries:  # type: ignore[override]
        return self._bin_op(other, lambda a, b: a != b)

    def __and__(self, other: Any) -> _CompatSeries:
        rhs = other._data if isinstance(other, _CompatSeries) else other
        return _CompatSeries(
            np.asarray(self._data, dtype=bool) & np.asarray(rhs, dtype=bool),
            index=self.index,
            dtype=bool,
        )

    def __or__(self, other: Any) -> _CompatSeries:
        rhs = other._data if isinstance(other, _CompatSeries) else other
        return _CompatSeries(
            np.asarray(self._data, dtype=bool) | np.asarray(rhs, dtype=bool),
            index=self.index,
            dtype=bool,
        )

    def __invert__(self) -> _CompatSeries:
        return _CompatSeries(~np.asarray(self._data, dtype=bool), index=self.index, dtype=bool)

    def __matmul__(self, other: Any) -> Any:
        return self._data @ other

    def __rmatmul__(self, other: Any) -> Any:
        return other @ self._data

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, _CompatSeries):
            mask = np.asarray(key._data, dtype=bool)
            return _CompatSeries(self._data[mask], index=self.index[mask])
        if isinstance(key, np.ndarray) and key.dtype == bool:
            return _CompatSeries(self._data[key], index=self.index[key])
        return self._data[key]

    def __setitem__(self, key: Any, value: Any) -> None:
        mask = np.asarray(key._data if isinstance(key, _CompatSeries) else key, dtype=bool)
        val = value._data if isinstance(value, _CompatSeries) else value
        self._data[mask] = val


class _CompatRolling:
    """基于纯 NumPy 的滚动窗口兼容层（支持 Series 与 DataFrame）。"""

    def __init__(
        self, obj: _CompatSeries | _CompatDataFrame, window: int, min_periods: int | None = None
    ) -> None:
        self._obj = obj
        self._window = max(1, int(window))
        self._min_periods = self._window if min_periods is None else max(1, int(min_periods))

    def _apply_1d(self, arr: np.ndarray, fn: Callable[[np.ndarray], float]) -> np.ndarray:
        n = arr.size
        out = np.full(n, np.nan, dtype=np.float64)
        for i in range(n):
            lo = max(0, i - self._window + 1)
            sub = arr[lo : i + 1]
            fin = sub[np.isfinite(sub)]
            if fin.size >= self._min_periods:
                out[i] = float(fn(fin))
        return out

    def _apply(self, fn: Callable[[np.ndarray], float]) -> Any:
        if isinstance(self._obj, _CompatSeries):
            return _CompatSeries(self._apply_1d(self._obj._data, fn), index=self._obj.index)
        mat = self._obj._data
        t, n = mat.shape
        out = np.full((t, n), np.nan, dtype=np.float64)
        for j in range(n):
            out[:, j] = self._apply_1d(mat[:, j], fn)
        return _CompatDataFrame(out, index=self._obj.index, columns=self._obj.columns)

    def mean(self) -> Any:
        return self._apply(lambda a: float(np.mean(a)))

    def sum(self) -> Any:
        return self._apply(lambda a: float(np.sum(a)))

    def std(self, ddof: int = 1) -> Any:
        def _std_fn(a: np.ndarray) -> float:
            return float(np.std(a, ddof=ddof)) if a.size > ddof else float("nan")

        return self._apply(_std_fn)

    def min(self) -> Any:
        return self._apply(lambda a: float(np.min(a)))

    def max(self) -> Any:
        return self._apply(lambda a: float(np.max(a)))

    def median(self) -> Any:
        return self._apply(lambda a: float(np.median(a)))

    def quantile(self, q: float = 0.5) -> Any:
        qf = float(q)
        return self._apply(lambda a: float(np.quantile(a, qf)))


class _CompatILoc:
    def __init__(self, df: _CompatDataFrame) -> None:
        self._df = df

    def __getitem__(self, item: Any) -> Any:
        if isinstance(item, int):
            return _CompatSeries(self._df._data[item, :], index=self._df.columns)
        if isinstance(item, slice):
            return _CompatDataFrame(
                self._df._data[item, :],
                index=self._df.index[item],
                columns=self._df.columns,
            )
        if isinstance(item, tuple) and len(item) == 2:
            r, c = item
            sub = self._df._data[r, c]
            if np.ndim(sub) == 0:
                return float(sub)
            if np.ndim(sub) == 1:
                idx = self._df.columns[c] if isinstance(r, int) else self._df.index[r]
                return _CompatSeries(sub, index=idx)
            r_idx = self._df.index[r] if isinstance(r, slice) else self._df.index
            c_idx = self._df.columns[c] if isinstance(c, slice) else self._df.columns
            return _CompatDataFrame(sub, index=r_idx, columns=c_idx)
        return self._df._data[item]


class _CompatDataFrame:
    def __init__(
        self,
        data: Any,
        index: Sequence[Any] | _CompatIndex | None = None,
        columns: Sequence[Any] | _CompatIndex | None = None,
    ) -> None:
        if isinstance(data, _CompatDataFrame):
            arr = data._data.copy()
            index = data.index if index is None else index
            columns = data.columns if columns is None else columns
        elif isinstance(data, Mapping):
            cols_keys = list(data.keys()) if columns is None else list(columns)
            first_v = next(iter(data.values()), [])
            n_rows = len(first_v) if hasattr(first_v, "__len__") else 0
            arr = (
                np.column_stack([np.asarray(data[k], dtype=np.float64).ravel() for k in cols_keys])
                if cols_keys
                else np.empty((n_rows, 0), dtype=np.float64)
            )
            columns = _CompatIndex(cols_keys)
        else:
            arr = np.asarray(data, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
        self._data = arr
        self.index = (
            index if isinstance(index, _CompatIndex) else _CompatIndex(index or range(arr.shape[0]))
        )
        self.columns = (
            columns
            if isinstance(columns, _CompatIndex)
            else _CompatIndex(columns or range(arr.shape[1]))
        )

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self._data.shape[0]), int(self._data.shape[1]))

    @property
    def empty(self) -> bool:
        return self._data.size == 0

    @property
    def values(self) -> np.ndarray:
        return self._data

    @property
    def T(self) -> _CompatDataFrame:
        return _CompatDataFrame(self._data.T, index=self.columns, columns=self.index)

    @property
    def iloc(self) -> _CompatILoc:
        return _CompatILoc(self)

    def copy(self) -> _CompatDataFrame:
        return _CompatDataFrame(self._data.copy(), index=self.index, columns=self.columns)

    def to_numpy(self) -> np.ndarray:
        return self._data.copy()

    def head(self, n: int = 5) -> _CompatDataFrame:
        k = max(0, int(n))
        return _CompatDataFrame(
            self._data[:k, :].copy(), index=self.index[:k], columns=self.columns
        )

    def tail(self, n: int = 5) -> _CompatDataFrame:
        k = max(0, int(n))
        if k == 0:
            return _CompatDataFrame(
                np.empty((0, self._data.shape[1]), dtype=np.float64), index=[], columns=self.columns
            )
        return _CompatDataFrame(
            self._data[-k:, :].copy(), index=self.index[-k:], columns=self.columns
        )

    def rolling(self, window: int, min_periods: int | None = None) -> _CompatRolling:
        return _CompatRolling(self, int(window), min_periods=min_periods)

    def shift(self, periods: int = 1, fill_value: float = np.nan) -> _CompatDataFrame:
        p = int(periods)
        out = np.full_like(self._data, float(fill_value), dtype=np.float64)
        t = self._data.shape[0]
        if p == 0:
            out[:] = self._data
        elif p > 0 and p < t:
            out[p:, :] = self._data[:-p, :]
        elif p < 0 and (-p) < t:
            out[:p, :] = self._data[-p:, :]
        return _CompatDataFrame(out, index=self.index, columns=self.columns)

    def diff(self, periods: int = 1) -> _CompatDataFrame:
        return _CompatDataFrame(
            self._data - self.shift(periods=periods)._data,
            index=self.index,
            columns=self.columns,
        )

    def pct_change(self, periods: int = 1) -> _CompatDataFrame:
        prev = self.shift(periods=periods)._data
        with np.errstate(divide="ignore", invalid="ignore"):
            out = (self._data - prev) / prev
        return _CompatDataFrame(out, index=self.index, columns=self.columns)

    def mean(self, axis: int = 0) -> _CompatSeries:
        with np.errstate(all="ignore"):
            vals = np.nanmean(self._data, axis=axis)
        return _CompatSeries(vals, index=self.columns if axis == 0 else self.index)

    def std(self, axis: int = 0, ddof: int = 1) -> _CompatSeries:
        with np.errstate(all="ignore"):
            vals = np.nanstd(self._data, axis=axis, ddof=ddof)
        return _CompatSeries(vals, index=self.columns if axis == 0 else self.index)

    def sum(self, axis: int = 0) -> _CompatSeries:
        vals = np.nansum(self._data, axis=axis)
        return _CompatSeries(vals, index=self.columns if axis == 0 else self.index)

    def fillna(self, value: Any) -> _CompatDataFrame:
        arr = self._data.copy()
        arr[~np.isfinite(arr)] = float(value)
        return _CompatDataFrame(arr, index=self.index, columns=self.columns)

    def rank(self, axis: int = 1, pct: bool = False, ascending: bool = True) -> _CompatDataFrame:
        t, n = self._data.shape
        out = np.full_like(self._data, np.nan, dtype=np.float64)
        if axis == 1:
            for i in range(t):
                row = self._data[i, :]
                valid = np.isfinite(row)
                cnt = int(np.count_nonzero(valid))
                if cnt > 0:
                    r = _average_rank_1d(row[valid] if ascending else -row[valid])
                    out[i, valid] = (r / float(cnt)) if pct else r
        else:
            for j in range(n):
                col = self._data[:, j]
                valid = np.isfinite(col)
                cnt = int(np.count_nonzero(valid))
                if cnt > 0:
                    r = _average_rank_1d(col[valid] if ascending else -col[valid])
                    out[valid, j] = (r / float(cnt)) if pct else r
        return _CompatDataFrame(out, index=self.index, columns=self.columns)

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str) or key in self.columns._pos:
            j = self.columns._pos.get(key)
            if j is None:
                raise KeyError(key)
            return _CompatSeries(self._data[:, j], index=self.index)
        if isinstance(key, (list, _CompatIndex)):
            cols = list(key)
            pos = [self.columns._pos[c] for c in cols]
            return _CompatDataFrame(self._data[:, pos], index=self.index, columns=cols)
        raise KeyError(key)


def _compat_to_numeric(arg: Any, errors: str = "raise") -> _CompatSeries:
    del errors
    if isinstance(arg, _CompatSeries):
        return arg.astype(np.float64)
    return _CompatSeries(np.asarray(arg, dtype=np.float64))


def _compat_isna(obj: Any) -> Any:
    if isinstance(obj, _CompatSeries):
        return obj.isna()
    if isinstance(obj, _CompatDataFrame):
        return _CompatDataFrame(~np.isfinite(obj._data), index=obj.index, columns=obj.columns)
    return ~np.isfinite(np.asarray(obj, dtype=np.float64))


def _compat_notna(obj: Any) -> Any:
    if isinstance(obj, _CompatSeries):
        return obj.notna()
    if isinstance(obj, _CompatDataFrame):
        return _CompatDataFrame(np.isfinite(obj._data), index=obj.index, columns=obj.columns)
    return np.isfinite(np.asarray(obj, dtype=np.float64))


def _get_pd() -> Any:
    """返回真实 pandas 模块或轻量兼容垫片，并确保 sys.modules['pandas'] 可用。"""
    if _real_pd is not None:
        return _real_pd
    existing = sys.modules.get("pandas")
    if existing is not None:
        return existing
    mod = types.ModuleType("pandas")
    mod.Series = _CompatSeries  # type: ignore[attr-defined]
    mod.DataFrame = _CompatDataFrame  # type: ignore[attr-defined]
    mod.Index = _CompatIndex  # type: ignore[attr-defined]
    mod.to_numeric = _compat_to_numeric  # type: ignore[attr-defined]
    mod.isna = _compat_isna  # type: ignore[attr-defined]
    mod.isnull = _compat_isna  # type: ignore[attr-defined]
    mod.notna = _compat_notna  # type: ignore[attr-defined]
    mod.notnull = _compat_notna  # type: ignore[attr-defined]
    sys.modules["pandas"] = mod
    return mod


# ==============================================================================
# external_sim.pcmaster.StrategyBase & DataLoader 兼容层
# ==============================================================================


class StrategyBaseShim:
    """`external_sim.pcmaster.StrategyBase` 的轻量化兼容基类。"""

    def __init__(
        self,
        config: Mapping[str, Any] | None = None,
        dataloader: Any | None = None,
        **kwargs: Any,
    ) -> None:
        self.config: dict[str, Any] = dict(config or {})
        self.dataloader = dataloader
        for k, v in kwargs.items():
            setattr(self, k, v)

    def generate_positions(
        self, signals: Any, last_hold: Any | None
    ) -> Any:  # pragma: no cover - 由子类覆写
        raise NotImplementedError(
            "StrategyBase 子类必须实现 generate_positions(signals, last_hold)"
        )


def _ensure_external_sim_shim() -> type[StrategyBaseShim]:
    """确保 `from external_sim.pcmaster.StrategyBase import StrategyBase` 可安全导入。"""
    _get_pd()
    try:
        spec = importlib.util.find_spec("external_sim.pcmaster.StrategyBase")
    except (ImportError, ValueError):
        spec = None

    if spec is not None:
        from external_sim.pcmaster.StrategyBase import StrategyBase  # type: ignore[import-not-found]

        return StrategyBase  # type: ignore[return-value]

    mod_root = sys.modules.get("external_sim")
    if mod_root is None:
        mod_root = types.ModuleType("external_sim")
        mod_root.__path__ = []  # type: ignore[attr-defined]
        sys.modules["external_sim"] = mod_root

    mod_pc = sys.modules.get("external_sim.pcmaster")
    if mod_pc is None:
        mod_pc = types.ModuleType("external_sim.pcmaster")
        mod_pc.__path__ = []  # type: ignore[attr-defined]
        sys.modules["external_sim.pcmaster"] = mod_pc
        mod_root.pcmaster = mod_pc  # type: ignore[attr-defined]

    mod_sb = sys.modules.get("external_sim.pcmaster.StrategyBase")
    if mod_sb is None:
        mod_sb = types.ModuleType("external_sim.pcmaster.StrategyBase")
        mod_sb.StrategyBase = StrategyBaseShim  # type: ignore[attr-defined]
        sys.modules["external_sim.pcmaster.StrategyBase"] = mod_sb
        mod_pc.StrategyBase = mod_sb  # type: ignore[attr-defined]

    return getattr(mod_sb, "StrategyBase", StrategyBaseShim)


class CausalPanelDataLoader:
    """严格因果的 `external_sim.pcmaster.DataLoader` 兼容视图。

    每次仅暴露 `<= _current_t` 的滚动历史切片，严禁前视泄漏。
    """

    def __init__(
        self,
        panel: Panel,
        scores: np.ndarray | None = None,
        risk_store: Any | None = None,
    ) -> None:
        self._pd = _get_pd()
        self._panel = panel
        self._scores = scores
        self._risk_store = risk_store
        self._dates = self._pd.Index([str(d)[:10] for d in panel.dates], name="date")
        self._symbols = self._pd.Index(list(panel.symbols), name="symbol")
        self._current_t = 0
        self._field_lookup: dict[str, str] = {}
        for k in panel.fields:
            self._field_lookup[k.lower()] = k
        for k in panel.aux_fields:
            self._field_lookup.setdefault(k.lower(), k)

        self._factor_ret_mat: np.ndarray | None = None
        self._factor_ret_cols: list[str] = []
        if risk_store is not None and getattr(risk_store, "factor_returns", None) is not None:
            try:
                fr = risk_store.align_factor_returns(panel.dates)
                cols = list(getattr(risk_store, "factors", ()) or [])
                if fr.ndim == 2 and len(cols) == fr.shape[1]:
                    self._factor_ret_mat = fr
                    self._factor_ret_cols = cols
            except Exception:
                self._factor_ret_mat = None

    def set_step(self, t: int) -> None:
        """推进当前因果时间步下标 `t`（`0 <= t < T`）。"""
        self._current_t = max(0, min(int(t), self._panel.T - 1))

    def _slice_df(self, mat: np.ndarray, window: int) -> Any:
        win = max(1, int(window or 1))
        hi = self._current_t + 1
        lo = max(0, hi - win)
        return self._pd.DataFrame(
            np.asarray(mat[lo:hi, :], dtype=np.float64),
            index=self._dates[lo:hi],
            columns=self._symbols,
        )

    def _resolve_field_matrix(self, candidates: tuple[str, ...]) -> np.ndarray | None:
        for cand in candidates:
            if self._panel.has_any_field(cand):
                return self._panel.get_any_field(cand)
            actual = self._field_lookup.get(cand.lower())
            if actual is not None and self._panel.has_any_field(actual):
                return self._panel.get_any_field(actual)
        return None

    def get_Barra(self, field: str, window: int = 5) -> Any:  # noqa: N802
        """读取 Barra 暴露、行业编码、特质收益或因子收益的严格因果窗口切片。"""
        key = str(field).strip()
        low = key.lower()

        if low in ("factorret", "cne5factorret") and self._factor_ret_mat is not None:
            win = max(1, int(window or 1))
            hi = self._current_t + 1
            lo = max(0, hi - win)
            return self._pd.DataFrame(
                self._factor_ret_mat[lo:hi, :],
                index=self._dates[lo:hi],
                columns=self._factor_ret_cols,
            )

        if low == "industry":
            mat = self._resolve_field_matrix(("barra_industry", "industry_code", "sector"))
        elif low in ("specret", "spec_ret"):
            mat = self._resolve_field_matrix(("spec_ret_vwap30", "cne5_spec_ret"))
        elif key.upper() in BARRA_STYLE_FACTORS:
            mat = self._resolve_field_matrix((f"barra_{low}", low))
        else:
            mat = self._resolve_field_matrix((key, f"barra_{low}"))

        if mat is None:
            raise KeyError(f"Barra 字段不存在: {field}")
        return self._slice_df(mat, window)

    def get_close(self, window: int = 5) -> Any:
        mat = self._resolve_field_matrix(("close_hfq", "close_adj", "close_raw", "close"))
        if mat is None:
            raise KeyError("缺少 close 字段")
        return self._slice_df(mat, window)

    def get_preclose(self, window: int = 5) -> Any:
        mat = self._resolve_field_matrix(("pre_close_raw", "pre_close", "close_raw"))
        if mat is None:
            return self.get_close(window)
        return self._slice_df(mat, window)

    def get_vwap(self, window: int = 5) -> Any:
        mat = self._resolve_field_matrix(("vwap_open_30m_adj", "vwap_open_30m_raw", "vwap_adj"))
        if mat is None:
            return self.get_close(window)
        return self._slice_df(mat, window)

    def get_market_cap(self, window: int = 5) -> Any:
        mat = self._resolve_field_matrix(("mkt_cap", "float_mkt_cap", "market_cap"))
        if mat is None:
            raise KeyError("缺少 mkt_cap 字段")
        return self._slice_df(mat, window)

    def get_base(self, window: int = 5) -> Any:
        win = max(1, int(window or 1))
        hi = self._current_t + 1
        lo = max(0, hi - win)
        return self._pd.DataFrame(
            self._panel.mask[lo:hi, :].astype(np.float64),
            index=self._dates[lo:hi],
            columns=self._symbols,
        )

    def get_suspend(self, window: int = 5) -> Any:
        mat = self._resolve_field_matrix(("is_suspended", "suspend_stock", "barra_suspend"))
        if mat is None:
            win = max(1, int(window or 1))
            hi = self._current_t + 1
            lo = max(0, hi - win)
            return self._pd.DataFrame(
                np.zeros((hi - lo, self._panel.N), dtype=np.float64),
                index=self._dates[lo:hi],
                columns=self._symbols,
            )
        return self._slice_df(mat, window)

    def get_limit(self, window: int = 5) -> Any:
        mat = self._resolve_field_matrix(("can_buy_mask", "limit_mask"))
        if mat is None:
            win = max(1, int(window or 1))
            hi = self._current_t + 1
            lo = max(0, hi - win)
            return self._pd.DataFrame(
                np.ones((hi - lo, self._panel.N), dtype=np.float64),
                index=self._dates[lo:hi],
                columns=self._symbols,
            )
        return self._slice_df(mat, window)

    def get_signals(self, window: int = 5) -> Any:
        if self._scores is None:
            raise KeyError("当前尚未绑定信号矩阵")
        return self._slice_df(self._scores, window)


def load_strategy_class_from_code(
    code: str,
    strategy_class_name: str | None = None,
) -> tuple[type[Any], str]:
    """编译用户 Python 源码并定位目标 `StrategyBase` 子类。"""
    src = (code or "").strip()
    if not src:
        raise ValueError("自定义策略 Python 源码不能为空")

    try:
        ast.parse(src)
    except SyntaxError as exc:
        raise ValueError(f"策略 Python 语法错误 (line {exc.lineno}): {exc.msg}") from exc

    base_cls = _ensure_external_sim_shim()
    namespace: dict[str, Any] = {
        "__name__": "factorlib_user_custom_strategy",
        "StrategyBase": base_cls,
    }
    exec(compile(src, "<custom_strategy.py>", "exec"), namespace, namespace)  # noqa: S102

    req_name = (strategy_class_name or "").strip()
    if req_name:
        target = namespace.get(req_name)
        if target is None or not isinstance(target, type):
            raise ValueError(f"未在源码中找到指定的策略类: {req_name}")
        return target, req_name

    candidates: list[tuple[str, type[Any]]] = []
    for k, v in namespace.items():
        if not isinstance(v, type) or v is base_cls or v is StrategyBaseShim:
            continue
        if v.__module__ != "factorlib_user_custom_strategy":
            continue
        is_sub = False
        try:
            is_sub = issubclass(v, (base_cls, StrategyBaseShim))
        except TypeError:
            is_sub = False
        if is_sub or hasattr(v, "generate_positions"):
            candidates.append((k, v))

    if not candidates:
        raise ValueError(
            "源码中未找到任何继承 StrategyBase 或实现 generate_positions(signals, last_hold) 的策略类"
        )
    cls_name, cls_obj = candidates[-1]
    return cls_obj, cls_name


def _instantiate_strategy(
    cls_obj: type[Any],
    config: Mapping[str, Any],
    dataloader: CausalPanelDataLoader,
) -> Any:
    """兼容不同 `StrategyBase` 构造签名进行实例化。"""
    cfg_dict = dict(config)
    try:
        inst = cls_obj(config=cfg_dict, dataloader=dataloader)
    except TypeError:
        try:
            inst = cls_obj(cfg_dict, dataloader)
        except TypeError:
            inst = cls_obj()
            inst.config = cfg_dict
            inst.dataloader = dataloader
    if not hasattr(inst, "config") or inst.config is None:
        inst.config = cfg_dict
    if not hasattr(inst, "dataloader") or inst.dataloader is None:
        inst.dataloader = dataloader
    return inst


@contextlib.contextmanager
def _mosek_env(mosek_license_file: Path | None) -> Any:
    if mosek_license_file is None or not mosek_license_file.exists():
        yield
        return
    prev = os.environ.get("MOSEKLM_LICENSE_FILE")
    if not prev:
        os.environ["MOSEKLM_LICENSE_FILE"] = str(mosek_license_file)
    try:
        yield
    finally:
        if not prev:
            os.environ.pop("MOSEKLM_LICENSE_FILE", None)


def _series_to_weight_row(
    pos: Any,
    symbols: list[str],
    sym_to_idx: dict[str, int],
    *,
    invest_ratio: float,
) -> np.ndarray:
    n = len(symbols)
    w = np.zeros(n, dtype=np.float64)
    if pos is None:
        return w
    if hasattr(pos, "items") and callable(pos.items):
        for k, val in pos.items():
            idx = sym_to_idx.get(str(k))
            if idx is not None and val is not None and np.isfinite(float(val)):
                w[idx] = max(0.0, float(val))
    else:
        arr = np.asarray(pos, dtype=np.float64).ravel()
        if arr.size == n:
            w = np.where(np.isfinite(arr) & (arr > 0.0), arr, 0.0)
    total = float(np.sum(w))
    if total > 1e-12:
        w = w * (float(invest_ratio) / total)
    return w


def run_custom_strategy_day(
    code: str,
    panel: Panel,
    alpha_1d: np.ndarray,
    t_idx: int,
    *,
    strategy_class: str | None = None,
    strategy_config: Mapping[str, Any] | None = None,
    risk_store: Any | None = None,
    mosek_license_file: Path | None = None,
    invest_ratio: float = 1.0,
) -> tuple[np.ndarray, str]:
    """在单日 `t_idx` 上执行自定义 `StrategyBase` 进行快速诊断。"""
    pd_mod = _get_pd()
    cls_obj, cls_name = load_strategy_class_from_code(code, strategy_class)
    loader = CausalPanelDataLoader(panel, risk_store=risk_store)
    loader.set_step(t_idx)
    inst = _instantiate_strategy(cls_obj, strategy_config or {}, loader)

    symbols = list(panel.symbols)
    sym_to_idx = {s: j for j, s in enumerate(symbols)}
    valid_t = np.asarray(panel.mask[t_idx], dtype=bool) & np.isfinite(alpha_1d)
    idx_arr = np.flatnonzero(valid_t)
    if idx_arr.size == 0:
        return np.zeros(len(symbols), dtype=np.float64), cls_name
    signals_t = pd_mod.Series(
        alpha_1d[idx_arr],
        index=[symbols[j] for j in idx_arr],
        dtype=np.float64,
    )
    if not signals_t.index.is_unique:
        signals_t = signals_t[~signals_t.index.duplicated(keep="first")]
    with _mosek_env(mosek_license_file):
        res_pos = inst.generate_positions(signals_t, None)
    w = _series_to_weight_row(res_pos, symbols, sym_to_idx, invest_ratio=invest_ratio)
    return w, cls_name


def run_custom_strategy_weights(
    code: str,
    panel: Panel,
    scores: np.ndarray,
    *,
    strategy_class: str | None = None,
    strategy_config: Mapping[str, Any] | None = None,
    risk_store: Any | None = None,
    mosek_license_file: Path | None = None,
    invest_ratio: float = 1.0,
    price_basis: str = "hfq",
    entry_window: str = "vwap_open_30m",
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> tuple[np.ndarray, str]:
    """逐日因果执行自定义 `StrategyBase` 生成 `(T, N, order='F')` 目标权重矩阵。"""
    pd_mod = _get_pd()
    cls_obj, cls_name = load_strategy_class_from_code(code, strategy_class)
    T, N = panel.shape
    if scores.shape != (T, N):
        raise ValueError(f"scores 形状 {scores.shape} 与面板 {(T, N)} 不一致")

    loader = CausalPanelDataLoader(panel, scores=scores, risk_store=risk_store)
    inst = _instantiate_strategy(cls_obj, strategy_config or {}, loader)

    try:
        exec_p, close_p = _resolve_exec_and_close_prices(
            panel, price_basis=price_basis, entry_window=entry_window
        )
    except Exception:
        exec_p = None
        close_p = None

    symbols = list(panel.symbols)
    sym_to_idx = {s: j for j, s in enumerate(symbols)}
    weights = np.zeros((T, N), dtype=np.float64, order="F")
    tracker = PositionDriftTracker(reserve_cash=1.0)
    last_hold_series: Any | None = None
    iso_dates = [str(d)[:10] for d in panel.dates]

    with _mosek_env(mosek_license_file):
        for t in range(T):
            loader.set_step(t)
            row_sig = np.asarray(scores[t], dtype=np.float64)
            valid_t = np.asarray(panel.mask[t], dtype=bool) & np.isfinite(row_sig)
            idx_arr = np.flatnonzero(valid_t)
            if idx_arr.size == 0:
                if last_hold_series is not None:
                    weights[t] = _series_to_weight_row(
                        last_hold_series, symbols, sym_to_idx, invest_ratio=invest_ratio
                    )
            else:
                signals_t = pd_mod.Series(
                    row_sig[idx_arr],
                    index=[symbols[j] for j in idx_arr],
                    dtype=np.float64,
                )
                if not signals_t.index.is_unique:
                    signals_t = signals_t[~signals_t.index.duplicated(keep="first")]
                pos_t = inst.generate_positions(signals_t, last_hold_series)
                w_norm = _series_to_weight_row(pos_t, symbols, sym_to_idx, invest_ratio=1.0)
                weights[t] = w_norm * float(invest_ratio)

                if exec_p is not None and close_p is not None:
                    drifted = tracker.update(
                        w_norm, exec_p[t], close_p[t], reserve_cash=float(invest_ratio)
                    )
                else:
                    drifted = tracker.update(w_norm, reserve_cash=float(invest_ratio))
                nz = np.flatnonzero(drifted > 1e-12)
                last_hold_series = (
                    pd_mod.Series(drifted[nz], index=[symbols[j] for j in nz], dtype=np.float64)
                    if nz.size > 0
                    else None
                )

            if progress_cb is not None:
                progress_cb(t + 1, T, iso_dates[t])

    return np.asfortranarray(weights, dtype=np.float64), cls_name
