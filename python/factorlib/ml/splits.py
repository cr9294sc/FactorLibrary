"""Purged & Embargoed Walk-Forward 扩展/滚动窗口切分器 (ml/splits.py)。

严格遵循白皮书 11.2 节架构设计：
- 采用扩展窗口 (Expanding Window) 或固定滚动窗口 (Rolling Window)；
- 训练与验证标签在下一阶段首日前成熟，至少净化 h+1 个交易日；
- 支持验证集与测试集起始端 Embargo 静默隔离；
- 输出强类型 WalkForwardFold 容器，支持全生命周期因果可追溯性审计。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from factorlib.core.config import WalkForwardConfig
from factorlib.core.labels import assert_label_maturity, label_maturity_idx, validate_trading_dates

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WalkForwardFold:
    """单折 Walk-Forward 切分数据容器。"""

    fold_idx: int
    predict_year: int
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray
    train_dates: np.ndarray
    val_dates: np.ndarray
    test_dates: np.ndarray
    purge_train_indices: np.ndarray
    purge_val_indices: np.ndarray
    embargo_val_indices: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    embargo_test_indices: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))

    def __post_init__(self) -> None:
        for name in ("train_indices", "val_indices", "test_indices"):
            idx = getattr(self, name)
            if not isinstance(idx, np.ndarray) or idx.ndim != 1 or idx.dtype.kind not in "iu":
                raise ValueError(f"{name} 必须是一维整型数组")
            # 直接比较相邻元素，避免无符号索引相减下溢。
            if np.any(idx < 0) or np.any(idx[1:] <= idx[:-1]):
                raise ValueError(f"{name} 必须非负且严格单调递增，禁止随机切分或重复索引")

        if (
            len(self.train_indices) > 0
            and len(self.val_indices) > 0
            and np.max(self.train_indices) >= np.min(self.val_indices)
        ):
            raise ValueError("训练集最大索引必须严格小于验证集最小索引 (存在信息交叉)")

        if (
            len(self.val_indices) > 0
            and len(self.test_indices) > 0
            and np.max(self.val_indices) >= np.min(self.test_indices)
        ):
            raise ValueError("验证集最大索引必须严格小于测试集最小索引 (存在信息交叉)")

        if (
            len(self.purge_train_indices) > 0
            and len(self.train_indices) > 0
            and np.max(self.train_indices) >= np.min(self.purge_train_indices)
        ):
            raise ValueError("Purge 训练隔离区必须位于训练集有效数据之后")

        if (
            len(self.purge_val_indices) > 0
            and len(self.val_indices) > 0
            and np.max(self.val_indices) >= np.min(self.purge_val_indices)
        ):
            raise ValueError("Purge 验证隔离区必须位于验证集有效数据之后")

    @property
    def n_train(self) -> int:
        return len(self.train_indices)

    @property
    def n_val(self) -> int:
        return len(self.val_indices)

    @property
    def n_test(self) -> int:
        return len(self.test_indices)

    @property
    def n_purge(self) -> int:
        return len(self.purge_train_indices) + len(self.purge_val_indices)

    def assert_maturity(self, horizon: int) -> None:
        for source, target in (
            (self.train_indices, self.val_indices),
            (self.val_indices, self.test_indices),
        ):
            assert_label_maturity(int(source.max()), int(target.min()), horizon)


class PurgedWalkForwardSplitter:
    """Purged & Embargoed 滚动扩展窗口切分器。

    Parameters
    ----------
    start_predict_year:
        首个预测年份 (如 2018)
    end_predict_year:
        最终预测年份 (如 2026)
    train_window:
        'expanding' (扩展窗口) 或 'rolling' (固定窗口)
    min_train_years:
        最少历史训练年份数 (默认 5)
    purge_window:
        训练集与验证集尾部净化天数下限 (默认 5)
    horizon:
        标签持有期。旧调用未指定时按 purge_window 推定，最短 1 天。
    validation_size_days:
        早停验证集交易日数 (默认 252, 约为 1 年)
    embargo_window:
        验证集/测试集起始端静默观察天数 (默认 0)
    strict_min_years:
        是否严格强制历史年份数 >= min_train_years (测试小样本时可置为 False)
    """

    def __init__(
        self,
        start_predict_year: int = 2018,
        end_predict_year: int = 2026,
        train_window: str = "expanding",
        min_train_years: int = 5,
        purge_window: int = 5,
        validation_size_days: int = 252,
        embargo_window: int = 0,
        strict_min_years: bool = True,
        *,
        horizon: int | None = None,
    ) -> None:
        if train_window not in ("expanding", "rolling"):
            raise ValueError(
                f"train_window 必须为 'expanding' 或 'rolling', 实际为 {train_window!r}"
            )
        if start_predict_year > end_predict_year:
            raise ValueError(
                f"start_predict_year ({start_predict_year}) 不能晚于 end_predict_year ({end_predict_year})"
            )
        if purge_window < 0:
            raise ValueError(f"purge_window 不能为负数: {purge_window}")
        if embargo_window < 0:
            raise ValueError(f"embargo_window 不能为负数: {embargo_window}")

        self.start_predict_year = start_predict_year
        self.end_predict_year = end_predict_year
        self.train_window = train_window
        self.min_train_years = min_train_years
        self.horizon = max(1, purge_window) if horizon is None else horizon
        self.purge_window = max(purge_window, label_maturity_idx(0, self.horizon))
        self.validation_size_days = validation_size_days
        self.embargo_window = embargo_window
        self.strict_min_years = strict_min_years
        self.skipped_folds: list[dict[str, int | str]] = []

    def _skip_fold(self, year: int, reason: str) -> None:
        self.skipped_folds.append({"predict_year": year, "reason": reason})
        logger.warning("跳过 %d 年折，%s", year, reason)

    @classmethod
    def from_config(
        cls, cfg: WalkForwardConfig, strict_min_years: bool = True, *, horizon: int | None = None
    ) -> PurgedWalkForwardSplitter:
        """从 WalkForwardConfig 强类型配置实例构建切分器。"""
        return cls(
            start_predict_year=cfg.start_predict_year,
            end_predict_year=cfg.end_predict_year,
            train_window=cfg.train_window,
            min_train_years=cfg.min_train_years,
            purge_window=cfg.purge_window,
            validation_size_days=cfg.validation_size_days,
            embargo_window=cfg.embargo_window,
            strict_min_years=strict_min_years,
            horizon=horizon,
        )

    def split(self, dates: Sequence[Any] | np.ndarray) -> list[WalkForwardFold]:
        """对给定的交易日期时间序列执行全流程 Purged Walk-Forward 切分。

        Parameters
        ----------
        dates:
            一维有序日期序列 (字符串、date、datetime 或 datetime64)

        Returns
        -------
        list[WalkForwardFold]
            生成的每折切分容器列表
        """
        self.skipped_folds.clear()
        arr_dates = np.asarray(dates)
        calendar = validate_trading_dates(arr_dates)
        years = np.array([d.year for d in calendar], dtype=np.int32)
        unique_years = sorted(set(years.tolist()))

        # 筛选满足预测区间的年份
        target_years = [
            y for y in unique_years if self.start_predict_year <= y <= self.end_predict_year
        ]

        folds: list[WalkForwardFold] = []
        for fold_idx, pred_year in enumerate(target_years):
            # 1. 确定测试集 (Year = pred_year)
            test_mask = years == pred_year
            raw_test_idx = np.where(test_mask)[0]
            test_start = raw_test_idx[0]
            if test_start == 0:
                self._skip_fold(pred_year, "无训练及验证历史")
                continue

            if len(raw_test_idx) <= self.embargo_window:
                self._skip_fold(pred_year, "测试期不足以执行 Embargo")
                continue
            embargo_test_idx = raw_test_idx[: self.embargo_window]
            test_idx = raw_test_idx[self.embargo_window :]

            # 2. 确定候选验证集 (通常取 pred_year - 1 年，或往前至多 validation_size_days 天)
            prior_indices = np.arange(0, test_start, dtype=np.int64)
            val_year = pred_year - 1
            val_year_mask = years[prior_indices] == val_year
            if np.any(val_year_mask):
                cand_val_idx = prior_indices[val_year_mask]
            else:
                # 如果没有整年前置年，截取最后至多 validation_size_days 天且不占用超过半数历史
                max_val_len = min(self.validation_size_days, max(1, len(prior_indices) // 2))
                cand_val_idx = prior_indices[-max_val_len:]

            if len(cand_val_idx) <= self.purge_window + self.embargo_window:
                self._skip_fold(pred_year, "验证期不足以执行 Purge 和 Embargo")
                continue

            purge_val_idx = cand_val_idx[-self.purge_window :]
            embargo_val_idx = cand_val_idx[: self.embargo_window]
            val_idx = cand_val_idx[self.embargo_window : -self.purge_window]

            # 3. 确定候选训练集 (验证集之前的所有交易日)
            val_start = cand_val_idx[0]
            cand_train_idx = prior_indices[prior_indices < val_start]
            train_years = sorted(set(years[cand_train_idx].tolist()))
            if self.strict_min_years and len(train_years) < self.min_train_years:
                self._skip_fold(pred_year, f"训练期不足 {self.min_train_years} 年")
                continue

            if self.train_window == "rolling" and len(train_years) > self.min_train_years:
                # 滚动窗口：只保留最近 min_train_years 年
                keep_years = set(train_years[-self.min_train_years :])
                mask_rolling = np.isin(years[cand_train_idx], list(keep_years))
                cand_train_idx = cand_train_idx[mask_rolling]

            if len(cand_train_idx) <= self.purge_window:
                self._skip_fold(pred_year, "训练期不足以执行 Purge")
                continue
            purge_train_idx = cand_train_idx[-self.purge_window :]
            train_idx = cand_train_idx[: -self.purge_window]

            folds.append(
                WalkForwardFold(
                    fold_idx=fold_idx,
                    predict_year=pred_year,
                    train_indices=train_idx,
                    val_indices=val_idx,
                    test_indices=test_idx,
                    train_dates=arr_dates[train_idx],
                    val_dates=arr_dates[val_idx],
                    test_dates=arr_dates[test_idx],
                    purge_train_indices=purge_train_idx,
                    purge_val_indices=purge_val_idx,
                    embargo_val_indices=embargo_val_idx,
                    embargo_test_indices=embargo_test_idx,
                )
            )

        if not folds:
            raise ValueError(
                f"无法生成有效 Walk-Forward 折，预测年份 {self.start_predict_year}~"
                f"{self.end_predict_year}，purge_window={self.purge_window}"
            )
        for fold in folds:
            fold.assert_maturity(self.horizon)
        return folds
