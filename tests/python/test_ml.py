"""P5 验收测试：Walk-Forward 机器学习多因子合成管线 (tests/python/test_ml.py)。

覆盖白皮书第 11 章与 P5 阶段全部验收指标：
1. `ml/splits.py` (Purged & Embargoed 扩展/滚动窗口切分器)：
   - 验证无重叠严格因果隔离：训练集、验证集、测试集与 Purge 隔离区两两互斥；
   - 验证 Purge 机制使标签在下一阶段首日前成熟；
   - 验证 Embargo 机制在验证集/测试集前端的静默隔离；
   - 验证 expanding 与 rolling 窗口行为。
2. `ml/dataset.py` (特征工程标准流)：
   - 验证方向对齐 (align_directions)；
   - 验证截面中位数极值截断 (MAD Winsorization) 有效抑制异常值且保真正常值；
   - 验证截面排序高斯化 (Rank Gauss Transform) 单调保序、均值近零、方差近 1、有限无 Inf；
   - 验证 `MLDatasetBuilder` 平铺拼装与面板回填二维重构。
3. `ml/models` (基线与核心模型族)：
   - 验证 Equal Weight、Rolling ICIR、Ridge 与 LightGBM 拟合与预测；
   - 验证 LightGBM 超参硬约束、早停机制与特征增益提取。
4. `ml/pipeline.py` (端到端合成与优势验收)：
   - 验证 WalkForwardPipeline 全流程串通；
   - 验证导出 `pred_panel.parquet` 格式完备；
   - 验证在带非线性交互的信号面板上，LightGBM 样本外 RankIC 表现稳健优异。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
from factorlib.core.config import LightGBMConfig, MLConfig, WalkForwardConfig
from factorlib.core.errors import LookaheadViolationError
from factorlib.core.panel import Panel
from factorlib.ml.dataset import (
    MLDatasetBuilder,
    align_directions,
    mad_winsorize,
    parse_label_horizon,
    preprocess_factors,
    rank_gauss_transform,
)
from factorlib.ml.models import (
    LightGBMModel,
    create_model,
)
from factorlib.ml.pipeline import WalkForwardPipeline, _calc_rank_ic
from factorlib.ml.splits import PurgedWalkForwardSplitter, WalkForwardFold


# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------
@pytest.fixture
def sample_multi_year_dates() -> np.ndarray:
    """生成 2011 到 2020 年，每年 250 个交易日的日期数组。"""
    dates = []
    for y in range(2011, 2021):
        for d in range(1, 251):
            month = ((d - 1) // 25) + 1
            day = ((d - 1) % 25) + 1
            dates.append(f"{y}-{month:02d}-{day:02d}")
    return np.array(dates)


@pytest.fixture
def synthetic_ml_panel() -> tuple[Panel, dict[str, np.ndarray], dict[str, int]]:
    """构建带非线性特征组合与多时段的合成面板与因子库。"""
    rng = np.random.default_rng(20261020)
    # 构造 2014 到 2020 年每年 60 天，共 420 天
    dates_list = []
    for y in range(2014, 2021):
        for d in range(1, 61):
            month = ((d - 1) // 20) + 1
            day = ((d - 1) % 20) + 1
            dates_list.append(f"{y}-{month:02d}-{day:02d}")

    dates = np.array(dates_list)
    T = len(dates)
    N = 12
    symbols = [f"SYM_{i:02d}" for i in range(N)]

    # 基础特征
    f1 = rng.normal(0.0, 1.0, size=(T, N))  # 动量型
    f2 = rng.normal(0.0, 1.0, size=(T, N))  # 展期型
    f3 = rng.normal(0.0, 1.0, size=(T, N))  # 噪声型

    # 注入轻微缺失
    f1[rng.random((T, N)) < 0.05] = np.nan

    # 制造非线性与交互关系的真实标签 y_5:
    # y_5 = 0.5 * f1 + 0.4 * f2 + 0.6 * (f1 * f2) + noise
    clean_f1 = np.nan_to_num(f1, nan=0.0)
    y_5 = 0.50 * clean_f1 + 0.40 * f2 + 0.60 * (clean_f1 * f2) + rng.normal(0.0, 0.2, size=(T, N))

    fields = {
        "close": np.asfortranarray(np.abs(f1) + 100.0),
        "volume": np.asfortranarray(np.abs(f2) * 1000.0 + 500.0),
    }
    labels = {
        "y_5": np.asfortranarray(y_5),
    }
    mask = np.ones((T, N), dtype=bool, order="F")

    panel = Panel(
        dates=dates,
        symbols=symbols,
        fields=fields,
        mask=mask,
        labels=labels,
        meta={"panel_version": "v1_test"},
    )

    factor_matrices = {
        "factor_1": np.asfortranarray(f1),
        "factor_2": np.asfortranarray(f2),
        "factor_noise": np.asfortranarray(f3),
    }
    factor_signs = {
        "factor_1": 1,
        "factor_2": 1,
        "factor_noise": 1,
    }

    return panel, factor_matrices, factor_signs


# ------------------------------------------------------------------------------
# 1. PurgedWalkForwardSplitter 单元测试
# ------------------------------------------------------------------------------
def test_purged_walk_forward_expanding(sample_multi_year_dates: np.ndarray):
    """验证扩展窗口切分器的因果防未来隔离红线与 Purge 剔除逻辑。"""
    h = 5
    splitter = PurgedWalkForwardSplitter(
        start_predict_year=2018,
        end_predict_year=2020,
        train_window="expanding",
        min_train_years=4,
        purge_window=h,
        validation_size_days=250,
        embargo_window=0,
    )

    folds = splitter.split(sample_multi_year_dates)
    assert len(folds) == 3
    assert [f.predict_year for f in folds] == [2018, 2019, 2020]

    for fold in folds:
        assert isinstance(fold, WalkForwardFold)
        assert fold.n_train > 0
        assert fold.n_val > 0
        assert fold.n_test > 0

        # 1. 严格时序单调递增无未来泄漏
        max_train = int(np.max(fold.train_indices))
        min_purge_train = int(np.min(fold.purge_train_indices))
        max_purge_train = int(np.max(fold.purge_train_indices))
        min_val = int(np.min(fold.val_indices))
        max_val = int(np.max(fold.val_indices))
        min_purge_val = int(np.min(fold.purge_val_indices))
        max_purge_val = int(np.max(fold.purge_val_indices))
        min_test = int(np.min(fold.test_indices))

        assert max_train < min_purge_train
        assert max_purge_train < min_val
        assert max_val < min_purge_val
        assert max_purge_val < min_test

        # 2. 精确 Purge 剔除天数核验
        assert len(fold.purge_train_indices) == h + 1
        assert len(fold.purge_val_indices) == h + 1
        assert sample_multi_year_dates[max_train + 1 + h] < fold.val_dates[0]
        assert sample_multi_year_dates[max_val + 1 + h] < fold.test_dates[0]

        # 3. 集合两两互斥
        train_set = set(fold.train_indices.tolist())
        pt_set = set(fold.purge_train_indices.tolist())
        val_set = set(fold.val_indices.tolist())
        pv_set = set(fold.purge_val_indices.tolist())
        test_set = set(fold.test_indices.tolist())

        assert len(train_set & pt_set) == 0
        assert len(pt_set & val_set) == 0
        assert len(val_set & pv_set) == 0
        assert len(pv_set & test_set) == 0
        assert len(train_set & test_set) == 0

    # 验证扩展窗口特性：后一折的训练集样本量严格大于前一折
    assert folds[1].n_train > folds[0].n_train
    assert folds[2].n_train > folds[1].n_train


def test_purged_walk_forward_rolling(sample_multi_year_dates: np.ndarray):
    """验证固定滚动窗口 (rolling) 切分器。"""
    splitter = PurgedWalkForwardSplitter(
        start_predict_year=2018,
        end_predict_year=2020,
        train_window="rolling",
        min_train_years=4,
        purge_window=5,
        validation_size_days=250,
        embargo_window=0,
    )
    folds = splitter.split(sample_multi_year_dates)
    assert len(folds) == 3

    assert all(fold.n_train == 4 * 250 - 6 for fold in folds)


def test_label_horizon_requires_exact_name() -> None:
    assert parse_label_horizon("y_idio_20") == 20
    assert parse_label_horizon("r_exec_next") == 1
    for invalid in ("ret_20", "y_05", "y_0", "y_idio_5d", "prefix_y_5"):
        with pytest.raises(ValueError, match=f"未知或非法预测标签 '{invalid}'"):
            parse_label_horizon(invalid)


def test_short_folds_skip_with_reason_and_fail_if_none(caplog: pytest.LogCaptureFixture) -> None:
    dates = [
        "2021-12-31",
        "2022-12-28",
        "2022-12-29",
        "2022-12-30",
        "2023-01-03",
        "2023-12-28",
        "2023-12-29",
        "2024-01-02",
    ]
    splitter = PurgedWalkForwardSplitter(2023, 2024, min_train_years=1, purge_window=1)
    (fold,) = splitter.split(dates)
    assert "2023" in caplog.text
    assert "训练" in caplog.text
    assert splitter.skipped_folds == [{"predict_year": 2023, "reason": "训练期不足以执行 Purge"}]
    assert fold.train_dates[-1] == "2022-12-28"
    assert fold.val_dates[-1] == "2023-01-03"
    assert dates[fold.val_indices[-1] + 2] == "2023-12-29"
    with pytest.raises(ValueError, match="Walk-Forward"):
        splitter.split(dates[:-1])
    with pytest.raises(ValueError, match="交易日"):
        splitter.split([*dates, dates[-1]])


def test_ml_requires_requested_label(synthetic_ml_panel) -> None:
    panel, factors, _ = synthetic_ml_panel
    with pytest.raises(KeyError, match="y_20"):
        MLDatasetBuilder(panel, factors, target_label="y_20")
    with pytest.raises(KeyError, match="y_20"):
        MLDatasetBuilder(panel, factors, target_label="y_20", target_matrix=panel.labels["y_5"])
    with pytest.raises(KeyError, match="y_20"):
        WalkForwardPipeline(panel, MLConfig(target_label="y_20"), factors)


def test_ml_long_label_uses_actual_horizon_and_rejects_empty_training(synthetic_ml_panel) -> None:
    panel, factors, _ = synthetic_ml_panel
    panel.labels["y_idio_20"] = panel.labels["y_5"].copy()
    config = MLConfig(
        target_label="y_idio_20",
        walk_forward=WalkForwardConfig(
            start_predict_year=2018, end_predict_year=2018, purge_window=1, min_train_years=1
        ),
        models=("equal_weight",),
    )
    pipeline = WalkForwardPipeline(panel, config, {"feature": factors["factor_2"]})
    (fold,) = pipeline.run().fold_metrics
    assert fold["n_train"] == (3 * 60 - 21) * 12
    assert fold["n_val"] == (60 - 21) * 12
    (short_gap,) = PurgedWalkForwardSplitter.from_config(config.walk_forward).split(panel.dates)
    builder = MLDatasetBuilder(panel, factors, target_label="y_idio_20", preprocess=False)
    with pytest.raises(LookaheadViolationError):
        builder.get_fold_datasets(short_gap)
    panel.labels["y_idio_20"][: 3 * 60] = np.nan
    with pytest.raises(ValueError, match="有效样本"):
        pipeline.run()


def test_purged_walk_forward_embargo(sample_multi_year_dates: np.ndarray):
    """验证 Embargo 静默观察期天数隔离。"""
    embargo_days = 3
    splitter = PurgedWalkForwardSplitter(
        start_predict_year=2018,
        end_predict_year=2018,
        train_window="expanding",
        min_train_years=4,
        purge_window=5,
        validation_size_days=250,
        embargo_window=embargo_days,
    )
    folds = splitter.split(sample_multi_year_dates)
    assert len(folds) == 1
    f = folds[0]
    assert len(f.embargo_val_indices) == embargo_days
    assert len(f.embargo_test_indices) == embargo_days
    assert np.max(f.embargo_test_indices) < np.min(f.test_indices)


# ------------------------------------------------------------------------------
# 2. 特征工程预处理单元测试
# ------------------------------------------------------------------------------
def test_align_directions():
    """验证因子方向对齐。"""
    mat1 = np.ones((5, 5))
    mat2 = np.ones((5, 5)) * 2.0
    res = align_directions({"f1": mat1, "f2": mat2}, {"f1": 1, "f2": -1})
    np.testing.assert_array_equal(res["f1"], mat1)
    np.testing.assert_array_equal(res["f2"], -mat2)


def test_mad_winsorize():
    """验证截面 MAD 离群点中位数截断。"""
    rng = np.random.default_rng(42)
    # 正常数据服从 N(10, 2)
    row = rng.normal(10.0, 2.0, size=(1, 50))
    # 注入严重离群点
    row[0, 0] = 1000.0
    row[0, 1] = -1000.0

    clipped = mad_winsorize(row, n_mad=5.0)

    # 离群点必须被拉回边界
    assert clipped[0, 0] < 100.0
    assert clipped[0, 1] > -100.0
    # 正常数据基本保持不变
    assert abs(clipped[0, 10] - row[0, 10]) < 1e-9


def test_rank_gauss_transform():
    """验证截面排序高斯化 (Rank Gauss Transform) 数学性质。"""
    rng = np.random.default_rng(42)
    T, N = 10, 100
    mat = rng.uniform(-100.0, 100.0, size=(T, N))
    mat[0, 0] = np.nan  # 测试 NaN 保留

    gauss = rank_gauss_transform(mat)

    assert np.isnan(gauss[0, 0])
    # 检查单调性：对每一行，原值大小排序与变换后大小排序 100% 一致
    for t in range(T):
        valid = ~np.isnan(mat[t, :])
        orig_valid = mat[t, valid]
        gauss_valid = gauss[t, valid]

        orig_order = np.argsort(orig_valid)
        gauss_order = np.argsort(gauss_valid)
        np.testing.assert_array_equal(orig_order, gauss_order)

        # 检查高斯化均值接近 0
        assert abs(np.mean(gauss_valid)) < 1e-12
        # 标准差接近 1 (对于 N=100 均匀分布采样分位数，标准差约 0.95~1.0)
        assert 0.90 <= np.std(gauss_valid) <= 1.05
        # 绝无无穷大
        assert np.all(np.isfinite(gauss_valid))


def test_preprocess_factors_pipeline():
    """验证完整的预处理标准流。"""
    m = np.random.randn(5, 10)
    signs = {"f1": -1}
    pre = preprocess_factors({"f1": m}, factor_signs=signs)
    assert "f1" in pre
    assert pre["f1"].shape == (5, 10)
    assert pre["f1"].flags.f_contiguous


# ------------------------------------------------------------------------------
# 3. 数据集构建与二维面板重构测试
# ------------------------------------------------------------------------------
def test_dataset_builder_and_reconstruct(synthetic_ml_panel):
    """验证 MLDatasetBuilder 平铺切片提取与反向面板重构精度。"""
    panel, factor_matrices, factor_signs = synthetic_ml_panel

    builder = MLDatasetBuilder(
        panel=panel,
        factor_matrices=factor_matrices,
        factor_signs=factor_signs,
        target_label="y_5",
        preprocess=True,
    )

    row_indices = np.array([0, 1, 2, 3], dtype=np.int64)
    ds = builder.build_slice(row_indices)

    assert ds.n_features == 3
    assert ds.n_samples > 0
    assert len(ds.groups) == len(row_indices)

    # 模拟预测
    mock_preds = ds.X[:, 0] * 2.0
    recon = builder.reconstruct_panel(mock_preds, ds.date_indices, ds.symbol_indices)

    assert recon.shape == panel.shape
    assert recon.flags.f_contiguous
    # 校验回填位置的值与 mock_preds 一致
    for i in range(len(mock_preds)):
        t = ds.date_indices[i]
        s = ds.symbol_indices[i]
        assert abs(recon[t, s] - mock_preds[i]) < 1e-9


# ------------------------------------------------------------------------------
# 4. 预测模型族 (Models) 单元测试
# ------------------------------------------------------------------------------
def test_models_fit_and_predict():
    """验证 Equal Weight, Rolling ICIR, Ridge, LightGBM 的训练与预测行为。"""
    rng = np.random.default_rng(42)
    M, K = 120, 4
    X = rng.normal(0.0, 1.0, size=(M, K))
    # 构造 y 与第 0 个特征强正相关，第 1 个特征中等正相关，其余为噪音
    y = 0.8 * X[:, 0] + 0.4 * X[:, 1] + rng.normal(0.0, 0.2, size=M)
    date_indices = np.repeat(np.arange(12), 10)

    # 1. Equal Weight
    ew = create_model("equal_weight").fit(X)
    pred_ew = ew.predict(X)
    assert len(pred_ew) == M
    assert np.all(np.isfinite(pred_ew))

    # 2. Rolling ICIR
    icir = create_model("rolling_icir").fit(X, y, date_indices=date_indices)
    pred_icir = icir.predict(X)
    assert len(pred_icir) == M
    # 第 0 与第 1 个特征的权重必须显著大于第 2 与第 3 个特征
    assert icir.weights_[0] > icir.weights_[2]
    assert icir.weights_[1] > icir.weights_[3]

    # 3. Ridge
    ridge = create_model("ridge").fit(X, y)
    pred_ridge = ridge.predict(X)
    assert len(pred_ridge) == M
    assert ridge.coef_[0] > ridge.coef_[2]

    # 4. LightGBM
    lgb_cfg = LightGBMConfig(n_estimators=50, max_depth=3, min_child_samples=5)
    lgbm = LightGBMModel.from_config(lgb_cfg, feature_names=[f"f{i}" for i in range(K)])
    lgbm.fit(
        X[:100],
        y[:100],
        X_val=X[100:],
        y_val=y[100:],
    )
    pred_lgb = lgbm.predict(X[100:])
    assert len(pred_lgb) == 20
    assert np.all(np.isfinite(pred_lgb))

    imp = lgbm.get_feature_importances()
    assert "f0" in imp
    # 强信号特征的增益应最高
    assert imp["f0"] >= imp["f2"]


# ------------------------------------------------------------------------------
# 5. 端到端 Walk-Forward 流水线与优势验收测试
# ------------------------------------------------------------------------------
def test_walk_forward_pipeline_acceptance(synthetic_ml_panel, tmp_path: Path):
    """P5 核心验收：全流程串通测试、无未来泄漏、LightGBM 表现验证与 Parquet 导出。"""
    panel, factor_matrices, factor_signs = synthetic_ml_panel

    # 配置 2018 到 2020 年的预测
    cfg = MLConfig(
        target_label="y_5",
        walk_forward=WalkForwardConfig(
            start_predict_year=2018,
            end_predict_year=2020,
            train_window="expanding",
            min_train_years=2,
            purge_window=5,
            validation_size_days=60,
        ),
        lightgbm=LightGBMConfig(
            max_depth=3,
            num_leaves=8,
            min_child_samples=10,
            n_estimators=100,
            early_stopping_rounds=15,
            learning_rate=0.05,
        ),
        models=("equal_weight", "rolling_icir", "ridge", "lightgbm"),
    )

    pipeline = WalkForwardPipeline(
        panel=panel,
        config=cfg,
        factor_matrices=factor_matrices,
        factor_signs=factor_signs,
    )

    result = pipeline.run(strict_min_years=False)

    assert isinstance(result.metrics, dict)
    assert "equal_weight" in result.metrics
    assert "rolling_icir" in result.metrics
    assert "ridge" in result.metrics
    assert "lightgbm" in result.metrics

    ew_ic = result.metrics["equal_weight"]["ic_mean"]
    lgb_ic = result.metrics["lightgbm"]["ic_mean"]
    ridge_ic = result.metrics["ridge"]["ic_mean"]

    # 验证模型预测 RankIC 均为正且具备显著有效性
    assert ew_ic > 0.05
    assert ridge_ic > 0.05
    assert lgb_ic > 0.05

    # 验证 LightGBM 在非线性交互数据上的学习能力：RankIC 优于等权基线
    assert lgb_ic >= ew_ic, f"LightGBM IC ({lgb_ic:.4f}) 应优于等权基线 ({ew_ic:.4f})"

    # 验证输出 pred_panel.parquet
    out_parquet = tmp_path / "pred_panel.parquet"
    result.to_parquet(out_parquet)
    assert out_parquet.exists()

    df = pl.read_parquet(out_parquet)
    assert "trading_date" in df.columns
    assert "symbol" in df.columns
    assert "y_5" in df.columns
    assert "pred_equal_weight" in df.columns
    assert "pred_rolling_icir" in df.columns
    assert "pred_ridge" in df.columns
    assert "pred_lightgbm" in df.columns

    # 验证摘要 Markdown 渲染
    md = result.summary_table()
    assert "lightgbm" in md
    assert "equal_weight" in md


def test_calc_rank_ic():
    """验证 RankIC 辅助计算函数的边界与数学正确性。"""
    T, N = 5, 10
    pred = np.zeros((T, N))
    target = np.zeros((T, N))
    mask = np.ones((T, N), dtype=bool)

    # 完美正相关
    for t in range(T):
        pred[t, :] = np.arange(N)
        target[t, :] = np.arange(N)

    stats = _calc_rank_ic(pred, target, mask, min_names=5)
    assert abs(stats["ic_mean"] - 1.0) < 1e-9
    assert abs(stats["ic_win_rate"] - 1.0) < 1e-9
    assert stats["valid_days"] == T


def test_ml_pipeline_enforces_min_purge_from_label_horizon_p0_05(synthetic_ml_panel):
    """验证 P0-05: 当配置 purge_window 小于 target_label 预测周期 h 时，自动提升至 >= h。"""
    panel, factor_matrices, factor_signs = synthetic_ml_panel
    cfg = MLConfig(
        target_label="y_5",
        walk_forward=WalkForwardConfig(
            start_predict_year=2018,
            end_predict_year=2019,
            train_window="expanding",
            min_train_years=2,
            purge_window=1,  # 故意设为 1 < 5
            validation_size_days=60,
        ),
        models=("equal_weight",),
    )
    pipeline = WalkForwardPipeline(
        panel=panel,
        config=cfg,
        factor_matrices=factor_matrices,
        factor_signs=factor_signs,
    )
    res_p1 = pipeline.run(strict_min_years=False)

    cfg_p5 = MLConfig(
        target_label="y_5",
        walk_forward=WalkForwardConfig(
            start_predict_year=2018,
            end_predict_year=2019,
            train_window="expanding",
            min_train_years=2,
            purge_window=5,
            validation_size_days=60,
        ),
        models=("equal_weight",),
    )
    res_p5 = WalkForwardPipeline(
        panel=panel,
        config=cfg_p5,
        factor_matrices=factor_matrices,
        factor_signs=factor_signs,
    ).run(strict_min_years=False)

    assert len(res_p1.fold_metrics) == 2
    assert res_p1.fold_metrics[0]["n_train"] == res_p5.fold_metrics[0]["n_train"]
    assert res_p1.fold_metrics[1]["n_train"] == res_p5.fold_metrics[1]["n_train"]


def test_ridge_validation_set_and_date_blocked_alpha_selection():
    """验证 P1-06: RidgeModel 优先使用隔离验证集 (X_val, y_val) 及按日期分块 CV 寻优 alpha。"""
    from factorlib.ml.models.linear import RidgeModel

    rng = np.random.default_rng(7)
    n_train, n_val, K = 80, 60, 8
    # 构造仅第 0 列略相关、其余特征高度共线噪声的数据；强正则化应在隔离验证集上胜出
    X_train = rng.normal(0.0, 1.0, size=(n_train, K))
    y_train = 0.2 * X_train[:, 0] + rng.normal(0.0, 1.5, size=n_train)
    X_val = rng.normal(0.0, 1.0, size=(n_val, K))
    y_val = 0.2 * X_val[:, 0] + rng.normal(0.0, 1.5, size=n_val)

    alphas = [1e-4, 1.0, 1e3]
    model = RidgeModel(alphas=alphas).fit(X_train, y_train, X_val=X_val, y_val=y_val)
    # 验证集 MSE 最优的 alpha 必须恰好与手动遍历 alphas 结果一致
    mses = []
    from sklearn.linear_model import Ridge

    for a in alphas:
        r = Ridge(alpha=float(a), fit_intercept=True).fit(X_train, y_train)
        mses.append(float(np.mean((r.predict(X_val) - y_val) ** 2)))
    assert model.best_alpha_ == float(alphas[int(np.argmin(mses))])

    # 未传验证集但传入 date_indices 时，按时间日期分块 CV 正常工作且输出有限预测
    date_indices = np.repeat(np.arange(10), n_train // 10)
    m_blk = RidgeModel(alphas=alphas).fit(X_train, y_train, date_indices=date_indices)
    assert m_blk.best_alpha_ in alphas
    assert np.all(np.isfinite(m_blk.predict(X_val)))


def test_lightgbm_lambdarank_float_label_discretization():
    """验证 P1-06: LightGBMModel(objective='lambdarank') 自动将连续浮点收益按截面离散为整型相关性等级。"""
    rng = np.random.default_rng(11)
    n_days, n_assets, K = 12, 10, 4
    X = rng.normal(0.0, 1.0, size=(n_days * n_assets, K))
    y = 0.6 * X[:, 0] - 0.3 * X[:, 1] + rng.normal(0.0, 0.1, size=n_days * n_assets)
    groups = np.full(n_days, n_assets, dtype=np.int32)

    X_tr, y_tr, g_tr = X[: 8 * n_assets], y[: 8 * n_assets], groups[:8]
    X_va, y_va, g_va = X[8 * n_assets :], y[8 * n_assets :], groups[8:]

    ranker = LightGBMModel(
        objective="lambdarank",
        metric="rmse",
        n_estimators=20,
        max_depth=3,
        num_leaves=7,
        min_child_samples=5,
        early_stopping_rounds=5,
    )
    ranker.fit(X_tr, y_tr, X_val=X_va, y_val=y_va, groups=g_tr, groups_val=g_va)
    preds = ranker.predict(X_va)
    assert len(preds) == len(y_va)
    assert np.all(np.isfinite(preds))


def test_train_target_gaps_do_not_scale_features(synthetic_ml_panel) -> None:
    panel, factors, signs = synthetic_ml_panel
    factors["factor_1"][0, :2] = np.inf
    factors["factor_2"][0, 0] = -np.inf
    changed = panel.labels["y_5"].copy()
    changed[0, 1:3] = [np.nan, np.inf]
    original = MLDatasetBuilder(panel, factors, signs, rank_gauss_target=True)
    builder = MLDatasetBuilder(panel, factors, signs, target_matrix=changed, rank_gauss_target=True)
    for name in original.features:
        np.testing.assert_array_equal(original.features[name], builder.features[name])
    rows = np.array([0])
    supervised = builder.build_slice(rows)
    prediction = builder.build_slice(rows, require_target=False)
    np.testing.assert_array_equal(supervised.symbol_indices, np.arange(3, panel.N))
    np.testing.assert_array_equal(prediction.symbol_indices, np.arange(1, panel.N))
    assert np.isfinite(supervised.y).all()
    assert np.isfinite(prediction.X).all()
    assert prediction.X[0, 0] == 0
    assert np.isnan(builder.features["factor_noise"][0, 0])
    np.testing.assert_array_equal(prediction.X, original.build_slice(rows, require_target=False).X)


def test_walk_forward_predicts_entire_unlabeled_fold(synthetic_ml_panel) -> None:
    from dataclasses import replace

    panel, factors, signs = synthetic_ml_panel
    cfg = MLConfig(
        target_label="y_5",
        walk_forward=WalkForwardConfig(
            start_predict_year=2020,
            end_predict_year=2020,
            train_window="expanding",
            min_train_years=2,
            purge_window=6,
            validation_size_days=60,
        ),
        models=("equal_weight", "ridge"),
    )
    target = panel.labels["y_5"].copy()
    target[-60:] = np.nan
    changed = replace(panel, labels={"y_5": target})
    original = WalkForwardPipeline(panel, cfg, factors, signs).run(strict_min_years=False)
    result = WalkForwardPipeline(changed, cfg, factors, signs).run(strict_min_years=False)
    for model in cfg.models:
        np.testing.assert_array_equal(original.predictions[model], result.predictions[model])
        assert np.isfinite(result.predictions[model][-60:]).all()
        assert result.metrics[model]["valid_days"] == 0
        assert np.isnan(result.fold_metrics[0]["models"][model])


@pytest.mark.parametrize("field", ["train_indices", "val_indices", "test_indices"])
@pytest.mark.parametrize(
    "indices",
    [
        np.array([2, 0, 1], dtype=np.uint64),
        np.array([0, 1, 1]),
        np.array([-1, 0, 1]),
        np.array([[0, 1]]),
    ],
    ids=["shuffled", "duplicate", "negative", "matrix"],
)
def test_fold_rejects_invalid_time_indices(field: str, indices: np.ndarray) -> None:
    from dataclasses import replace

    train, val, test = np.arange(9).reshape(3, 3)
    empty = np.empty(0, dtype=np.int64)
    fold = WalkForwardFold(0, 2020, train, val, test, train, val, test, empty, empty)
    with pytest.raises(ValueError, match=field):
        replace(fold, **{field: indices})


@pytest.mark.parametrize("require_target", [True, False])
def test_readonly_ml_slice_chunk_parity(
    synthetic_ml_panel: tuple[Panel, dict[str, np.ndarray], dict[str, int]], require_target: bool
) -> None:
    panel, factors, signs = synthetic_ml_panel
    target = panel.labels["y_5"].copy()
    target[::4, 1] = np.nan
    target[7] = np.nan
    for matrix in factors.values():
        matrix.setflags(write=False)
    before = {name: matrix.copy() for name, matrix in factors.items()}
    rows = np.arange(73)
    baseline = {}
    for size in (1, 7, 64):
        builder = MLDatasetBuilder(panel, factors, signs, target_matrix=target, chunk_days=size)
        full = builder.build_slice(rows, require_target=require_target)
        assert full.X.dtype == np.float32
        assert builder.last_slice_bytes == full.nbytes
        chunks = list(builder.iter_slice_chunks(rows, require_target=require_target))
        assert len(chunks) == (len(rows) + size - 1) // size
        for key in ("X", "y", "date_indices", "symbol_indices", "groups"):
            values = getattr(full, key)
            expected = baseline.setdefault(key, values)
            joined = np.concatenate([getattr(chunk, key) for chunk in chunks])
            for actual in (values, joined):
                np.testing.assert_array_equal(actual, expected, strict=True)
                assert actual.tobytes() == expected.tobytes()
    for name, matrix in factors.items():
        assert not matrix.flags.writeable
        np.testing.assert_array_equal(matrix, before[name])


@pytest.fixture
def streaming_pipeline(
    synthetic_ml_panel: tuple[Panel, dict[str, np.ndarray], dict[str, int]],
) -> WalkForwardPipeline:
    panel, factors, signs = synthetic_ml_panel
    config = MLConfig(
        walk_forward=WalkForwardConfig(
            start_predict_year=2020,
            end_predict_year=2020,
            min_train_years=2,
            purge_window=6,
            validation_size_days=60,
        ),
        lightgbm=LightGBMConfig(
            seed=17, n_estimators=12, early_stopping_rounds=4, min_child_samples=10
        ),
        models=("equal_weight", "ridge", "lightgbm"),
    )
    return WalkForwardPipeline(panel, config, factors, signs)


def test_ml_seed_chunk_and_memory_parity(streaming_pipeline: WalkForwardPipeline) -> None:
    baseline = {}
    n_symbols = len(streaming_pipeline.panel.symbols)
    row_bytes = 3 * np.dtype(np.float32).itemsize + 3 * np.dtype(np.int64).itemsize
    day_bytes = n_symbols * row_bytes + np.dtype(np.int32).itemsize
    for size in (5, 5, 64):
        result = streaming_pipeline.run(strict_min_years=False, chunk_days=size)
        for model in ("equal_weight", "ridge", "lightgbm"):
            pred = result.predictions[model]
            assert np.isfinite(pred[-60:]).all()
            assert pred.tobytes() == baseline.setdefault(model, pred.tobytes())
        stats = result.memory_stats
        assert stats["feature_dtype"] == "float32"
        assert stats["chunk_days"] == size
        (fold,) = result.fold_metrics
        assert 0 < fold["peak_rss_mb"] <= stats["peak_rss_mb"]
        assert fold["train_val_bytes"] == (fold["n_train"] + fold["n_val"]) // n_symbols * day_bytes
        assert fold["test_chunk_peak_bytes"] == min(size, 60) * day_bytes
        assert (
            stats["peak_slice_bytes"]
            == fold["peak_slice_bytes"]
            == max(fold["train_val_bytes"], fold["test_chunk_peak_bytes"])
        )


def test_ml_budget_precedes_slice_allocation(
    streaming_pipeline: WalkForwardPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_slice(*args: object, **kwargs: object) -> None:
        pytest.fail("预算检查前不应构造稠密切片")

    monkeypatch.setattr(MLDatasetBuilder, "build_slice", unexpected_slice)
    with pytest.raises(MemoryError, match="超过内存预算"):
        streaming_pipeline.run(strict_min_years=False, memory_budget_mb=1e-6)


def test_sparse_prediction_parquet_alignment(
    streaming_pipeline: WalkForwardPipeline, tmp_path: Path
) -> None:
    result = streaming_pipeline.run(strict_min_years=False)
    mask = np.zeros_like(result.mask)
    mask[::9, 2::4] = True
    mask[-1, [0, 7]] = True
    result.mask = mask
    result.target_matrix = result.target_matrix.copy()
    result.target_matrix[-1, 7] = np.nan
    path = tmp_path / "sparse.parquet"
    result.to_parquet(path)
    frame = pl.read_parquet(path)
    days, symbols = np.nonzero(mask)
    assert frame["trading_date"].to_list() == result.dates[days].astype(str).tolist()
    assert frame["symbol"].to_list() == np.asarray(result.symbols)[symbols].tolist()
    np.testing.assert_array_equal(frame["y_5"].to_numpy(), result.target_matrix[mask])
    for model, matrix in result.predictions.items():
        np.testing.assert_array_equal(frame[f"pred_{model}"].to_numpy(), matrix[mask])
