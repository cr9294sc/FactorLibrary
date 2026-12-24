"""事前信息边界与特征覆盖。"""

from collections.abc import Callable
from typing import Any, TypedDict

import numpy as np
import pytest
from factorlib.core.ops_ref import (
    ref_causal_rolling_zscore_f64,
    ref_cs_mad_winsorize_f64,
    ref_cs_rank_gauss_f64,
    ref_cs_zscore_f64,
)
from factorlib.core.preprocess import (
    PREPROCESS_F32_ATOL,
    PREPROCESS_F32_RTOL,
    PREPROCESS_OPS_REF_ATOL,
    CausalRollingZScore,
    build_ex_ante_mask,
    causal_rolling_zscore,
    cs_mad_winsorize,
    cs_rank_gauss,
    cs_zscore_transform,
    loss_mask,
    metric_mask,
    preprocess_feature_matrix,
    resolve_preprocessing_steps,
    signal_mask,
    universe_mask,
)


def test_masks_separate_selection_supervision_and_observation() -> None:
    base = np.ones((1, 6), dtype=bool)
    traded = np.array([[True, True, True, True, False, True]])
    listed = np.array([[True, True, True, True, True, False]])
    pool = universe_mask(base, trading_mask=traded, listed_mask=listed)
    np.testing.assert_array_equal(pool, [[True, True, True, True, False, False]])
    features = np.ones((1, 6, 2))
    features[0, 1, 0] = np.inf
    features[0, 2] = [-np.inf, np.nan]
    selected = build_ex_ante_mask(base, features, trading_mask=traded, listed_mask=listed)
    np.testing.assert_array_equal(selected, [[True, True, False, True, False, False]])
    np.testing.assert_array_equal(signal_mask(pool, list(features.transpose(2, 0, 1))), selected)
    np.testing.assert_array_equal(
        signal_mask(pool, features, min_feature_coverage=1),
        [[True, False, False, True, False, False]],
    )
    target = np.array([[np.nan, 1, 2, -np.inf, 3, 4]])
    np.testing.assert_array_equal(
        loss_mask(selected, target), [[False, True, False, False, False, False]]
    )
    np.testing.assert_array_equal(metric_mask(selected, -target), loss_mask(selected, target))
    assert selected.sum() == 3
    assert base.all()


@pytest.mark.parametrize("threshold", [-0.1, 1.1, np.nan])
def test_invalid_coverage(threshold: float) -> None:
    mask = np.ones((2, 3), dtype=bool)
    with pytest.raises(ValueError, match="min_feature_coverage"):
        build_ex_ante_mask(mask, np.ones(mask.shape), min_feature_coverage=threshold)


def test_reject_broadcast_and_empty_features() -> None:
    mask = np.ones((2, 3), dtype=bool)
    for features in (np.ones((2, 1)), np.empty((2, 3, 0)), []):
        with pytest.raises(ValueError, match="特征与基础池形状"):
            build_ex_ante_mask(mask, features)
    with pytest.raises(ValueError, match="布尔数组"):
        metric_mask(mask, np.ones((1, 3)))
    with pytest.raises(ValueError, match="布尔数组"):
        universe_mask(mask, listed_mask=np.ones((2, 3)))


@pytest.fixture
def readonly_panel() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(310)
    mat = np.asfortranarray(rng.normal(size=(31, 15)))
    mat[rng.random(mat.shape) < 0.22] = np.nan
    mask = rng.random(mat.shape) > 0.15
    mat[:, 0] = 7.0
    mat[0] = np.nan
    mat[1] = 3.0
    mat[2] = np.nan
    mat[2, 0] = 6.0
    mat[3, :6] = [1.0, 1.0, 2.0, np.inf, -np.inf, 50.0]
    mask[:4] = True
    mask[4] = False
    mat.setflags(write=False)
    mask.setflags(write=False)
    return mat, mask


@pytest.mark.parametrize(
    ("transform", "reference", "options"),
    [
        (cs_mad_winsorize, ref_cs_mad_winsorize_f64, {"n_mad": 1.5}),
        (cs_zscore_transform, ref_cs_zscore_f64, {"ddof": 1, "clip": 1.25}),
        (cs_rank_gauss, ref_cs_rank_gauss_f64, {"eps": 0.15, "clip": 1.0}),
        (causal_rolling_zscore, ref_causal_rolling_zscore_f64, {"window": 8, "min_periods": 3}),
        (
            causal_rolling_zscore,
            ref_causal_rolling_zscore_f64,
            {"window": 60, "min_periods": 2, "ddof": 1, "clip": 0.9},
        ),
    ],
)
def test_t13_float32_reference_and_chunk_bits(
    readonly_panel: tuple[np.ndarray, np.ndarray],
    transform: Callable[..., np.ndarray],
    reference: Callable[..., np.ndarray],
    options: dict[str, Any],
) -> None:
    mat, mask = readonly_panel
    original = mat.copy(), mask.copy()
    expected = reference(mat, mask, **options)
    whole = transform(mat, mask, **options)
    assert whole.dtype == np.float32
    assert not np.shares_memory(whole, mat)
    np.testing.assert_allclose(whole, expected, atol=PREPROCESS_F32_ATOL, rtol=PREPROCESS_F32_RTOL)
    precise = transform(mat, mask, dtype=np.float64, **options)
    assert precise.dtype == np.float64
    np.testing.assert_allclose(precise, expected, atol=PREPROCESS_OPS_REF_ATOL, rtol=0)
    for size in (1, 3, 7, 13):
        blocked = transform(mat, mask, chunk_days=size, **options)
        assert blocked.tobytes() == whole.tobytes()
        if transform is causal_rolling_zscore:
            stream = CausalRollingZScore(**options)
            streamed = np.concatenate(
                [
                    stream.update(mat[i : i + size], mask[i : i + size])
                    for i in range(0, len(mat), size)
                ]
            )
            assert streamed.tobytes() == whole.tobytes()
    np.testing.assert_array_equal(mat, original[0])
    np.testing.assert_array_equal(mask, original[1])
    assert not mat.flags.writeable
    assert not mask.flags.writeable


def test_cross_section_degenerate_ties_and_clipping() -> None:
    mat = np.array(
        [
            [np.nan, np.inf, -np.inf, np.nan, np.nan],
            [4, np.nan, np.inf, -np.inf, np.nan],
            [4, 4, 4, 4, 4],
            [1, 1, 1, 2, 100],
            [-1, 0, 0, 1, 100],
        ]
    )
    mad = cs_mad_winsorize(mat, n_mad=1)
    z = cs_zscore_transform(mat)
    ranks = cs_rank_gauss(mat)
    for result in (mad, z, ranks):
        assert np.isnan(result[0]).all()
        assert np.isnan(result[1, 1:]).all()
    assert mad[1, 0] == 4
    assert np.isnan(z[1]).all()
    assert ranks[1, 0] == 0
    assert cs_zscore_transform(mat, min_names=1, ddof=1)[1, 0] == 0
    assert np.isnan(cs_rank_gauss(mat, min_names=2)[1]).all()
    assert (z[2] == 0).all()
    assert (ranks[2] == 0).all()
    np.testing.assert_array_equal(mad[2:4], mat[2:4])
    assert mad[4, -1] == pytest.approx(1.4826)
    assert ranks[3, 0] == ranks[3, 1] == ranks[3, 2] == pytest.approx(-0.52440051)
    assert cs_rank_gauss(mat, eps=0.25)[4, -1] == pytest.approx(0.67448975)
    assert cs_rank_gauss(mat, clip=0.4)[4, -1] == pytest.approx(0.4)
    assert cs_zscore_transform(mat, clip=0.5)[4, -1] == 0.5


def test_rolling_missing_days_expire_and_stream_reset() -> None:
    mat = np.array([[1, 2], [2, 2], [np.inf, 2], [4, 2], [-np.inf, 2], [6, 2], [7, 2]])
    mask = np.ones(mat.shape, dtype=bool)
    mask[3, 0] = False
    stream = CausalRollingZScore(window=3, min_periods=2)
    first = stream.update(mat[:3], mask[:3])
    assert stream.update(mat[3:3]).shape == (0, 2)
    with pytest.raises(ValueError, match="列数必须一致"):
        stream.update(mat[3:, :1])
    result = np.vstack([first, stream.update(mat[3:], mask[3:])])
    np.testing.assert_array_equal(result[:, 0], [np.nan, 1, np.nan, np.nan, np.nan, np.nan, 1])
    np.testing.assert_array_equal(result[:, 1], [np.nan, 0, 0, 0, 0, 0, 0])
    stream.reset()
    np.testing.assert_array_equal(stream.update(mat[:2, :1]), first[:2, :1])
    single = causal_rolling_zscore(mat, window=1, min_periods=1, ddof=1)
    assert (single[np.isfinite(mat)] == 0).all()
    assert np.isnan(single[~np.isfinite(mat)]).all()


def test_large_offset_survives_float64_statistics_and_pipeline() -> None:
    rng = np.random.default_rng(19)
    mat = 1e6 + rng.normal(scale=0.001, size=(29, 9))
    mat.setflags(write=False)
    rolling = causal_rolling_zscore(mat, window=40, min_periods=4)
    expected = ref_causal_rolling_zscore_f64(mat, window=40, min_periods=4)
    np.testing.assert_allclose(
        rolling, expected, atol=PREPROCESS_F32_ATOL, rtol=PREPROCESS_F32_RTOL
    )
    assert (
        rolling.tobytes()
        == causal_rolling_zscore(mat, window=40, min_periods=4, chunk_days=1).tobytes()
    )
    assert np.isnan(rolling[:3]).all()
    assert np.nanstd(rolling) > 0.5
    actual, _ = preprocess_feature_matrix(mat, steps=("mad_winsorize", "cs_zscore"), chunk_days=3)
    expected = ref_cs_zscore_f64(ref_cs_mad_winsorize_f64(mat))
    np.testing.assert_allclose(actual, expected, atol=PREPROCESS_F32_ATOL, rtol=PREPROCESS_F32_RTOL)
    assert np.all(actual.std(axis=1) > 0.99)
    near_constant = 1e6 + np.arange(6).reshape(2, 3) * 1e-8
    assert (cs_zscore_transform(near_constant) == 0).all()
    assert (causal_rolling_zscore(near_constant, min_periods=1) == 0).all()


@pytest.mark.parametrize("source", ["raw", "panel_field", "unknown"])
def test_reject_unverified_source(source: str) -> None:
    mat = np.array([[-1.0, 0.0, 1.0]])
    with pytest.raises(ValueError, match="feature_source"):
        preprocess_feature_matrix(mat, pre_standardized=True, feature_source=source)
    reason = "pre_standardized" if source == "raw" else "completed_transforms"
    with pytest.raises(ValueError, match=reason):
        preprocess_feature_matrix(
            mat,
            pre_standardized=True,
            feature_source=source,
            completed_transforms=("cs_zscore",) if source == "raw" else ("typo",),
        )


@pytest.mark.parametrize(
    "mat",
    [
        [[1000.0, 1001.0, 1002.0]],
        [[-100.0, 0.0, 100.0]],
        [[-1e-5, 0.0, 1e-5]],
        [[np.nan, np.inf, -np.inf]],
    ],
)
def test_reject_false_standardization_claim(mat: list[list[float]]) -> None:
    with pytest.raises(ValueError, match="pre_standardized"):
        preprocess_feature_matrix(np.array(mat), pre_standardized=True, feature_source="anon400")
    with pytest.raises(ValueError, match="pre_standardized"):
        preprocess_feature_matrix(
            np.array(mat),
            pre_standardized=True,
            feature_source="external",
            completed_transforms=("rank_gauss",),
        )


@pytest.mark.parametrize("source", ["barra_exposure", "anon400", "postprocessed_factor"])
def test_only_verified_steps_are_skipped(source: str) -> None:
    mat = np.array([[-1.0, 0.0, 1.0, 1e8, np.inf], [1.0, -1.0, 0.0, 1e9, -np.inf]])
    mask = np.ones_like(mat, dtype=bool)
    mask[:, 3] = False
    mat.setflags(write=False)
    mask.setflags(write=False)
    before = mat.copy()
    result, meta = preprocess_feature_matrix(
        mat, mask, pre_standardized=True, feature_source=source
    )
    assert meta == {
        "applied_steps": ("rank_gauss",),
        "skipped_steps": ("mad_winsorize",),
        "feature_source": source,
        "pre_standardized_verified": True,
    }
    np.testing.assert_array_equal(result, cs_rank_gauss(mat, mask))
    copied, meta = preprocess_feature_matrix(
        mat,
        mask,
        steps=("mad_winsorize", "cs_zscore"),
        pre_standardized=True,
        feature_source=source,
        dtype=np.float64,
    )
    assert meta["applied_steps"] == ()
    assert meta["skipped_steps"] == ("mad_winsorize", "cs_zscore")
    assert copied.dtype == np.float64
    assert not np.shares_memory(copied, mat)
    np.testing.assert_array_equal(copied, np.where(mask & np.isfinite(mat), mat, np.nan))
    np.testing.assert_array_equal(mat, before)
    assert not mat.flags.writeable
    assert not mask.flags.writeable


def test_explicit_completion_and_causal_step(readonly_panel: tuple[np.ndarray, np.ndarray]) -> None:
    mat, mask = readonly_panel
    steps = ("mad_winsorize", "rank_gauss", "causal_ts_zscore")
    assert (
        resolve_preprocessing_steps(mat, mask, requested_steps=steps, feature_source="anon400")
        == steps
    )
    options: dict[str, Any] = {
        "steps": steps,
        "feature_source": "external",
        "pre_standardized": True,
        "completed_transforms": ("mad_winsorize", "cs_zscore"),
        "causal_ts_window": 8,
        "causal_ts_min_periods": 3,
    }
    whole, meta = preprocess_feature_matrix(mat, mask, **options)
    assert meta["applied_steps"] == steps[1:]
    expected = ref_causal_rolling_zscore_f64(
        ref_cs_rank_gauss_f64(mat, mask, min_names=3), window=8, min_periods=3, clip=None
    )
    np.testing.assert_allclose(whole, expected, atol=PREPROCESS_F32_ATOL, rtol=PREPROCESS_F32_RTOL)
    for size in (1, 3, 7, 13):
        blocked, _ = preprocess_feature_matrix(mat, mask, chunk_days=size, **options)
        assert blocked.tobytes() == whole.tobytes()


@pytest.mark.parametrize(
    ("transform", "options"),
    [
        (cs_mad_winsorize, {"n_mad": 0}),
        (cs_mad_winsorize, {"min_names": 0}),
        (cs_zscore_transform, {"ddof": 2}),
        (cs_zscore_transform, {"clip": np.nan}),
        (cs_rank_gauss, {"eps": 0}),
        (cs_rank_gauss, {"eps": 0.5}),
        (cs_rank_gauss, {"clip": -1}),
        (causal_rolling_zscore, {"window": 0}),
        (causal_rolling_zscore, {"min_periods": 0}),
        (causal_rolling_zscore, {"min_periods": 21}),
        (causal_rolling_zscore, {"ddof": -1}),
        (causal_rolling_zscore, {"clip": 0}),
        (cs_rank_gauss, {"chunk_days": 0}),
        (cs_rank_gauss, {"dtype": np.float16}),
        (preprocess_feature_matrix, {"steps": ("typo",)}),
        (preprocess_feature_matrix, {"mask": np.ones((1, 2), dtype=bool)}),
        (preprocess_feature_matrix, {"mask": np.ones((2, 2))}),
    ],
)
def test_transform_boundaries(transform: Callable[..., Any], options: dict[str, Any]) -> None:
    key = next(iter(options))
    reason = {"steps": "requested_steps", "mask": "布尔数组"}.get(key, key)
    with pytest.raises(ValueError, match=reason):
        transform(np.ones((2, 2)), **options)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_irregular_stream_with_strided_float32_input(dtype: type[np.floating]) -> None:
    rng = np.random.default_rng(1331)
    mat = (1e6 + rng.normal(size=(63, 20))).astype(np.float32)[:, ::2]
    mat[10, 2] = np.inf
    mat[12, 2] = -np.inf
    mat.setflags(write=False)

    class RollingOptions(TypedDict):
        window: int
        min_periods: int
        ddof: int

    options: RollingOptions = {"window": 17, "min_periods": 5, "ddof": 1}
    stream = CausalRollingZScore(**options, dtype=dtype)
    parts = [stream.update(block) for block in np.split(mat, [1, 4, 5, 19, 21, 47])]
    actual = np.concatenate(parts)
    whole = causal_rolling_zscore(mat, **options, dtype=dtype)
    assert actual.dtype == dtype
    assert actual.tobytes() == whole.tobytes()
    expected = ref_causal_rolling_zscore_f64(mat, **options)
    np.testing.assert_allclose(actual, expected, atol=PREPROCESS_F32_ATOL, rtol=PREPROCESS_F32_RTOL)


@pytest.mark.parametrize("consumer", ["ml", "dl"])
def test_pre_standardized_source_checked_per_feature(consumer: str) -> None:
    from factorlib.core.panel import Panel
    from factorlib.dl.dataset import prepare_dl_panel_data
    from factorlib.ml.dataset import MLDatasetBuilder

    # 两个不同尾值经过重复 MAD 截断会并列，改变后续排名。
    values = np.tile([-0.4, -0.2, -0.1, 0.0, 0.1, 0.2, 0.4, 6.0, 7.0], (8, 1))
    fields = {"size": values, "beta": -values}
    panel = Panel(
        dates=np.array([f"2020-01-{day:02d}" for day in range(1, 9)]),
        symbols=[f"S{i}" for i in range(values.shape[1])],
        fields=fields,
        mask=np.ones_like(values, dtype=bool),
        labels={"y_5": np.zeros_like(values)},
        meta={},
    )

    def transform(sources: dict[str, str]) -> dict[str, np.ndarray]:
        if consumer == "ml":
            return MLDatasetBuilder(
                panel, fields, pre_standardized=True, feature_sources=sources
            ).features
        data = prepare_dl_panel_data(
            panel, feature_names=list(fields), pre_standardized=True, feature_sources=sources
        )
        return {name: data.x_raw_norm[..., i] for i, name in enumerate(data.feature_names)}

    sources = {"size": "barra_exposure", "beta": "anon400"}
    with pytest.raises(ValueError, match="feature_source"):
        transform({**sources, "beta": "raw"})
    actual = transform(sources)
    for name, matrix in fields.items():
        expected, meta = preprocess_feature_matrix(
            matrix, panel.mask, pre_standardized=True, feature_source=sources[name]
        )
        assert meta["skipped_steps"] == ("mad_winsorize",)
        assert meta["applied_steps"] == ("rank_gauss",)
        assert expected[0, -1] != expected[0, -2]
        np.testing.assert_array_equal(actual[name], expected, strict=True)
