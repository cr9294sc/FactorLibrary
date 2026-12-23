"""事前信息边界与特征覆盖。"""

import numpy as np
import pytest
from factorlib.core.preprocess import (
    build_ex_ante_mask,
    loss_mask,
    metric_mask,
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
    assert selected.sum() == 3 and base.all()


@pytest.mark.parametrize("threshold", [-0.1, 1.1, np.nan])
def test_invalid_coverage(threshold: float) -> None:
    mask = np.ones((2, 3), dtype=bool)
    with pytest.raises(ValueError, match="min_feature_coverage"):
        build_ex_ante_mask(mask, np.ones(mask.shape), min_feature_coverage=threshold)


def test_reject_broadcast_and_empty_features() -> None:
    mask = np.ones((2, 3), dtype=bool)
    for features in (np.ones((2, 1)), np.empty((2, 3, 0)), []):
        with pytest.raises(ValueError):
            build_ex_ante_mask(mask, features)
    with pytest.raises(ValueError):
        metric_mask(mask, np.ones((1, 3)))
    with pytest.raises(ValueError):
        universe_mask(mask, listed_mask=np.ones((2, 3)))
