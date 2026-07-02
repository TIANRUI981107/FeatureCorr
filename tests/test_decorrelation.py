from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from featurecorr.correlation import nmi_matrix
from featurecorr.decorrelation import (
    decorrelate_condition,
    decorrelate_frame,
    select_random_same_size,
)


def _decorrelate(frame: pd.DataFrame, features: list[str]) -> dict:
    return decorrelate_frame(
        frame=frame,
        features=features,
        pearson_tau=0.8,
        spearman_tau=0.8,
        nmi_percentile=80,
        scope="full",
        outer_fold=1,
        split_kind="outer",
    )


def test_nmi_matrix_is_symmetric_bounded_and_deterministic() -> None:
    frame = pd.DataFrame(
        {
            "a": [0, 1, 2, 3, 4, 5, 6, 7],
            "b": [0, 1, 2, 3, 4, 5, 6, 7],
            "c": [1, 0, 1, 0, 1, 0, 1, 0],
        }
    )

    first = nmi_matrix(frame, max_bins=4)
    second = nmi_matrix(frame, max_bins=4)

    pd.testing.assert_frame_equal(first, second)
    np.testing.assert_allclose(first, first.T)
    np.testing.assert_allclose(np.diag(first), 1.0)
    assert first.to_numpy().min() >= 0.0
    assert first.to_numpy().max() <= 1.0


def test_decorrelation_is_deterministic_and_ties_break_by_feature_name() -> None:
    frame = pd.DataFrame(
        {
            "z_feature": np.arange(12, dtype=float),
            "a_feature": np.arange(12, dtype=float),
        }
    )

    first = _decorrelate(frame, ["z_feature", "a_feature"])
    second = _decorrelate(frame, ["z_feature", "a_feature"])

    assert first == second
    assert first["selected_features"] == ["a_feature"]
    assert first["removed_features"] == ["z_feature"]


def test_decorrelation_condition_uses_only_supplied_training_fold(
    synthetic_dataset: pd.DataFrame,
) -> None:
    features = ["color__GRAY_Mean", "color__R_STD", "texture__Contrast_Mean"]
    train_idx = synthetic_dataset.index[:24].to_numpy()
    held_out_idx = synthetic_dataset.index[24:].to_numpy()

    first = decorrelate_condition(
        data=synthetic_dataset,
        train_idx=train_idx,
        features=features,
        tau=0.8,
        nmi_percentile=80,
        scope="full",
        outer_fold=1,
        split_kind="outer",
    )

    changed_held_out = synthetic_dataset.copy()
    changed_held_out.loc[held_out_idx, features] = np.random.default_rng(99).normal(
        size=(len(held_out_idx), len(features))
    )
    second = decorrelate_condition(
        data=changed_held_out,
        train_idx=train_idx,
        features=features,
        tau=0.8,
        nmi_percentile=80,
        scope="full",
        outer_fold=1,
        split_kind="outer",
    )

    assert first == second


def test_random_same_size_selection_is_deterministic_and_records_seed() -> None:
    pool = [f"feature_{index:02d}" for index in range(20)]

    first = select_random_same_size(pool=pool, size=7, seed=20260601)
    second = select_random_same_size(pool=list(reversed(pool)), size=7, seed=20260601)
    different = select_random_same_size(pool=pool, size=7, seed=20260602)

    assert first == second
    assert first["seed"] == 20260601
    assert first["pool_size"] == 20
    assert first["selected_count"] == 7
    assert first["selected_features"] == sorted(first["selected_features"])
    assert len(set(first["selected_features"])) == 7
    assert set(first["selected_features"]) <= set(pool)
    assert different["selected_features"] != first["selected_features"]


@pytest.mark.parametrize("size", [-1, 21])
def test_random_same_size_selection_rejects_invalid_size(size: int) -> None:
    with pytest.raises(ValueError, match="size|pool"):
        select_random_same_size(pool=["a", "b"], size=size, seed=1)
