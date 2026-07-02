from __future__ import annotations

import pandas as pd

from featurecorr.splits import make_grouped_splits


def _groups_for_role(
    data: pd.DataFrame,
    splits: pd.DataFrame,
    role: str,
) -> set[str]:
    sample_ids = set(splits.loc[splits["role"] == role, "sample_id"])
    return set(data.loc[data["sample_id"].isin(sample_ids), "operating_instance"])


def test_outer_and_inner_splits_never_leak_operating_instances(
    synthetic_dataset: pd.DataFrame,
) -> None:
    outer, inner = make_grouped_splits(
        synthetic_dataset,
        outer_splits=4,
        inner_splits=3,
    )

    assert set(outer.columns) >= {"outer_fold", "sample_id", "role"}
    assert set(inner.columns) >= {"outer_fold", "inner_fold", "sample_id", "role"}
    assert set(outer["role"]) == {"train", "test"}
    assert set(inner["role"]) == {"train", "validation"}

    outer_test = outer.loc[outer["role"] == "test"]
    assert outer_test["sample_id"].value_counts().eq(1).all()
    assert set(outer_test["sample_id"]) == set(synthetic_dataset["sample_id"])

    for outer_fold, outer_part in outer.groupby("outer_fold"):
        outer_train_groups = _groups_for_role(synthetic_dataset, outer_part, "train")
        outer_test_groups = _groups_for_role(synthetic_dataset, outer_part, "test")
        assert outer_train_groups.isdisjoint(outer_test_groups)

        inner_for_outer = inner.loc[inner["outer_fold"] == outer_fold]
        for _, inner_part in inner_for_outer.groupby("inner_fold"):
            inner_train_groups = _groups_for_role(synthetic_dataset, inner_part, "train")
            inner_validation_groups = _groups_for_role(
                synthetic_dataset,
                inner_part,
                "validation",
            )
            assert inner_train_groups.isdisjoint(inner_validation_groups)
            assert inner_train_groups | inner_validation_groups == outer_train_groups
            assert (inner_train_groups | inner_validation_groups).isdisjoint(outer_test_groups)


def test_grouped_split_generation_is_deterministic(
    synthetic_dataset: pd.DataFrame,
) -> None:
    first_outer, first_inner = make_grouped_splits(
        synthetic_dataset,
        outer_splits=4,
        inner_splits=3,
    )
    second_outer, second_inner = make_grouped_splits(
        synthetic_dataset.sample(frac=1.0, random_state=7).reset_index(drop=True),
        outer_splits=4,
        inner_splits=3,
    )

    sort_outer = ["outer_fold", "role", "sample_id"]
    sort_inner = ["outer_fold", "inner_fold", "role", "sample_id"]
    pd.testing.assert_frame_equal(
        first_outer.sort_values(sort_outer).reset_index(drop=True),
        second_outer.sort_values(sort_outer).reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(
        first_inner.sort_values(sort_inner).reset_index(drop=True),
        second_inner.sort_values(sort_inner).reset_index(drop=True),
    )
