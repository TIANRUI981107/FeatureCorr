"""Deterministic grouped outer and inner split generation."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import GroupKFold


def make_grouped_splits(
    data: pd.DataFrame,
    outer_splits: int,
    inner_splits: int,
    group_column: str = "operating_instance",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create deterministic grouped folds independent of input row order."""

    ordered = data.sort_values(["sample_id"]).reset_index(drop=True)
    groups = ordered[group_column].to_numpy()
    outer_rows: list[dict[str, object]] = []
    inner_rows: list[dict[str, object]] = []
    outer_cv = GroupKFold(n_splits=outer_splits)
    for outer_fold, (train_pos, test_pos) in enumerate(outer_cv.split(ordered, ordered["ash_class"], groups), 1):
        train_groups = set(ordered.iloc[train_pos][group_column])
        test_groups = set(ordered.iloc[test_pos][group_column])
        if train_groups & test_groups:
            raise ValueError(f"outer fold {outer_fold} leaks groups")
        for pos in train_pos:
            outer_rows.append({"outer_fold": outer_fold, "sample_id": ordered.iloc[pos]["sample_id"], "role": "train"})
        for pos in test_pos:
            outer_rows.append({"outer_fold": outer_fold, "sample_id": ordered.iloc[pos]["sample_id"], "role": "test"})

        outer_train = ordered.iloc[train_pos].reset_index(drop=True)
        inner_cv = GroupKFold(n_splits=inner_splits)
        for inner_fold, (inner_train, inner_val) in enumerate(
            inner_cv.split(outer_train, outer_train["ash_class"], outer_train[group_column]), 1
        ):
            for role, positions in [("train", inner_train), ("validation", inner_val)]:
                for pos in positions:
                    inner_rows.append(
                        {
                            "outer_fold": outer_fold,
                            "inner_fold": inner_fold,
                            "sample_id": outer_train.iloc[pos]["sample_id"],
                            "role": role,
                        }
                    )
    return pd.DataFrame(outer_rows), pd.DataFrame(inner_rows)
