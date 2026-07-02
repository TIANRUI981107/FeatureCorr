from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from featurecorr.data import validate_dataset, validate_feature_file_alignment


def test_synthetic_fixture_contains_all_five_aligned_feature_groups(
    synthetic_feature_tree: dict,
) -> None:
    files_by_group = synthetic_feature_tree["files_by_group"]

    assert set(files_by_group) == {
        "color",
        "texture",
        "morph",
        "velocity",
        "stability",
    }
    assert {len(paths) for paths in files_by_group.values()} == {32}
    assert len({path.name for path in files_by_group["color"]}) == 32
    assert all(
        str(path).startswith(str(synthetic_feature_tree["root"])) for paths in files_by_group.values() for path in paths
    )


def test_validate_feature_file_alignment_accepts_aligned_groups(
    synthetic_feature_tree: dict,
) -> None:
    names = validate_feature_file_alignment(synthetic_feature_tree["files_by_group"])

    assert names == sorted(path.name for path in synthetic_feature_tree["files_by_group"]["color"])


def test_validate_feature_file_alignment_reports_missing_and_extra(
    synthetic_feature_tree: dict,
) -> None:
    files_by_group = copy.deepcopy(synthetic_feature_tree["files_by_group"])
    files_by_group["texture"] = files_by_group["texture"][1:]
    extra = Path(synthetic_feature_tree["root"]) / "S1_textureFeatures" / "extra.csv"
    extra.touch()
    files_by_group["texture"].append(extra)

    with pytest.raises(ValueError, match=r"texture.*missing=.*extra="):
        validate_feature_file_alignment(files_by_group)


def test_validate_feature_file_alignment_rejects_duplicate_names(
    synthetic_feature_tree: dict,
) -> None:
    files_by_group = copy.deepcopy(synthetic_feature_tree["files_by_group"])
    files_by_group["morph"].append(files_by_group["morph"][0])

    with pytest.raises(ValueError, match=r"duplicate.*morph|morph.*duplicate"):
        validate_feature_file_alignment(files_by_group)


def test_validate_dataset_accepts_complete_finite_fixture(
    synthetic_dataset: pd.DataFrame,
    synthetic_config: dict,
) -> None:
    validate_dataset(synthetic_dataset, synthetic_config)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("duplicate_sample", "duplicate"),
        ("missing_metadata", "metadata"),
        ("nonfinite", "finite|NaN|Inf"),
        ("wrong_sample_count", "sample"),
        ("missing_feature", "feature"),
        ("extra_feature", "feature"),
        ("wrong_ash_class", "ash_class|class"),
        ("wrong_class_count", "class"),
        ("wrong_cell_count", "cell"),
    ],
)
def test_validate_dataset_rejects_invalid_experiment_matrix(
    synthetic_dataset: pd.DataFrame,
    synthetic_config: dict,
    mutation: str,
    message: str,
) -> None:
    frame = synthetic_dataset.copy()
    if mutation == "duplicate_sample":
        frame.loc[1, "sample_id"] = frame.loc[0, "sample_id"]
    elif mutation == "missing_metadata":
        frame.loc[0, "operating_instance"] = None
    elif mutation == "nonfinite":
        frame.loc[0, "color__GRAY_Mean"] = np.inf
    elif mutation == "wrong_sample_count":
        frame = frame.iloc[:-1].copy()
    elif mutation == "missing_feature":
        frame = frame.drop(columns="texture__Energy_STD")
    elif mutation == "extra_feature":
        frame["color__unexpected"] = 0.0
    elif mutation == "wrong_ash_class":
        frame.loc[0, "ash_class"] = 99
    elif mutation == "wrong_class_count":
        frame.loc[0, ["output_ash", "ash_class"]] = [10.6, 11]
    elif mutation == "wrong_cell_count":
        frame.loc[0, "cell"] = "cell2"
    else:
        raise AssertionError(f"Unhandled mutation {mutation}")

    with pytest.raises(ValueError, match=message):
        validate_dataset(frame, synthetic_config)
