from __future__ import annotations

import copy

import pytest

from featurecorr.config import validate_config


def test_validate_config_accepts_and_normalizes_complete_config(
    main_config: dict,
) -> None:
    result = validate_config(main_config)

    assert result is None
    assert main_config["project"]["random_seed"] == 20260601
    assert main_config["validation"]["outer_folds"] == 5
    assert main_config["data"]["expected_features"] == 156


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("missing_section", "decorrelation|required"),
        ("wrong_section_type", "correlation|mapping"),
        ("wrong_seed_type", "seed|integer"),
        ("bad_threshold", "threshold|0.*1"),
        ("bad_split_count", "inner_folds|split"),
        ("incompatible_sample_counts", "sample|operating|cell"),
        ("incompatible_group_count", "velocity|feature"),
        ("bad_tuning_jobs", "tuning_jobs|non-zero"),
        ("unsupported_metric", "metric"),
    ],
)
def test_validate_config_rejects_missing_invalid_or_incompatible_settings(
    main_config: dict,
    mutation: str,
    message: str,
) -> None:
    config = copy.deepcopy(main_config)
    if mutation == "missing_section":
        del config["decorrelation"]
    elif mutation == "wrong_section_type":
        config["correlation"] = []
    elif mutation == "wrong_seed_type":
        config["project"]["random_seed"] = "20260601"
    elif mutation == "bad_threshold":
        config["decorrelation"]["primary_threshold"] = 1.01
    elif mutation == "bad_split_count":
        config["validation"]["inner_folds"] = 1
    elif mutation == "incompatible_sample_counts":
        config["data"]["expected_samples"] = 95
    elif mutation == "incompatible_group_count":
        config["data"]["velocity"]["features"] = config["data"]["velocity"]["features"][:-1]
    elif mutation == "bad_tuning_jobs":
        config["classification"]["tuning_jobs"] = 0
    elif mutation == "unsupported_metric":
        config["classification"]["selection_metric"] = "test_accuracy"
    else:
        raise AssertionError(f"Unhandled mutation {mutation}")

    with pytest.raises(ValueError, match=message):
        validate_config(config)
