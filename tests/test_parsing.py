from __future__ import annotations

from pathlib import Path

import pytest

from featurecorr.data import ash_to_class, parse_filename

VALID_NAME = "synthetic-0001-cell4-OutputAsh_13.491-sample.csv"


def test_parse_filename_extracts_sample_metadata() -> None:
    metadata = parse_filename(Path(VALID_NAME))

    assert metadata == {
        "sample_id": Path(VALID_NAME).stem,
        "operating_instance": "synthetic-0001",
        "cell": "cell4",
        "output_ash": 13.491,
        "ash_class": 13,
    }


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.0, 1),
        (0.5, 1),
        (9.499, 9),
        (9.5, 10),
        (13.491, 13),
        (17.5, 18),
        (100.0, 100),
    ],
)
def test_ash_to_class_boundary_behavior(value: float, expected: int) -> None:
    assert ash_to_class(value) == expected


@pytest.mark.parametrize("value", [-0.001, 100.001, float("nan"), float("inf")])
def test_ash_to_class_rejects_invalid_values(value: float) -> None:
    with pytest.raises(ValueError, match="ash"):
        ash_to_class(value)


@pytest.mark.parametrize(
    "name",
    [
        VALID_NAME.replace("OutputAsh_13.491-", ""),
        VALID_NAME.replace("OutputAsh_13.491", "OutputAsh_not-a-number"),
        VALID_NAME.replace("cell4", "cell9"),
        VALID_NAME.replace("OutputAsh_13.491", "OutputAsh_101.000"),
    ],
)
def test_parse_filename_rejects_malformed_or_invalid_names(name: str) -> None:
    with pytest.raises(ValueError):
        parse_filename(Path(name))
