"""Pure data-contract helpers for the experiment."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

DEFAULT_META_COLUMNS = ["sample_id", "operating_instance", "cell", "output_ash", "ash_class"]


def ash_to_class(value: float) -> int:
    """Map continuous output ash to the nearest integer interval class."""

    if not math.isfinite(value) or value < 0 or value > 100:
        raise ValueError(f"output ash must be finite and within [0, 100]: {value}")
    if value <= 0.5:
        return 1
    return int(math.floor(value + 0.5))


def parse_filename(path: Path) -> dict[str, Any]:
    """Parse the experiment's authoritative label and sampling identifiers."""

    name = path.name
    ash_match = re.search(r"OutputAsh_([0-9]+(?:\.[0-9]+)?)", name)
    cell_match = re.search(r"-(cell[1-4])-", name)
    parts = name.split("-")
    if ash_match is None or cell_match is None or len(parts) < 2:
        raise ValueError(f"cannot parse output ash, operating instance, and cell from {name}")
    output_ash = float(ash_match.group(1))
    return {
        "sample_id": path.stem,
        "operating_instance": "-".join(parts[:2]),
        "cell": cell_match.group(1),
        "output_ash": output_ash,
        "ash_class": ash_to_class(output_ash),
    }


def validate_feature_file_alignment(files_by_group: dict[str, Iterable[Path]]) -> list[str]:
    """Validate one-to-one filename alignment across feature groups."""

    if not files_by_group:
        raise ValueError("no feature groups were provided")
    names_by_group: dict[str, list[str]] = {}
    for group, paths in files_by_group.items():
        names = [Path(path).name for path in paths]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"duplicate filenames in {group}: {duplicates}")
        names_by_group[group] = names
    reference_group = next(iter(names_by_group))
    reference = set(names_by_group[reference_group])
    for group, names in names_by_group.items():
        current = set(names)
        if current != reference:
            raise ValueError(
                f"{group} filename alignment failed: "
                f"missing={sorted(reference - current)}, extra={sorted(current - reference)}"
            )
    return sorted(reference)


def _config_contract(config: dict[str, Any]) -> tuple[list[str], dict[str, int], dict[str, Any]]:
    data = config["data"]
    if "feature_groups" in data:
        group_counts = {group: int(spec["expected_count"]) for group, spec in data["feature_groups"].items()}
        metadata = list(data.get("metadata_fields", DEFAULT_META_COLUMNS))
    else:
        group_counts = {group: int(spec["expected_features"]) for group, spec in data["static_groups"].items()}
        group_counts["velocity"] = len(data["velocity"]["features"])
        group_counts["stability"] = len(data["stability"]["features"])
        metadata = DEFAULT_META_COLUMNS
    return metadata, group_counts, data


def validate_dataset(data: pd.DataFrame, config: dict[str, Any]) -> None:
    """Validate an aggregated sequence-level experiment matrix."""

    metadata, group_counts, contract = _config_contract(config)
    missing_metadata = sorted(set(metadata) - set(data.columns))
    if missing_metadata or data[metadata].isna().any().any():
        raise ValueError(f"missing or null metadata: {missing_metadata}")
    if data["sample_id"].duplicated().any():
        raise ValueError("duplicate sample identifiers")
    expected_samples = int(contract["expected_samples"])
    if len(data) != expected_samples:
        raise ValueError(f"sample count {len(data)}, expected {expected_samples}")
    expected_instances = int(contract["expected_operating_instances"])
    if data["operating_instance"].nunique() != expected_instances:
        raise ValueError(f"operating-instance count does not equal {expected_instances}")
    expected_cells = int(contract["expected_cells_per_instance"])
    if not (data.groupby("operating_instance")["cell"].nunique() == expected_cells).all():
        raise ValueError(f"every operating instance must contain {expected_cells} cells")
    features = [column for column in data.columns if column not in metadata]
    observed_counts = {group: sum(column.startswith(f"{group}__") for column in features) for group in group_counts}
    if observed_counts != group_counts:
        raise ValueError(f"feature counts {observed_counts}, expected {group_counts}")
    numeric = data[features + ["output_ash"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("features and output ash must contain only finite values; NaN/Inf detected")
    expected_classes = data["output_ash"].map(ash_to_class).astype(int)
    if not expected_classes.equals(data["ash_class"].astype(int)):
        raise ValueError("ash_class values do not match output ash")
    expected_counts = config.get("classes", {}).get("expected_counts")
    if expected_counts is not None:
        observed_counts = data["ash_class"].value_counts().sort_index().to_dict()
        normalized_expected = {int(label): int(count) for label, count in expected_counts.items()}
        if observed_counts != normalized_expected:
            raise ValueError(f"class counts {observed_counts}, expected {normalized_expected}")
