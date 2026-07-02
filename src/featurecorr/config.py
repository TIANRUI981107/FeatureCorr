"""Experiment configuration loading and validation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when an experiment configuration is invalid."""


@dataclass(frozen=True)
class ExperimentConfig:
    """Normalized experiment configuration and its source path."""

    source: Path
    values: dict[str, Any]
    normalized_json: str
    sha256: str


def _require(mapping: dict[str, Any], key: str, label: str) -> Any:
    if key not in mapping:
        raise ConfigError(f"{label} is missing required key {key!r}")
    return mapping[key]


def validate_config(values: dict[str, Any]) -> None:
    """Validate experiment-defining values before any stage runs."""

    for section in ["project", "data", "validation", "correlation", "decorrelation", "classification"]:
        section_value = _require(values, section, "configuration")
        if not isinstance(section_value, dict):
            raise ConfigError(f"configuration section {section!r} must be a mapping")

    data = values["data"]
    random_seed = _require(values["project"], "random_seed", "project")
    if not isinstance(random_seed, int):
        raise ConfigError("project.random_seed must be an integer")
    expected = [
        "expected_samples",
        "expected_operating_instances",
        "expected_cells_per_instance",
        "expected_images_per_sample",
        "expected_features",
    ]
    for key in expected:
        value = _require(data, key, "data")
        if not isinstance(value, int) or value <= 0:
            raise ConfigError(f"data.{key} must be a positive integer")
    if data["expected_samples"] != data["expected_operating_instances"] * data["expected_cells_per_instance"]:
        raise ConfigError("data sample count must equal operating-instance count multiplied by cell count")

    group_counts = {
        name: int(spec["expected_features"]) for name, spec in _require(data, "static_groups", "data").items()
    }
    group_counts["velocity"] = len(_require(data["velocity"], "features", "data.velocity"))
    group_counts["stability"] = len(_require(data["stability"], "features", "data.stability"))
    if sum(group_counts.values()) != data["expected_features"]:
        raise ConfigError(f"configured feature counts do not sum to data.expected_features: {group_counts}")

    validation = values["validation"]
    for key in ["outer_folds", "inner_folds"]:
        value = _require(validation, key, "validation")
        if not isinstance(value, int) or value < 2:
            raise ConfigError(f"validation.{key} must be an integer >= 2")

    decorrelation = values["decorrelation"]
    primary = float(_require(decorrelation, "primary_threshold", "decorrelation"))
    grid = _require(decorrelation, "threshold_grid", "decorrelation")
    if not 0 < primary < 1 or not isinstance(grid, list) or not grid:
        raise ConfigError("decorrelation thresholds must be a non-empty list of values in (0, 1)")
    if any(not 0 < float(value) < 1 for value in grid):
        raise ConfigError("every decorrelation threshold must be in (0, 1)")

    classification = values["classification"]
    repeats = _require(classification, "random_subset_repeats", "classification")
    if not isinstance(repeats, int) or repeats <= 0:
        raise ConfigError("classification.random_subset_repeats must be a positive integer")
    tuning_jobs = _require(classification, "tuning_jobs", "classification")
    if not isinstance(tuning_jobs, int) or tuning_jobs == 0:
        raise ConfigError("classification.tuning_jobs must be a non-zero integer")
    metrics = set(_require(classification, "reported_metrics", "classification"))
    selection_metric = _require(classification, "selection_metric", "classification")
    allowed_metrics = {"accuracy", "macro_p", "macro_r", "macro_f1", "adjacent_accuracy"}
    if not metrics <= allowed_metrics or selection_metric not in allowed_metrics:
        raise ConfigError("classification contains an unsupported metric")
    models = _require(classification, "models", "classification")
    model_settings = classification.get("model_settings")
    if model_settings is not None:
        if set(model_settings) != set(models):
            raise ConfigError("classification.model_settings must define every configured model exactly once")
        for name, settings in model_settings.items():
            if not isinstance(settings.get("scale"), bool):
                raise ConfigError(f"classification.model_settings.{name}.scale must be boolean")
            if not isinstance(settings.get("fixed"), dict) or not isinstance(settings.get("grid"), dict):
                raise ConfigError(f"classification.model_settings.{name} fixed and grid values must be mappings")
            if any(not isinstance(values, list) or not values for values in settings["grid"].values()):
                raise ConfigError(f"classification.model_settings.{name} grid values must be non-empty lists")
    classes = values.get("classes")
    if classes is not None:
        labels = [int(value) for value in _require(classes, "labels", "classes")]
        counts = {int(label): int(count) for label, count in _require(classes, "expected_counts", "classes").items()}
        if set(labels) != set(counts) or sum(counts.values()) != data["expected_samples"]:
            raise ConfigError("classes labels and expected counts must match the expected sample count")


def load_config(path: str | Path) -> ExperimentConfig:
    """Load, validate, normalize, and hash a YAML experiment configuration."""

    source = Path(path).resolve()
    if not source.exists():
        raise ConfigError(f"configuration file does not exist: {source}")
    with source.open(encoding="utf-8") as handle:
        values = yaml.safe_load(handle)
    if not isinstance(values, dict):
        raise ConfigError("configuration root must be a mapping")
    validate_config(values)
    normalized = json.dumps(values, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return ExperimentConfig(
        source=source,
        values=values,
        normalized_json=normalized,
        sha256=hashlib.sha256(normalized.encode()).hexdigest(),
    )
