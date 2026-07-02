from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

VELOCITY_FEATURES = [
    "Magnitude_Mean",
    "Magnitude_Median",
    "Magnitude_STD",
    "Magnitude_Skewness",
    "Magnitude_Kurtosis",
]

STABILITY_FEATURES = [
    "BurstBubble_Area_Mean",
    "BurstBubble_Area_Median",
    "BurstBubble_Area_STD",
    "BurstBubble_Area_Skew",
    "BurstBubble_Area_Kurtosis",
    "Total_Burst_Bubbles",
]

GROUP_FEATURES = {
    "color": ["GRAY_Mean", "R_STD"],
    "texture": ["Contrast_Mean", "Energy_STD"],
    "morph": ["Area_Mean", "Eccentricity_STD"],
    "velocity": VELOCITY_FEATURES,
    "stability": STABILITY_FEATURES,
}

GROUP_FOLDERS = {
    "color": "S1_colorFeatures",
    "texture": "S1_textureFeatures",
    "morph": "S1_morphologicalFeatures",
    "velocity": "S1_velocityFeatures",
    "stability": "S1_stabilityFeatures",
}

META_COLUMNS = [
    "sample_id",
    "operating_instance",
    "cell",
    "output_ash",
    "ash_class",
]


def sample_filename(instance: int, cell: int, output_ash: float) -> str:
    return f"synthetic-{instance:04d}-cell{cell}-OutputAsh_{output_ash:.3f}-sample.csv"


def synthetic_config_dict() -> dict:
    return {
        "data": {
            "expected_samples": 32,
            "expected_operating_instances": 8,
            "expected_cells_per_instance": 4,
            "expected_images_per_sample": 4,
            "metadata_fields": META_COLUMNS,
            "feature_groups": {
                group: {
                    "folder": GROUP_FOLDERS[group],
                    "expected_count": len(features),
                    "features": features,
                }
                for group, features in GROUP_FEATURES.items()
            },
        },
        "classes": {
            "minimum": 10,
            "maximum": 17,
            "expected_counts": {label: 4 for label in range(10, 18)},
        },
        "validation": {
            "outer_splits": 4,
            "inner_splits": 3,
        },
        "random": {
            "seed": 20260601,
            "subset_repeats": 5,
        },
        "correlation": {
            "nmi_max_bins": 4,
        },
        "decorrelation": {
            "pearson_threshold": 0.8,
            "spearman_threshold": 0.8,
            "nmi_percentile": 80,
            "threshold_grid": [0.5, 0.8, 0.95],
        },
        "models": {
            "selection_metric": "macro_f1",
            "reported_metrics": [
                "accuracy",
                "macro_f1",
                "adjacent_accuracy",
            ],
        },
    }


def main_config_dict() -> dict:
    return {
        "project": {
            "name": "featurecorr-main-experiment",
            "random_seed": 20260601,
        },
        "data": {
            "directory": "data",
            "derived_matrix": "data.csv",
            "expected_samples": 96,
            "expected_operating_instances": 24,
            "expected_cells_per_instance": 4,
            "expected_images_per_sample": 120,
            "expected_features": 156,
            "static_groups": {
                "color": {
                    "folder": "S1_colorFeatures",
                    "expected_features": 50,
                },
                "texture": {
                    "folder": "S1_textureFeatures",
                    "expected_features": 60,
                },
                "morph": {
                    "folder": "S1_morphologicalFeatures",
                    "expected_features": 35,
                },
            },
            "velocity": {
                "folder": "S1_velocityFeatures",
                "features": VELOCITY_FEATURES,
            },
            "stability": {
                "folder": "S1_stabilityFeatures",
                "features": STABILITY_FEATURES,
            },
        },
        "validation": {
            "group_column": "operating_instance",
            "outer_folds": 5,
            "inner_folds": 3,
        },
        "correlation": {
            "methods": ["pearson", "spearman", "nmi"],
            "nmi_max_bins": 8,
        },
        "decorrelation": {
            "primary_threshold": 0.8,
            "threshold_grid": [0.5, 0.8, 0.95],
            "nmi_percentile_matches_threshold": True,
        },
        "classification": {
            "models": ["MLR", "SVM", "RF", "GBDT", "MLP"],
            "selection_metric": "macro_f1",
            "reported_metrics": [
                "accuracy",
                "macro_p",
                "macro_r",
                "macro_f1",
                "adjacent_accuracy",
            ],
            "random_subset_repeats": 5,
            "tuning_jobs": 1,
        },
    }


def synthetic_dataset_frame() -> pd.DataFrame:
    rows = []
    for instance in range(1, 9):
        output_ash = 8.6 + instance
        for cell in range(1, 5):
            filename = sample_filename(instance, cell, output_ash)
            base = instance * 10.0 + cell
            row = {
                "sample_id": Path(filename).stem,
                "operating_instance": f"{instance:04d}-0105",
                "cell": f"cell{cell}",
                "output_ash": output_ash,
                "ash_class": int(np.floor(output_ash + 0.5)),
            }
            for group_index, (group, features) in enumerate(GROUP_FEATURES.items()):
                for feature_index, feature in enumerate(features):
                    row[f"{group}__{feature}"] = base + group_index / 10 + feature_index / 100
            rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture
def synthetic_config() -> dict:
    return deepcopy(synthetic_config_dict())


@pytest.fixture
def main_config() -> dict:
    return deepcopy(main_config_dict())


@pytest.fixture
def synthetic_dataset() -> pd.DataFrame:
    return synthetic_dataset_frame()


@pytest.fixture
def synthetic_feature_tree(tmp_path: Path) -> dict:
    data_root = tmp_path / "private-synthetic-data"
    files_by_group: dict[str, list[Path]] = {group: [] for group in GROUP_FEATURES}

    for group, folder in GROUP_FOLDERS.items():
        (data_root / folder).mkdir(parents=True)

    for instance in range(1, 9):
        output_ash = 8.6 + instance
        for cell in range(1, 5):
            filename = sample_filename(instance, cell, output_ash)
            base = instance * 10.0 + cell
            for group_index, (group, features) in enumerate(GROUP_FEATURES.items()):
                path = data_root / GROUP_FOLDERS[group] / filename
                values = {
                    feature: base + group_index / 10 + feature_index / 100
                    for feature_index, feature in enumerate(features)
                }
                if group in {"color", "texture", "morph"}:
                    frame = pd.DataFrame(
                        {
                            name: [value + image_index / 1000 for image_index in range(4)]
                            for name, value in values.items()
                        }
                    )
                else:
                    frame = pd.DataFrame([values])
                frame.to_csv(path, index=False)
                files_by_group[group].append(path)

    return {
        "root": data_root,
        "files_by_group": files_by_group,
        "config": synthetic_config_dict(),
    }


@pytest.fixture
def run_setup(tmp_path: Path, main_config: dict) -> dict:
    from featurecorr.config import ExperimentConfig

    normalized = json.dumps(main_config, sort_keys=True, separators=(",", ":"))
    config = ExperimentConfig(
        source=tmp_path / "main_experiment.yaml",
        values=main_config,
        normalized_json=normalized,
        sha256=hashlib.sha256(normalized.encode()).hexdigest(),
    )
    repo_root = tmp_path / "repo"
    data_dir = tmp_path / "private-data"
    runs_dir = tmp_path / "runs"
    repo_root.mkdir()
    data_dir.mkdir()
    (data_dir / "input.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    return {
        "config": config,
        "repo_root": repo_root,
        "data_dir": data_dir,
        "runs_dir": runs_dir,
        "run_id": "20260605T120000-configsha",
    }


@pytest.fixture
def existing_run(run_setup: dict):
    from featurecorr.run import create_run

    return create_run(**run_setup)
