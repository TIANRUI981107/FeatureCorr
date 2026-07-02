from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
import yaml

from featurecorr.config import ExperimentConfig, validate_config
from featurecorr.run import create_run
from featurecorr.stages import FULL_RUN_STAGES, run_stage
from featurecorr.verification import verify_run


def synthetic_experiment_config_values(synthetic_feature_tree: dict) -> dict:
    source = synthetic_feature_tree["config"]
    return {
        "project": {"name": "synthetic-integration", "random_seed": 20260601},
        "data": {
            "directory": str(synthetic_feature_tree["root"]),
            "derived_matrix": "data.csv",
            "expected_samples": source["data"]["expected_samples"],
            "expected_operating_instances": source["data"]["expected_operating_instances"],
            "expected_cells_per_instance": source["data"]["expected_cells_per_instance"],
            "expected_images_per_sample": source["data"]["expected_images_per_sample"],
            "expected_features": sum(group["expected_count"] for group in source["data"]["feature_groups"].values()),
            "static_groups": {
                group: {
                    "folder": source["data"]["feature_groups"][group]["folder"],
                    "expected_features": source["data"]["feature_groups"][group]["expected_count"],
                }
                for group in ["color", "texture", "morph"]
            },
            "velocity": {
                "folder": source["data"]["feature_groups"]["velocity"]["folder"],
                "features": source["data"]["feature_groups"]["velocity"]["features"],
            },
            "stability": {
                "folder": source["data"]["feature_groups"]["stability"]["folder"],
                "features": source["data"]["feature_groups"]["stability"]["features"],
            },
        },
        "validation": {"group_column": "operating_instance", "outer_folds": 2, "inner_folds": 2},
        "classes": {
            "labels": list(source["classes"]["expected_counts"]),
            "expected_counts": source["classes"]["expected_counts"],
        },
        "correlation": {"methods": ["pearson", "spearman", "nmi"], "nmi_max_bins": 4},
        "decorrelation": {
            "primary_threshold": 0.8,
            "threshold_grid": [0.8],
            "nmi_percentile_matches_threshold": True,
        },
        "classification": {
            "models": ["MLR"],
            "selection_metric": "macro_f1",
            "reported_metrics": ["accuracy", "macro_p", "macro_r", "macro_f1", "adjacent_accuracy"],
            "random_subset_repeats": 1,
            "tuning_jobs": 1,
            "model_settings": {
                "MLR": {
                    "scale": True,
                    "fixed": {
                        "penalty": "l2",
                        "solver": "lbfgs",
                        "class_weight": "balanced",
                        "max_iter": 200,
                    },
                    "grid": {"C": [1.0]},
                }
            },
        },
    }


def test_complete_synthetic_pipeline_is_run_scoped_and_verifiable(
    synthetic_feature_tree: dict,
    tmp_path: Path,
) -> None:
    config_values = synthetic_experiment_config_values(synthetic_feature_tree)
    validate_config(config_values)
    normalized = json.dumps(config_values, sort_keys=True, separators=(",", ":"))
    config = ExperimentConfig(
        source=tmp_path / "synthetic.yaml",
        values=config_values,
        normalized_json=normalized,
        sha256=hashlib.sha256(normalized.encode()).hexdigest(),
    )
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    context = create_run(
        config=config,
        repo_root=repo_root,
        data_dir=synthetic_feature_tree["root"],
        runs_dir=tmp_path / "runs",
        run_id="synthetic-complete",
    )

    for stage in FULL_RUN_STAGES:
        run_stage(repo_root, context, config, stage)
    report = verify_run(repo_root, context, config)

    assert report["status"] == "pass"
    assert context.manifest["status"] == "complete"
    assert (context.path("data") / "data.csv").exists()
    assert (context.path("raw") / "classification" / "classification_predictions.csv").exists()
    assert (context.path("figures") / "results_figure_audit.json").exists()
    with pytest.raises(ValueError, match="immutable"):
        run_stage(repo_root, context, config, "build-data")


def test_cli_run_and_staged_cli_produce_equivalent_synthetic_outputs(
    synthetic_feature_tree: dict,
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    config_path = tmp_path / "synthetic.yaml"
    config_path.write_text(yaml.safe_dump(synthetic_experiment_config_values(synthetic_feature_tree)), encoding="utf-8")
    suffix = uuid.uuid4().hex[:12]
    cli_run_id = f"synthetic-cli-{suffix}"
    staged_run_id = f"synthetic-staged-{suffix}"
    env = {**os.environ, "PYTHONPATH": str(repo_root / "src")}

    try:
        subprocess.run(
            [sys.executable, "-m", "featurecorr.cli", "run", "--config", str(config_path), "--run-id", cli_run_id],
            cwd=repo_root,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [sys.executable, "-m", "featurecorr.cli", "init", "--config", str(config_path), "--run-id", staged_run_id],
            cwd=repo_root,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        for stage in [
            "build-data",
            "make-splits",
            "correlate",
            "process-correlation",
            "decorrelate",
            "classify",
            "summarize",
            "plot",
        ]:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "featurecorr.cli",
                    "stage",
                    stage,
                    "--config",
                    str(config_path),
                    "--run-id",
                    staged_run_id,
                ],
                cwd=repo_root,
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "featurecorr.cli",
                "verify",
                "--config",
                str(config_path),
                "--run-id",
                staged_run_id,
            ],
            cwd=repo_root,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )

        cli_root = repo_root / "runs" / cli_run_id
        staged_root = repo_root / "runs" / staged_run_id
        cli_csvs = sorted(path.relative_to(cli_root) for path in cli_root.rglob("*.csv"))
        staged_csvs = sorted(path.relative_to(staged_root) for path in staged_root.rglob("*.csv"))
        assert cli_csvs == staged_csvs
        for relative_path in cli_csvs:
            assert (cli_root / relative_path).read_bytes() == (staged_root / relative_path).read_bytes()
    finally:
        shutil.rmtree(repo_root / "runs" / cli_run_id, ignore_errors=True)
        shutil.rmtree(repo_root / "runs" / staged_run_id, ignore_errors=True)
