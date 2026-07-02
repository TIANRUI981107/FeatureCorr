"""Experiment-only verification for immutable runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .run import RunContext, record_stage
from .stages import FULL_RUN_STAGES, load_pipeline


class VerificationError(RuntimeError):
    """Raised when an experiment run fails completeness or integrity checks."""


CANONICAL_FIGURE_STEMS = [
    "fig01_intra_property_composite",
    "fig02_inter_group_composite",
    "fig03_category_ash",
    "fig04_property_ash_composite",
    "fig05_intra_classification",
    "fig06_full_feature_deltas",
    "fig07_threshold_sensitivity",
    "fig08_classifier_effects",
    "fig09_ash_interval_distribution",
    "fig10_grouped_cv_design",
]


def verify_run(repo_root: Path, context: RunContext, config: ExperimentConfig) -> dict[str, Any]:
    """Verify experiment artifacts without depending on manuscript files."""

    issues: list[str] = []
    pipeline = load_pipeline(repo_root, context, config)

    def require(path: Path) -> None:
        if not path.exists():
            issues.append(f"missing required artifact: {path.relative_to(context.root)}")

    for stage in FULL_RUN_STAGES:
        if context.manifest.get("stages", {}).get(stage, {}).get("status") != "complete":
            issues.append(f"stage is not complete: {stage}")

    required = [
        context.path("data") / "data.csv",
        context.path("splits") / "outer_grouped_5fold.csv",
        context.path("splits") / "inner_grouped_3fold.csv",
        context.path("raw") / "correlation_matrices" / "pearson_matrix.csv",
        context.path("raw") / "correlation_matrices" / "spearman_matrix.csv",
        context.path("raw") / "correlation_matrices" / "nmi_matrix.csv",
        context.path("raw") / "decorrelation" / "decorrelation_manifest.csv",
        context.path("raw") / "classification" / "classification_fold_metrics.csv",
        context.path("raw") / "classification" / "classification_predictions.csv",
        context.path("processed") / "correlation" / "feature_ash_associations.csv",
        context.path("processed") / "classification" / "classification_metric_fold_collapsed_summary.csv",
        context.path("figures") / "results_figure_audit.json",
    ]
    for path in required:
        require(path)

    data_path = context.path("data") / "data.csv"
    if data_path.exists():
        try:
            data = pd.read_csv(data_path)
            pipeline.validate_data(data)
        except Exception as exc:
            issues.append(f"data validation failed: {exc}")
            data = None
    else:
        data = None

    if data is not None:
        outer_path = context.path("splits") / "outer_grouped_5fold.csv"
        inner_path = context.path("splits") / "inner_grouped_3fold.csv"
        for split_path, fold_columns, expected_roles in [
            (outer_path, ["outer_fold"], {"train", "test"}),
            (inner_path, ["outer_fold", "inner_fold"], {"train", "validation"}),
        ]:
            if not split_path.exists():
                continue
            splits = pd.read_csv(split_path)
            if set(splits["role"]) != expected_roles:
                issues.append(f"{split_path.name} has unexpected roles")
            joined = splits.merge(
                data[["sample_id", "operating_instance"]],
                on="sample_id",
                how="left",
                validate="many_to_one",
            )
            if joined["operating_instance"].isna().any():
                issues.append(f"{split_path.name} contains unknown sample identifiers")
            for keys, part in joined.groupby(fold_columns):
                roles_by_group = part.groupby("operating_instance")["role"].nunique()
                if (roles_by_group > 1).any():
                    issues.append(f"{split_path.name} leaks operating instances in fold {keys}")

    for method in config.values["correlation"]["methods"]:
        matrix_path = context.path("raw") / "correlation_matrices" / f"{method}_matrix.csv"
        if matrix_path.exists():
            matrix = pd.read_csv(matrix_path, index_col=0)
            expected_size = int(config.values["data"]["expected_features"]) + 1
            if matrix.shape != (expected_size, expected_size):
                issues.append(f"{method} matrix has shape {matrix.shape}, expected ({expected_size}, {expected_size})")
            elif not np.isfinite(matrix.to_numpy(dtype=float)).all():
                issues.append(f"{method} matrix contains non-finite values")

    figure_dir = context.path("figures")
    expected_figure_artifacts = {
        f"{stem}.{suffix}" for stem in CANONICAL_FIGURE_STEMS for suffix in ["png", "pdf", "svg"]
    } | {f"{stem}_source.csv" for stem in CANONICAL_FIGURE_STEMS}
    observed_figure_artifacts = {path.name for path in figure_dir.glob("fig[0-9][0-9]_*") if path.is_file()}
    if observed_figure_artifacts != expected_figure_artifacts:
        missing = sorted(expected_figure_artifacts - observed_figure_artifacts)
        extra = sorted(observed_figure_artifacts - expected_figure_artifacts)
        if missing:
            issues.append(f"missing canonical numbered figure artifacts: {missing}")
        if extra:
            issues.append(f"obsolete or unexpected numbered figure artifacts: {extra}")

    for stem in CANONICAL_FIGURE_STEMS:
        svg_path = figure_dir / f"{stem}.svg"
        if not svg_path.exists():
            continue
        svg_text = svg_path.read_text(errors="ignore")
        if "<text" not in svg_text:
            issues.append(f"{stem}.svg does not preserve editable text")
        if "<image" in svg_text:
            issues.append(f"{stem}.svg contains embedded raster images")

    audit_path = figure_dir / "results_figure_audit.json"
    audit: list[dict[str, Any]] = []
    if audit_path.exists():
        with audit_path.open() as handle:
            audit = json.load(handle)
        if [entry.get("stem") for entry in audit] != CANONICAL_FIGURE_STEMS:
            issues.append("results figure audit does not contain the ten canonical stems in order")
        audit_by_stem = {str(entry.get("stem")): entry for entry in audit}
        if (
            audit_by_stem.get("fig09_ash_interval_distribution", {}).get("plot_type")
            != "solid_exploded_ash_interval_pie"
        ):
            issues.append("Fig. 9 audit does not identify the solid exploded pie plot")
        if (
            audit_by_stem.get("fig10_grouped_cv_design", {}).get("plot_type")
            != "grouped_nested_cross_validation_design_matrix"
        ):
            issues.append("Fig. 10 audit does not identify the grouped nested CV matrix")

    if data is not None:
        fig9_path = figure_dir / "fig09_ash_interval_distribution_source.csv"
        if fig9_path.exists():
            fig9 = pd.read_csv(fig9_path)
            required_columns = {
                "ash_class",
                "interval_label",
                "n_samples",
                "percentage",
                "plot_order",
                "explode",
                "color",
            }
            if not required_columns <= set(fig9.columns):
                issues.append("Fig. 9 source is missing required columns")
            else:
                if {"sample_id", "operating_instance"} & set(fig9.columns):
                    issues.append("Fig. 9 source exposes sample identifiers or raw group identifiers")
                expected_fig9 = pipeline.ash_interval_distribution_source(data)
                checked_fig9 = fig9.merge(
                    expected_fig9,
                    on="ash_class",
                    how="outer",
                    suffixes=("", "_expected"),
                    indicator=True,
                    validate="one_to_one",
                )
                if not (checked_fig9["_merge"] == "both").all():
                    issues.append("Fig. 9 source classes do not match output-ash classes")
                else:
                    for column in ["interval_label", "plot_order", "explode", "color"]:
                        if not (checked_fig9[column] == checked_fig9[f"{column}_expected"]).all():
                            issues.append(f"Fig. 9 source {column} does not match the expected ash-interval encoding")
                            break
                    for column in ["n_samples", "percentage"]:
                        if not np.allclose(checked_fig9[column], checked_fig9[f"{column}_expected"]):
                            issues.append(f"Fig. 9 source {column} does not trace output-ash class counts")
                            break
                if not np.isclose(fig9["percentage"].sum(), 100.0):
                    issues.append("Fig. 9 source percentages do not sum to 100")

        fig10_path = figure_dir / "fig10_grouped_cv_design_source.csv"
        if fig10_path.exists():
            fig10 = pd.read_csv(fig10_path)
            required_columns = {"panel", "outer_fold", "inner_fold", "group_label", "role", "n_samples", "group_order"}
            if not required_columns <= set(fig10.columns):
                issues.append("Fig. 10 source is missing required columns")
            else:
                if {"sample_id", "operating_instance"} & set(fig10.columns):
                    issues.append("Fig. 10 source exposes sample identifiers or raw group identifiers")
                if not fig10["group_label"].astype(str).str.fullmatch(r"G[0-9]{2}").all():
                    issues.append("Fig. 10 source does not use anonymized group labels")
                outer_path = context.path("splits") / "outer_grouped_5fold.csv"
                inner_path = context.path("splits") / "inner_grouped_3fold.csv"
                if outer_path.exists() and inner_path.exists():
                    outer = pd.read_csv(outer_path)
                    inner = pd.read_csv(inner_path)
                    expected_fig10 = pipeline.grouped_cv_design_source(data, outer, inner, representative_outer_fold=1)
                    compare_columns = [
                        "panel",
                        "outer_fold",
                        "inner_fold",
                        "group_label",
                        "role",
                        "n_samples",
                        "group_order",
                    ]
                    observed = fig10[compare_columns].copy()
                    expected = expected_fig10[compare_columns].copy()
                    observed["inner_fold"] = observed["inner_fold"].fillna(-1).astype(int)
                    expected["inner_fold"] = expected["inner_fold"].fillna(-1).astype(int)
                    observed = observed.sort_values(compare_columns).reset_index(drop=True)
                    expected = expected.sort_values(compare_columns).reset_index(drop=True)
                    if not observed.equals(expected):
                        issues.append("Fig. 10 source does not trace grouped outer and inner split artifacts")
                    outer_roles = set(fig10[fig10["panel"] == "outer"]["role"])
                    inner_roles = set(fig10[fig10["panel"] == "inner"]["role"])
                    if outer_roles != {"train", "test"}:
                        issues.append("Fig. 10 outer panel does not contain exactly train/test roles")
                    if not {"train", "validation", "outer_test"} <= inner_roles:
                        issues.append("Fig. 10 inner panel does not include train, validation, and outer-test roles")

    report = {
        "status": "pass" if not issues else "fail",
        "issues": issues,
        "run_id": context.root.name,
        "configuration_sha256": config.sha256,
    }
    report_path = context.path("logs") / "verification_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    context.manifest["status"] = "complete" if not issues else "failed-verification"
    record_stage(
        context,
        "verify",
        report["status"],
        report=str(report_path.relative_to(context.root)),
        issues=len(issues),
    )
    if issues:
        raise VerificationError("verification failed:\n" + "\n".join(f"- {issue}" for issue in issues))
    return report
