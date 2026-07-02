from __future__ import annotations

import numpy as np
import pandas as pd

from featurecorr import pipeline


def test_threshold_classification_order_matches_validated_artifacts(monkeypatch) -> None:
    monkeypatch.setattr(pipeline, "THRESHOLD_GRID", [0.05, 0.10, 0.99])
    data = pd.DataFrame(
        {
            "sample_id": ["sample-1"],
            "operating_instance": ["sample"],
            "cell": [1],
            "output_ash": [12.0],
            "ash_class": [12],
            "color__a": [0.0],
            "texture__a": [0.0],
            "morph__a": [0.0],
            "velocity__a": [0.0],
            "stability__a": [0.0],
        }
    )

    threshold_conditions = [
        spec["condition"]
        for spec in pipeline.classification_feature_sets(data)
        if spec["section"] == "threshold_sensitivity"
    ]

    assert threshold_conditions[:6] == [
        "D_all_tau_0.05",
        "D_all_tau_0.05_random_same_size",
        "PCA_D_all_tau_0.05",
        "D_all_tau_0.10",
        "D_all_tau_0.10_random_same_size",
        "PCA_D_all_tau_0.10",
    ]
    assert threshold_conditions[-3:] == [
        "D_intra_tau_0.99",
        "D_intra_tau_0.99_random_same_size",
        "PCA_D_intra_tau_0.99",
    ]


def test_ash_interval_source_is_aggregate_and_ordered(synthetic_dataset: pd.DataFrame) -> None:
    source = pipeline.ash_interval_distribution_source(synthetic_dataset)
    order_probe = pd.DataFrame({"ash_class": [10, 11, 11, 12, 12, 12]})
    order_source = pipeline.ash_interval_distribution_source(order_probe)
    expected_order = (
        synthetic_dataset["ash_class"]
        .astype(int)
        .value_counts()
        .rename_axis("ash_class")
        .reset_index(name="n_samples")
        .sort_values(["n_samples", "ash_class"], ascending=[False, True])["ash_class"]
        .tolist()
    )

    assert order_source["ash_class"].tolist() == [12, 11, 10]
    assert order_source["n_samples"].tolist() == [3, 2, 1]
    assert source["ash_class"].tolist() == expected_order
    assert source["n_samples"].is_monotonic_decreasing
    assert source["n_samples"].sum() == synthetic_dataset.shape[0]
    assert np.isclose(source["percentage"].sum(), 100.0)
    assert {"sample_id", "operating_instance"}.isdisjoint(source.columns)
    assert {"ash_class", "interval_label", "n_samples", "percentage", "plot_order", "explode", "color"} <= set(
        source.columns
    )


def test_cv_design_source_anonymizes_groups_and_preserves_group_roles(synthetic_dataset: pd.DataFrame) -> None:
    from featurecorr.splits import make_grouped_splits

    outer, inner = make_grouped_splits(
        synthetic_dataset,
        outer_splits=2,
        inner_splits=2,
        group_column="operating_instance",
    )

    source = pipeline.grouped_cv_design_source(synthetic_dataset, outer, inner, representative_outer_fold=1)

    assert {"sample_id", "operating_instance"}.isdisjoint(source.columns)
    assert {"panel", "outer_fold", "inner_fold", "group_label", "role", "n_samples"} <= set(source.columns)
    assert source["group_label"].str.fullmatch(r"G[0-9]{2}").all()
    assert set(source[source["panel"] == "outer"]["role"]) == {"train", "test"}
    assert {"train", "validation", "outer_test"} <= set(source[source["panel"] == "inner"]["role"])
