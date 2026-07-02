#!/usr/bin/env python3
"""Scientific experiment implementation used by the staged package."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import warnings
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib").resolve()))

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    normalized_mutual_info_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
DERIVED_DATA_PATH = DATA_DIR / "data.csv"
RESULTS_DIR = ROOT / "results"
LOG_DIR = RESULTS_DIR / "logs"
RAW_DIR = RESULTS_DIR / "raw"
PROCESSED_DIR = RESULTS_DIR / "processed"
TABLE_DIR = RESULTS_DIR / "tables"
FIGURE_DIR = RESULTS_DIR / "figures"
SUPP_DIR = RESULTS_DIR / "supplemental"
RAW_DATA_DIR = RAW_DIR / "data"
SPLIT_DIR = RAW_DIR / "splits"
MATRIX_DIR = RAW_DIR / "correlation_matrices"
DECORR_DIR = RAW_DIR / "decorrelation"
CLASS_RAW_DIR = RAW_DIR / "classification"
CORR_PROCESSED_DIR = PROCESSED_DIR / "correlation"
CLASS_PROCESSED_DIR = PROCESSED_DIR / "classification"

RANDOM_SEED = 20260601
RANDOM_SUBSET_REPEATS = 100
CLASSIFICATION_TUNING_N_JOBS = int(os.environ.get("CLASSIFICATION_TUNING_N_JOBS", "1"))
META_COLUMNS = ["sample_id", "operating_instance", "cell", "output_ash", "ash_class"]
GROUP_ORDER = ["color", "texture", "morph", "velocity", "stability"]
FEATURE_COUNTS = {"color": 50, "texture": 60, "morph": 35, "velocity": 5, "stability": 6}
EXPECTED_IMAGES_PER_SAMPLE = 120
EXPECTED_SAMPLES = 96
EXPECTED_OPERATING_INSTANCES = 24
EXPECTED_CELLS_PER_INSTANCE = 4
EXPECTED_FEATURES = 156
EXPECTED_CLASS_COUNTS = {10: 3, 11: 24, 12: 13, 13: 27, 14: 15, 15: 7, 16: 4, 17: 3}
OUTER_FOLDS = 5
INNER_FOLDS = 3
CLASS_LABELS = list(range(10, 18))
METRICS = ["accuracy", "macro_p", "macro_r", "macro_f1", "adjacent_accuracy"]
PRIMARY_CLASSIFICATION_METRICS = ["accuracy", "macro_f1", "adjacent_accuracy"]
PRIMARY_CLASSIFICATION_METRIC_LABELS = {
    "accuracy": "Accuracy",
    "macro_f1": "Macro-F1",
    "adjacent_accuracy": "Adjacent accuracy",
}
PRIMARY_DECORRELATION_TAU = 0.80
THRESHOLD_GRID = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]
CLASSIFICATION_MODELS = ["MLR", "SVM", "RF", "GBDT", "MLP"]
MODEL_SETTINGS: dict[str, Any] | None = None
METHOD_FAMILY_COLORS = {
    "original": "#4C78A8",
    "decorrelated": "#59A14F",
    "random_same_size": "#BAB0AC",
    "pca": "#F28E2B",
}
METHOD_FAMILY_MARKERS = {"decorrelated": "o", "random_same_size": "s", "pca": "^"}
INTRA_COMPARISON_COLORS = {
    "Decorrelated - Original": "#3C8D59",
    "Random same-size - Original": "#8A8A8A",
}
INTRA_COMPARISON_MARKERS = {"Decorrelated - Original": "o", "Random same-size - Original": "s"}
DECORRELATION_MATRIX_CACHE: dict[tuple[tuple[int, ...], tuple[str, ...]], dict[str, Any]] = {}
CLASSIFICATION_MODEL_COLORS = {
    "MLR": "#4C78A8",
    "SVM": "#F28E2B",
    "RF": "#59A14F",
    "GBDT": "#B07AA1",
    "MLP": "#8C564B",
}
CLASSIFICATION_MODEL_MARKERS = {"MLR": "o", "SVM": "s", "RF": "^", "GBDT": "D", "MLP": "P"}

STATIC_GROUPS = {
    "color": ("S1_colorFeatures", 50),
    "texture": ("S1_textureFeatures", 60),
    "morph": ("S1_morphologicalFeatures", 35),
}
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

COLOR_PROPERTIES = ["GRAY", "R", "G", "B", "H", "S", "V", "L", "a", "b"]
TEXTURE_PROPERTIES = ["Contrast", "Correlation", "Dissimilarity", "Homogeneity", "Energy"]
MORPH_PROPERTIES = ["Area", "MajorAxis", "MinorAxis", "Eccentricity", "Solidity", "Extent", "Perimeter"]
VELOCITY_PROPERTIES = ["Magnitude"]
STABILITY_PROPERTIES = ["BurstBubble_Area", "Total_Burst_Bubbles"]
DESCRIPTOR_NAMES = ["Mean", "Median", "STD", "Skewness", "Kurtosis"]


def configure_run(data_dir: Path, run_root: Path, config: dict[str, Any]) -> None:
    """Route every generated artifact to one immutable run directory."""

    global DATA_DIR, DERIVED_DATA_PATH, RESULTS_DIR, LOG_DIR, RAW_DIR, PROCESSED_DIR
    global TABLE_DIR, FIGURE_DIR, SUPP_DIR, RAW_DATA_DIR, SPLIT_DIR, MATRIX_DIR
    global DECORR_DIR, CLASS_RAW_DIR, CORR_PROCESSED_DIR, CLASS_PROCESSED_DIR
    global RANDOM_SEED, RANDOM_SUBSET_REPEATS, CLASSIFICATION_TUNING_N_JOBS
    global PRIMARY_DECORRELATION_TAU, THRESHOLD_GRID, CLASS_LABELS, CLASSIFICATION_MODELS
    global MODEL_SETTINGS, STATIC_GROUPS, VELOCITY_FEATURES, STABILITY_FEATURES
    global FEATURE_COUNTS, EXPECTED_IMAGES_PER_SAMPLE, EXPECTED_CLASS_COUNTS
    global EXPECTED_SAMPLES, EXPECTED_OPERATING_INSTANCES, EXPECTED_CELLS_PER_INSTANCE, EXPECTED_FEATURES
    global OUTER_FOLDS, INNER_FOLDS

    DATA_DIR = Path(data_dir).resolve()
    RESULTS_DIR = Path(run_root).resolve()
    DERIVED_DATA_PATH = RESULTS_DIR / "data" / "data.csv"
    LOG_DIR = RESULTS_DIR / "logs"
    RAW_DIR = RESULTS_DIR / "raw"
    PROCESSED_DIR = RESULTS_DIR / "processed"
    TABLE_DIR = RESULTS_DIR / "tables"
    FIGURE_DIR = RESULTS_DIR / "figures"
    SUPP_DIR = RESULTS_DIR / "supplemental"
    RAW_DATA_DIR = RAW_DIR / "data"
    SPLIT_DIR = RESULTS_DIR / "splits"
    MATRIX_DIR = RAW_DIR / "correlation_matrices"
    DECORR_DIR = RAW_DIR / "decorrelation"
    CLASS_RAW_DIR = RAW_DIR / "classification"
    CORR_PROCESSED_DIR = PROCESSED_DIR / "correlation"
    CLASS_PROCESSED_DIR = PROCESSED_DIR / "classification"

    RANDOM_SEED = int(config["project"]["random_seed"])
    RANDOM_SUBSET_REPEATS = int(config["classification"]["random_subset_repeats"])
    CLASSIFICATION_TUNING_N_JOBS = int(config["classification"].get("tuning_jobs", 1))
    PRIMARY_DECORRELATION_TAU = float(config["decorrelation"]["primary_threshold"])
    THRESHOLD_GRID = [float(value) for value in config["decorrelation"]["threshold_grid"]]
    CLASS_LABELS = [int(value) for value in config["classes"]["labels"]]
    CLASSIFICATION_MODELS = list(config["classification"]["models"])
    MODEL_SETTINGS = config["classification"]["model_settings"]
    static = config["data"]["static_groups"]
    STATIC_GROUPS = {
        group: (settings["folder"], int(settings["expected_features"])) for group, settings in static.items()
    }
    VELOCITY_FEATURES = list(config["data"]["velocity"]["features"])
    STABILITY_FEATURES = list(config["data"]["stability"]["features"])
    FEATURE_COUNTS = {
        **{group: count for group, (_, count) in STATIC_GROUPS.items()},
        "velocity": len(VELOCITY_FEATURES),
        "stability": len(STABILITY_FEATURES),
    }
    EXPECTED_IMAGES_PER_SAMPLE = int(config["data"]["expected_images_per_sample"])
    EXPECTED_SAMPLES = int(config["data"]["expected_samples"])
    EXPECTED_OPERATING_INSTANCES = int(config["data"]["expected_operating_instances"])
    EXPECTED_CELLS_PER_INSTANCE = int(config["data"]["expected_cells_per_instance"])
    EXPECTED_FEATURES = int(config["data"]["expected_features"])
    EXPECTED_CLASS_COUNTS = {int(label): int(count) for label, count in config["classes"]["expected_counts"].items()}
    OUTER_FOLDS = int(config["validation"]["outer_folds"])
    INNER_FOLDS = int(config["validation"]["inner_folds"])


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.titlesize": 7,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.7,
        "legend.frameon": False,
        "grid.linewidth": 0.35,
        "grid.color": "#E6E6E6",
    }
)
sns.set_theme(style="ticks", context="paper", font_scale=1.0)
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.titlesize": 7,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.7,
        "legend.frameon": False,
        "grid.linewidth": 0.35,
        "grid.color": "#E6E6E6",
    }
)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator: Any
    grid: list[dict[str, Any]]
    scale: bool


def ensure_dirs() -> None:
    for path in [
        LOG_DIR,
        RAW_DATA_DIR,
        SPLIT_DIR,
        MATRIX_DIR,
        DECORR_DIR,
        CLASS_RAW_DIR,
        CORR_PROCESSED_DIR,
        CLASS_PROCESSED_DIR,
        TABLE_DIR,
        FIGURE_DIR,
        SUPP_DIR,
        ROOT / ".matplotlib",
    ]:
        path.mkdir(parents=True, exist_ok=True)


def ash_to_class(value: float) -> int:
    if value < 0 or value > 100:
        raise ValueError(f"Output ash outside [0, 100]: {value}")
    if value <= 0.5:
        return 1
    return int(math.floor(value + 0.5))


def parse_filename(path: Path) -> dict[str, Any]:
    name = path.name
    ash_match = re.search(r"OutputAsh_([0-9.]+)", name)
    cell_match = re.search(r"-(cell[1-4])-", name)
    if ash_match is None or cell_match is None:
        raise ValueError(f"Cannot parse ash/cell metadata from {name}")
    output_ash = float(ash_match.group(1))
    return {
        "sample_id": path.stem,
        "operating_instance": "-".join(name.split("-")[:2]),
        "cell": cell_match.group(1),
        "output_ash": output_ash,
        "ash_class": ash_to_class(output_ash),
    }


def prefixed(group: str, columns: list[str]) -> list[str]:
    return [f"{group}__{col}" for col in columns]


def list_csvs(folder: str) -> dict[str, Path]:
    paths = sorted((DATA_DIR / folder).glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"No CSV files found in {DATA_DIR / folder}")
    return {path.name: path for path in paths}


def read_static_sample(path: Path, group: str, expected_cols: int) -> pd.Series:
    frame = pd.read_csv(path)
    if frame.shape[0] != EXPECTED_IMAGES_PER_SAMPLE:
        raise ValueError(f"{path} has {frame.shape[0]} rows, expected {EXPECTED_IMAGES_PER_SAMPLE}")
    if frame.shape[1] != expected_cols:
        raise ValueError(f"{path} has {frame.shape[1]} columns, expected {expected_cols}")
    values = frame.apply(pd.to_numeric, errors="raise").mean(axis=0)
    values.index = prefixed(group, list(values.index))
    return values


def read_dynamic_sample(path: Path, group: str, selected: list[str]) -> pd.Series:
    frame = pd.read_csv(path)
    missing = [col for col in selected if col not in frame.columns]
    if missing:
        raise ValueError(f"{path} missing required {group} columns: {missing}")
    if frame.shape[0] != 1:
        raise ValueError(f"{path} has {frame.shape[0]} rows, expected 1")
    values = frame.loc[0, selected].apply(pd.to_numeric, errors="raise")
    values.index = prefixed(group, selected)
    return values


def feature_columns(data: pd.DataFrame) -> list[str]:
    return [col for col in data.columns if col not in META_COLUMNS]


def group_feature_map(data: pd.DataFrame) -> dict[str, list[str]]:
    features = feature_columns(data)
    return {group: [col for col in features if col.startswith(f"{group}__")] for group in GROUP_ORDER}


def feature_category(feature: str) -> str:
    return feature.split("__", 1)[0]


def feature_property(feature: str) -> str:
    group, raw = feature.split("__", 1)
    if group == "color":
        return raw.rsplit("_", 1)[0]
    if group == "texture":
        return raw.split("_", 1)[0]
    if group == "morph":
        for prop in MORPH_PROPERTIES:
            if raw.startswith(prop):
                return prop
        return raw.split("_", 1)[0]
    if group == "velocity":
        return "Magnitude"
    if group == "stability":
        if raw == "Total_Burst_Bubbles":
            return "Total_Burst_Bubbles"
        return "BurstBubble_Area"
    raise ValueError(f"Unknown feature group for {feature}")


def feature_descriptor(feature: str) -> str:
    group, raw = feature.split("__", 1)
    if group == "texture":
        return raw.split("_", 1)[1]
    if group == "stability" and raw == "Total_Burst_Bubbles":
        return "count"
    prop = feature_property(feature)
    prefix = f"{prop}_"
    return raw[len(prefix) :] if raw.startswith(prefix) else raw.rsplit("_", 1)[-1]


def feature_manifest(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature in feature_columns(data):
        rows.append(
            {
                "feature": feature,
                "feature_category": feature_category(feature),
                "feature_property": feature_property(feature),
                "statistical_descriptor": feature_descriptor(feature),
                "raw_feature": feature.split("__", 1)[1],
            }
        )
    return pd.DataFrame(rows)


def validate_data(data: pd.DataFrame) -> None:
    if data.shape[0] != EXPECTED_SAMPLES:
        raise AssertionError(f"Expected {EXPECTED_SAMPLES} samples, observed {data.shape[0]}")
    groups = group_feature_map(data)
    for group, expected in FEATURE_COUNTS.items():
        observed = len(groups[group])
        if observed != expected:
            raise AssertionError(f"{group} feature count {observed}, expected {expected}")
    if len(feature_columns(data)) != EXPECTED_FEATURES:
        raise AssertionError(f"Expected {EXPECTED_FEATURES} feature columns, observed {len(feature_columns(data))}")
    if data["sample_id"].duplicated().any():
        raise AssertionError("Duplicate sample_id values detected")
    if data[META_COLUMNS].isna().any().any():
        raise AssertionError("Missing metadata values detected")
    numeric = data[feature_columns(data) + ["output_ash"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise AssertionError("NaN or Inf detected in features or output ash")
    if data["operating_instance"].nunique() != EXPECTED_OPERATING_INSTANCES:
        observed_instances = data["operating_instance"].nunique()
        raise AssertionError(
            f"Expected {EXPECTED_OPERATING_INSTANCES} operating instances, observed {observed_instances}"
        )
    if not (data.groupby("operating_instance")["cell"].nunique() == EXPECTED_CELLS_PER_INSTANCE).all():
        raise AssertionError(f"Each operating instance must contain {EXPECTED_CELLS_PER_INSTANCE} cells")
    observed_classes = data["ash_class"].value_counts().sort_index().to_dict()
    if observed_classes != EXPECTED_CLASS_COUNTS:
        raise AssertionError(f"Class counts {observed_classes}, expected {EXPECTED_CLASS_COUNTS}")


def build_data() -> None:
    ensure_dirs()
    file_maps = {group: list_csvs(folder) for group, (folder, _) in STATIC_GROUPS.items()}
    file_maps["velocity"] = list_csvs("S1_velocityFeatures")
    file_maps["stability"] = list_csvs("S1_stabilityFeatures")
    names = list(file_maps["color"].keys())
    for group, mapping in file_maps.items():
        if set(mapping) != set(names):
            missing = sorted(set(names) - set(mapping))
            extra = sorted(set(mapping) - set(names))
            raise ValueError(f"Filename alignment failed for {group}: missing={missing}, extra={extra}")
    rows = []
    audit_rows = []
    for name in sorted(names):
        meta = parse_filename(Path(name))
        pieces = [pd.Series(meta)]
        for group, (_, expected_cols) in STATIC_GROUPS.items():
            pieces.append(read_static_sample(file_maps[group][name], group, expected_cols))
        pieces.append(read_dynamic_sample(file_maps["velocity"][name], "velocity", VELOCITY_FEATURES))
        pieces.append(read_dynamic_sample(file_maps["stability"][name], "stability", STABILITY_FEATURES))
        rows.append(pd.concat(pieces))
        audit_rows.append({**meta, "source_filename": name, "selected_feature_count": 156})
    data = pd.DataFrame(rows).sort_values(["operating_instance", "cell"]).reset_index(drop=True)
    validate_data(data)
    data.to_csv(DERIVED_DATA_PATH, index=False)
    feature_manifest(data).to_csv(RAW_DATA_DIR / "selected_feature_manifest.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(RAW_DATA_DIR / "data_build_audit.csv", index=False)
    audit = [
        {"item": "n_samples", "value": data.shape[0]},
        {"item": "n_features", "value": len(feature_columns(data))},
        {"item": "n_operating_instances", "value": data["operating_instance"].nunique()},
        {"item": "output_ash_min", "value": data["output_ash"].min()},
        {"item": "output_ash_max", "value": data["output_ash"].max()},
    ]
    for group, cols in group_feature_map(data).items():
        audit.append({"item": f"n_features_{group}", "value": len(cols)})
    for cls, count in data["ash_class"].value_counts().sort_index().items():
        audit.append({"item": f"class_{cls}_count", "value": count})
    pd.DataFrame(audit).to_csv(RAW_DATA_DIR / "data_validation_summary.csv", index=False)


def load_data() -> pd.DataFrame:
    path = DERIVED_DATA_PATH
    if not path.exists():
        build_data()
    data = pd.read_csv(path)
    validate_data(data)
    return data


def make_splits() -> None:
    ensure_dirs()
    data = load_data()
    groups = data["operating_instance"].to_numpy()
    outer_rows = []
    inner_rows = []
    outer_cv = GroupKFold(n_splits=OUTER_FOLDS)
    for outer_fold, (train_idx, test_idx) in enumerate(outer_cv.split(data, data["ash_class"], groups), 1):
        train_groups = set(data.loc[train_idx, "operating_instance"])
        test_groups = set(data.loc[test_idx, "operating_instance"])
        if train_groups & test_groups:
            raise AssertionError("Outer split leaks operating instances")
        for idx in train_idx:
            outer_rows.append({"outer_fold": outer_fold, "sample_id": data.loc[idx, "sample_id"], "role": "train"})
        for idx in test_idx:
            outer_rows.append({"outer_fold": outer_fold, "sample_id": data.loc[idx, "sample_id"], "role": "test"})
        inner_cv = GroupKFold(n_splits=INNER_FOLDS)
        train_frame = data.loc[train_idx].reset_index(drop=False)
        for inner_fold, (inner_train, inner_val) in enumerate(
            inner_cv.split(train_frame, train_frame["ash_class"], train_frame["operating_instance"]), 1
        ):
            inner_train_groups = set(train_frame.loc[inner_train, "operating_instance"])
            inner_val_groups = set(train_frame.loc[inner_val, "operating_instance"])
            if inner_train_groups & inner_val_groups:
                raise AssertionError("Inner split leaks operating instances")
            for pos in inner_train:
                inner_rows.append(
                    {
                        "outer_fold": outer_fold,
                        "inner_fold": inner_fold,
                        "sample_id": train_frame.loc[pos, "sample_id"],
                        "role": "train",
                    }
                )
            for pos in inner_val:
                inner_rows.append(
                    {
                        "outer_fold": outer_fold,
                        "inner_fold": inner_fold,
                        "sample_id": train_frame.loc[pos, "sample_id"],
                        "role": "validation",
                    }
                )
    pd.DataFrame(outer_rows).to_csv(SPLIT_DIR / "outer_grouped_5fold.csv", index=False)
    pd.DataFrame(inner_rows).to_csv(SPLIT_DIR / "inner_grouped_3fold.csv", index=False)


def split_indices(data: pd.DataFrame, outer_fold: int) -> tuple[np.ndarray, np.ndarray]:
    splits = pd.read_csv(SPLIT_DIR / "outer_grouped_5fold.csv")
    part = splits[splits["outer_fold"] == outer_fold]
    train_ids = set(part[part["role"] == "train"]["sample_id"])
    test_ids = set(part[part["role"] == "test"]["sample_id"])
    train_idx = data.index[data["sample_id"].isin(train_ids)].to_numpy()
    test_idx = data.index[data["sample_id"].isin(test_ids)].to_numpy()
    return train_idx, test_idx


def inner_split_indices(data: pd.DataFrame, outer_fold: int, inner_fold: int) -> tuple[np.ndarray, np.ndarray]:
    splits = pd.read_csv(SPLIT_DIR / "inner_grouped_3fold.csv")
    part = splits[(splits["outer_fold"] == outer_fold) & (splits["inner_fold"] == inner_fold)]
    train_ids = set(part[part["role"] == "train"]["sample_id"])
    val_ids = set(part[part["role"] == "validation"]["sample_id"])
    return data.index[data["sample_id"].isin(train_ids)].to_numpy(), data.index[
        data["sample_id"].isin(val_ids)
    ].to_numpy()


def discretize_quantile(values: np.ndarray, max_bins: int = 8) -> np.ndarray:
    series = pd.Series(values)
    if series.nunique(dropna=False) <= 1:
        return np.zeros(len(series), dtype=int)
    bins = min(max_bins, int(series.nunique()))
    try:
        codes = pd.qcut(series.rank(method="first"), q=bins, labels=False, duplicates="drop")
    except ValueError:
        codes = pd.cut(series, bins=bins, labels=False, duplicates="drop")
    return pd.Series(codes).fillna(0).astype(int).to_numpy()


def nmi_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    cols = list(frame.columns)
    values = {col: discretize_quantile(frame[col].to_numpy(dtype=float)) for col in cols}
    out = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
    for i, a in enumerate(cols):
        for j in range(i + 1, len(cols)):
            score = normalized_mutual_info_score(values[a], values[cols[j]], average_method="geometric")
            out.iat[i, j] = score
            out.iat[j, i] = score
    return out


def compute_correlation_matrices() -> None:
    ensure_dirs()
    data = load_data()
    matrix_input = data[feature_columns(data) + ["output_ash"]].astype(float)
    matrices = {
        "pearson": matrix_input.corr(method="pearson"),
        "spearman": matrix_input.corr(method="spearman"),
        "nmi": nmi_matrix(matrix_input),
    }
    for method, matrix in matrices.items():
        matrix.to_csv(MATRIX_DIR / f"{method}_matrix.csv")
        matrix.to_csv(SUPP_DIR / f"{method}_matrix.csv")


def load_matrices() -> dict[str, pd.DataFrame]:
    if not (MATRIX_DIR / "pearson_matrix.csv").exists():
        compute_correlation_matrices()
    return {m: pd.read_csv(MATRIX_DIR / f"{m}_matrix.csv", index_col=0) for m in ["pearson", "spearman", "nmi"]}


def mean_pairwise(matrix: pd.DataFrame, rows: list[str], cols: list[str], absolute: bool) -> float:
    sub = matrix.loc[rows, cols].to_numpy(dtype=float)
    if rows == cols:
        sub = sub[~np.eye(len(rows), dtype=bool)]
    if sub.size == 0:
        return float("nan")
    if absolute:
        sub = np.abs(sub)
    return float(np.nanmean(sub))


def distribution_summary(frame: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    summary = frame.groupby(group_cols, as_index=False).agg(
        n_pairs=("association", "size"),
        mean_association=("association", "mean"),
        median_association=("association", "median"),
        q1_association=("association", lambda x: float(x.quantile(0.25))),
        q3_association=("association", lambda x: float(x.quantile(0.75))),
        min_association=("association", "min"),
        max_association=("association", "max"),
    )
    summary["iqr_association"] = summary["q3_association"] - summary["q1_association"]
    return summary


def process_correlation_results() -> None:
    ensure_dirs()
    data = load_data()
    matrices = load_matrices()
    manifest = feature_manifest(data)
    groups = group_feature_map(data)
    feature_rows = []
    intra_pair_rows = []
    inter_pair_rows = []
    feature_ash_rows = []
    category_pair_rows = []
    prop_map = dict(zip(manifest["feature"], manifest["feature_property"]))
    raw_map = dict(zip(manifest["feature"], manifest["raw_feature"]))

    for method, matrix in matrices.items():
        absolute = method in {"pearson", "spearman"}
        for feature in feature_columns(data):
            cat = feature_category(feature)
            same = [f for f in groups[cat] if f != feature]
            outside = [f for g, cols in groups.items() if g != cat for f in cols]
            feature_rows.append(
                {
                    "method": method,
                    "feature": feature,
                    "feature_category": cat,
                    "feature_property": feature_property(feature),
                    "intra_group_correlation": mean_pairwise(matrix, [feature], same, absolute),
                    "inter_group_correlation": mean_pairwise(matrix, [feature], outside, absolute),
                }
            )
        for group, cols in groups.items():
            for i, f1 in enumerate(cols):
                for f2 in cols[i + 1 :]:
                    value = float(matrix.loc[f1, f2])
                    if absolute:
                        value = abs(value)
                    p1 = prop_map[f1]
                    p2 = prop_map[f2]
                    pair_label = f"{f1}|{f2}"
                    for prop in sorted({p1, p2}):
                        intra_pair_rows.append(
                            {
                                "method": method,
                                "feature_category": group,
                                "feature_property": prop,
                                "pair_label": pair_label,
                                "feature_1": f1,
                                "feature_2": f2,
                                "feature_1_property": p1,
                                "feature_2_property": p2,
                                "association": value,
                            }
                        )
        for i, g1 in enumerate(GROUP_ORDER):
            for g2 in GROUP_ORDER[i + 1 :]:
                category_pair = f"{g1}-{g2}"
                category_pair_rows.append(
                    {
                        "method": method,
                        "group_1": g1,
                        "group_2": g2,
                        "mean_association": mean_pairwise(matrix, groups[g1], groups[g2], absolute),
                    }
                )
                for f1 in groups[g1]:
                    for f2 in groups[g2]:
                        value = float(matrix.loc[f1, f2])
                        if absolute:
                            value = abs(value)
                        inter_pair_rows.append(
                            {
                                "method": method,
                                "group_1": g1,
                                "group_2": g2,
                                "category_pair": category_pair,
                                "feature_1": f1,
                                "feature_2": f2,
                                "feature_1_property": prop_map[f1],
                                "feature_2_property": prop_map[f2],
                                "association": value,
                            }
                        )
        for (cat, prop), part in manifest.groupby(["feature_category", "feature_property"]):
            cols = part["feature"].tolist()
            ash_values = matrix.loc[cols, "output_ash"].astype(float)
            for feature, signed_value in ash_values.items():
                feature_ash_rows.append(
                    {
                        "method": method,
                        "feature": feature,
                        "feature_category": cat,
                        "feature_property": prop,
                        "raw_feature": raw_map[feature],
                        "signed_association": float(signed_value),
                        "abs_association": float(abs(signed_value)),
                    }
                )
        for group, cols in groups.items():
            matrix.loc[cols, "output_ash"].astype(float)

    feature_summary = pd.DataFrame(feature_rows)
    intra_pairs = pd.DataFrame(intra_pair_rows)
    inter_pairs = pd.DataFrame(inter_pair_rows)
    feature_ash = pd.DataFrame(feature_ash_rows)
    intra_property = distribution_summary(intra_pairs, ["method", "feature_category", "feature_property"])
    inter_category_pair = distribution_summary(inter_pairs, ["method", "group_1", "group_2", "category_pair"])
    category_ash = feature_ash.groupby(["method", "feature_category"], as_index=False).agg(
        n_features=("feature", "size"),
        mean_abs_association=("abs_association", "mean"),
        sd_abs_association=("abs_association", "std"),
        mean_signed_association=("signed_association", "mean"),
        sd_signed_association=("signed_association", "std"),
        min_abs_association=("abs_association", "min"),
        max_abs_association=("abs_association", "max"),
    )
    property_ash = feature_ash.groupby(["method", "feature_category", "feature_property"], as_index=False).agg(
        n_features=("feature", "size"),
        mean_abs_association=("abs_association", "mean"),
        sd_abs_association=("abs_association", "std"),
        mean_signed_association=("signed_association", "mean"),
        sd_signed_association=("signed_association", "std"),
        min_abs_association=("abs_association", "min"),
        max_abs_association=("abs_association", "max"),
    )
    category_ash["sd_abs_association"] = category_ash["sd_abs_association"].fillna(0.0)
    category_ash["sd_signed_association"] = category_ash["sd_signed_association"].fillna(0.0)
    property_ash["sd_abs_association"] = property_ash["sd_abs_association"].fillna(0.0)
    property_ash["sd_signed_association"] = property_ash["sd_signed_association"].fillna(0.0)
    property_ash.sort_values(["method", "mean_abs_association"], ascending=[True, False], inplace=True)
    property_ash["rank"] = property_ash.groupby("method").cumcount() + 1

    inter_property = feature_summary.groupby(["method", "feature_category", "feature_property"], as_index=False).agg(
        n_features=("feature", "size"),
        mean_association=("inter_group_correlation", "mean"),
        mean_inter_group_correlation=("inter_group_correlation", "mean"),
        sd_inter_group_correlation=("inter_group_correlation", "std"),
        min_inter_group_correlation=("inter_group_correlation", "min"),
        max_inter_group_correlation=("inter_group_correlation", "max"),
    )

    feature_summary.to_csv(CORR_PROCESSED_DIR / "feature_intra_inter_correlation_summary.csv", index=False)
    intra_pairs.to_csv(CORR_PROCESSED_DIR / "intra_group_property_pair_distributions.csv", index=False)
    inter_pairs.to_csv(CORR_PROCESSED_DIR / "inter_group_category_pair_distributions.csv", index=False)
    feature_ash.to_csv(CORR_PROCESSED_DIR / "feature_ash_associations.csv", index=False)
    intra_property.to_csv(CORR_PROCESSED_DIR / "intra_group_property_summary.csv", index=False)
    inter_category_pair.to_csv(CORR_PROCESSED_DIR / "inter_group_category_summary.csv", index=False)
    inter_property.to_csv(CORR_PROCESSED_DIR / "inter_group_property_summary.csv", index=False)
    pd.DataFrame(category_pair_rows).to_csv(CORR_PROCESSED_DIR / "inter_group_category_pair_summary.csv", index=False)
    category_ash.to_csv(CORR_PROCESSED_DIR / "category_ash_associations.csv", index=False)
    property_ash.to_csv(CORR_PROCESSED_DIR / "property_ash_associations.csv", index=False)
    property_ash.groupby("method", group_keys=False).head(10).to_csv(
        CORR_PROCESSED_DIR / "top10_property_ash_associations.csv", index=False
    )


def threshold_percentile(tau: float) -> int:
    return int(round(tau * 100))


def decorrelate_frame(
    frame: pd.DataFrame,
    features: list[str],
    pearson_tau: float,
    spearman_tau: float,
    nmi_percentile: int,
    scope: str,
    outer_fold: int,
    split_kind: str,
    inner_fold: int | None = None,
) -> dict[str, Any]:
    if len(features) <= 1:
        return {
            "selected_features": features,
            "removed_features": [],
            "components": [
                {"component_id": 1, "features": features, "selected_feature": features[0] if features else ""}
            ],
            "edges": [],
            "scores": [{"feature": f, "representative_score": 0.0} for f in features],
            "thresholds": {
                "tau_p": pearson_tau,
                "tau_s": spearman_tau,
                "tau_m": 1.0,
                "nmi_percentile": nmi_percentile,
                "scope": scope,
                "outer_fold": outer_fold,
                "split_kind": split_kind,
                "inner_fold": inner_fold,
            },
        }
    subset = frame[features].replace([np.inf, -np.inf], np.nan).astype(float)
    cache_key = (tuple(int(i) for i in frame.index), tuple(features))
    cached = DECORRELATION_MATRIX_CACHE.get(cache_key)
    if cached is None:
        pearson = subset.corr(method="pearson").fillna(0.0)
        spearman = subset.corr(method="spearman").fillna(0.0)
        nmi = nmi_matrix(subset.fillna(subset.median()))
        variances = subset.var(axis=0).fillna(0.0)
        cached = {"pearson": pearson, "spearman": spearman, "nmi": nmi, "variances": variances}
        DECORRELATION_MATRIX_CACHE[cache_key] = cached
    pearson = cached["pearson"]
    spearman = cached["spearman"]
    nmi = cached["nmi"]
    variances = cached["variances"]
    pair_nmi = nmi.to_numpy()[np.triu_indices(len(features), k=1)]
    tau_m = float(np.percentile(pair_nmi, nmi_percentile))
    adjacency: dict[int, set[int]] = {i: set() for i in range(len(features))}
    edges = []
    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            p = float(pearson.iat[i, j])
            s = float(spearman.iat[i, j])
            m = float(nmi.iat[i, j])
            redundant = abs(p) >= pearson_tau or abs(s) >= spearman_tau or m >= tau_m
            if redundant:
                adjacency[i].add(j)
                adjacency[j].add(i)
                edges.append(
                    {
                        "feature_1": features[i],
                        "feature_2": features[j],
                        "pearson": p,
                        "spearman": s,
                        "nmi": m,
                        "pearson_edge": abs(p) >= pearson_tau,
                        "spearman_edge": abs(s) >= spearman_tau,
                        "nmi_edge": m >= tau_m,
                    }
                )
    visited: set[int] = set()
    selected_idx = []
    components = []
    scores = []
    mean_abs_corr = (pearson.abs().sum(axis=1) - 1.0) / max(len(features) - 1, 1)
    for start in range(len(features)):
        if start in visited:
            continue
        stack = [start]
        comp = []
        visited.add(start)
        while stack:
            node = stack.pop()
            comp.append(node)
            for nxt in adjacency[node]:
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        comp_features = [features[i] for i in sorted(comp)]
        ranked = sorted(comp, key=lambda i: (-float(mean_abs_corr.iloc[i]), -float(variances.iloc[i]), features[i]))
        chosen = ranked[0]
        selected_idx.append(chosen)
        components.append(
            {
                "component_id": len(components) + 1,
                "n_features": len(comp),
                "features": "|".join(comp_features),
                "selected_feature": features[chosen],
            }
        )
        for i in comp:
            scores.append(
                {
                    "feature": features[i],
                    "component_id": len(components),
                    "representative_score": float(mean_abs_corr.iloc[i]),
                    "variance": float(variances.iloc[i]),
                    "selected": i == chosen,
                }
            )
    selected_features = [features[i] for i in sorted(selected_idx)]
    removed = [f for f in features if f not in selected_features]
    return {
        "selected_features": selected_features,
        "removed_features": removed,
        "components": components,
        "edges": edges,
        "scores": scores,
        "thresholds": {
            "tau_p": pearson_tau,
            "tau_s": spearman_tau,
            "tau_m": tau_m,
            "nmi_percentile": nmi_percentile,
            "scope": scope,
            "outer_fold": outer_fold,
            "split_kind": split_kind,
            "inner_fold": inner_fold,
        },
    }


def threshold_label(tau: float) -> str:
    return f"{tau:.2f}"


def condition_specs(data: pd.DataFrame) -> list[dict[str, Any]]:
    groups = group_feature_map(data)
    specs = []
    for group, cols in groups.items():
        specs.append(
            {
                "section": "intra_group",
                "condition": f"{group}_decorrelated",
                "features": cols,
                "scope": "single_group",
                "threshold": PRIMARY_DECORRELATION_TAU,
            }
        )
    all_features = feature_columns(data)
    specs.append(
        {
            "section": "full_feature",
            "condition": "D_intra",
            "features": all_features,
            "scope": "by_group",
            "threshold": PRIMARY_DECORRELATION_TAU,
        }
    )
    specs.append(
        {
            "section": "full_feature",
            "condition": "D_all",
            "features": all_features,
            "scope": "full",
            "threshold": PRIMARY_DECORRELATION_TAU,
        }
    )
    for threshold in THRESHOLD_GRID:
        label = threshold_label(threshold)
        for condition_root, scope in [("D_intra", "by_group"), ("D_all", "full")]:
            specs.append(
                {
                    "section": "threshold_sensitivity",
                    "condition": f"{condition_root}_tau_{label}",
                    "features": all_features,
                    "scope": scope,
                    "threshold": threshold,
                }
            )
    return specs


def decorrelate_condition(
    data: pd.DataFrame,
    train_idx: np.ndarray,
    features: list[str],
    tau: float,
    nmi_percentile: int,
    scope: str,
    outer_fold: int,
    split_kind: str,
    inner_fold: int | None = None,
) -> dict[str, Any]:
    frame = data.loc[train_idx, features]
    if scope == "by_group":
        selected = []
        removed = []
        all_components = []
        all_edges = []
        all_scores = []
        group_thresholds = []
        thresholds = None
        for group in GROUP_ORDER:
            group_features = [f for f in features if feature_category(f) == group]
            artifact = decorrelate_frame(
                frame, group_features, tau, tau, nmi_percentile, f"{scope}:{group}", outer_fold, split_kind, inner_fold
            )
            selected.extend(artifact["selected_features"])
            removed.extend(artifact["removed_features"])
            thresholds = artifact["thresholds"]
            group_thresholds.append(
                {
                    "decorrelation_group": group,
                    "tau_p": artifact["thresholds"]["tau_p"],
                    "tau_s": artifact["thresholds"]["tau_s"],
                    "tau_m": artifact["thresholds"]["tau_m"],
                    "nmi_percentile": artifact["thresholds"]["nmi_percentile"],
                }
            )
            for row in artifact["components"]:
                all_components.append({**row, "decorrelation_group": group})
            for row in artifact["edges"]:
                all_edges.append({**row, "decorrelation_group": group})
            for row in artifact["scores"]:
                all_scores.append({**row, "decorrelation_group": group})
        if thresholds is None:
            thresholds = {"tau_p": tau, "tau_s": tau, "tau_m": np.nan, "nmi_percentile": nmi_percentile}
        thresholds = {
            **thresholds,
            "scope": scope,
            "outer_fold": outer_fold,
            "split_kind": split_kind,
            "inner_fold": inner_fold,
        }
        return {
            "selected_features": selected,
            "removed_features": removed,
            "components": all_components,
            "edges": all_edges,
            "scores": all_scores,
            "group_thresholds": group_thresholds,
            "thresholds": thresholds,
        }
    artifact = decorrelate_frame(frame, features, tau, tau, nmi_percentile, scope, outer_fold, split_kind, inner_fold)
    artifact["group_thresholds"] = []
    return artifact


def artifact_dir(condition: str, split_kind: str, outer_fold: int, inner_fold: int | None = None) -> Path:
    if inner_fold is None:
        return DECORR_DIR / condition / split_kind / f"outer_{outer_fold}"
    return DECORR_DIR / condition / split_kind / f"outer_{outer_fold}" / f"inner_{inner_fold}"


def save_decorrelation_artifact(base: Path, condition: str, section: str, artifact: dict[str, Any]) -> dict[str, Any]:
    base.mkdir(parents=True, exist_ok=True)
    thresholds = artifact["thresholds"]
    selected = pd.DataFrame({"feature": artifact["selected_features"]})
    removed = pd.DataFrame({"feature": artifact["removed_features"]})
    components = pd.DataFrame(artifact["components"])
    edges = pd.DataFrame(artifact["edges"])
    scores = pd.DataFrame(artifact["scores"])
    group_thresholds = pd.DataFrame(artifact.get("group_thresholds", []))
    selected.to_csv(base / "selected_features.csv", index=False)
    removed.to_csv(base / "removed_features.csv", index=False)
    components.to_csv(base / "components.csv", index=False)
    edges.to_csv(base / "redundancy_edges.csv", index=False)
    scores.to_csv(base / "representative_scores.csv", index=False)
    group_thresholds.to_csv(base / "group_thresholds.csv", index=False)
    with (base / "thresholds.json").open("w") as f:
        json.dump(thresholds, f, indent=2)
    counts = defaultdict(int)
    for feature in artifact["selected_features"]:
        counts[feature_category(feature)] += 1
    pd.DataFrame(
        [{"feature_category": group, "retained_feature_count": counts[group]} for group in GROUP_ORDER]
    ).to_csv(base / "retained_feature_counts.csv", index=False)
    return {
        "section": section,
        "condition": condition,
        "split_kind": thresholds["split_kind"],
        "outer_fold": thresholds["outer_fold"],
        "inner_fold": thresholds["inner_fold"],
        "tau_p": thresholds["tau_p"],
        "tau_s": thresholds["tau_s"],
        "tau_m": thresholds["tau_m"],
        "nmi_percentile": thresholds["nmi_percentile"],
        "selected_feature_count": len(artifact["selected_features"]),
        "removed_feature_count": len(artifact["removed_features"]),
        "artifact_dir": str(base.relative_to(RESULTS_DIR)),
    }


def run_decorrelation() -> None:
    ensure_dirs()
    DECORRELATION_MATRIX_CACHE.clear()
    data = load_data()
    if not (SPLIT_DIR / "outer_grouped_5fold.csv").exists():
        make_splits()
    manifest_rows = []
    for spec in condition_specs(data):
        tau = float(spec.get("threshold", 0.8))
        nmi_percentile = threshold_percentile(tau)
        for outer_fold in range(1, OUTER_FOLDS + 1):
            train_idx, _ = split_indices(data, outer_fold)
            artifact = decorrelate_condition(
                data, train_idx, spec["features"], tau, nmi_percentile, spec["scope"], outer_fold, "outer"
            )
            manifest_rows.append(
                save_decorrelation_artifact(
                    artifact_dir(spec["condition"], "outer", outer_fold), spec["condition"], spec["section"], artifact
                )
            )
            for inner_fold in range(1, INNER_FOLDS + 1):
                inner_train_idx, _ = inner_split_indices(data, outer_fold, inner_fold)
                artifact = decorrelate_condition(
                    data,
                    inner_train_idx,
                    spec["features"],
                    tau,
                    nmi_percentile,
                    spec["scope"],
                    outer_fold,
                    "inner",
                    inner_fold,
                )
                manifest_rows.append(
                    save_decorrelation_artifact(
                        artifact_dir(spec["condition"], "inner", outer_fold, inner_fold),
                        spec["condition"],
                        spec["section"],
                        artifact,
                    )
                )
    pd.DataFrame(manifest_rows).to_csv(DECORR_DIR / "decorrelation_manifest.csv", index=False)


def load_selected_features(
    condition: str, outer_fold: int, split_kind: str = "outer", inner_fold: int | None = None
) -> list[str]:
    path = artifact_dir(condition, split_kind, outer_fold, inner_fold) / "selected_features.csv"
    return pd.read_csv(path)["feature"].tolist()


def model_specs() -> list[ModelSpec]:
    if MODEL_SETTINGS is not None:
        estimator_types = {
            "MLR": LogisticRegression,
            "SVM": SVC,
            "RF": RandomForestClassifier,
            "GBDT": GradientBoostingClassifier,
            "MLP": MLPClassifier,
        }
        specs = []
        for name in CLASSIFICATION_MODELS:
            settings = MODEL_SETTINGS[name]
            fixed = {**settings.get("fixed", {}), "random_state": RANDOM_SEED}
            grid = settings["grid"]
            keys = list(grid)
            combinations = [dict(zip(keys, values)) for values in product(*(grid[key] for key in keys))]
            specs.append(
                ModelSpec(
                    name,
                    estimator_types[name](**fixed),
                    combinations,
                    bool(settings["scale"]),
                )
            )
        return specs
    return [
        ModelSpec(
            "MLR",
            LogisticRegression(
                penalty="l2", solver="lbfgs", class_weight="balanced", max_iter=2000, random_state=RANDOM_SEED
            ),
            [{"C": c} for c in [0.01, 0.1, 1.0, 10.0]],
            True,
        ),
        ModelSpec(
            "SVM",
            SVC(kernel="rbf", class_weight="balanced", random_state=RANDOM_SEED),
            [{"C": c, "gamma": gamma} for c in [0.1, 1.0, 10.0, 100.0] for gamma in ["scale", 0.01, 0.1, 1.0]],
            True,
        ),
        ModelSpec(
            "RF",
            RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=1, class_weight="balanced"),
            [
                {"n_estimators": n, "max_depth": depth, "min_samples_leaf": leaf, "max_features": max_features}
                for n in [200, 500]
                for depth in [None, 3, 5, 10]
                for leaf in [1, 2, 4]
                for max_features in ["sqrt", "log2"]
            ],
            False,
        ),
        ModelSpec(
            "GBDT",
            GradientBoostingClassifier(random_state=RANDOM_SEED),
            [
                {"n_estimators": n, "learning_rate": lr, "max_depth": depth}
                for n in [100, 300, 500]
                for lr in [0.01, 0.05, 0.1]
                for depth in [2, 3]
            ],
            False,
        ),
        ModelSpec(
            "MLP",
            MLPClassifier(max_iter=500, early_stopping=True, random_state=RANDOM_SEED),
            [
                {"hidden_layer_sizes": layers, "alpha": alpha}
                for layers in [(32,), (64,), (64, 32)]
                for alpha in [1e-4, 1e-3, 1e-2]
            ],
            True,
        ),
    ]


def estimator_for(spec: ModelSpec, params: dict[str, Any], pca_components: int | None = None) -> Pipeline:
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if pca_components is not None:
        steps.append(("scaler", StandardScaler()))
        steps.append(("pca", PCA(n_components=pca_components, random_state=RANDOM_SEED)))
    elif spec.scale:
        steps.append(("scaler", StandardScaler()))
    est = clone(spec.estimator)
    est.set_params(**params)
    steps.append(("model", est))
    return Pipeline(steps)


def metric_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=CLASS_LABELS, average="macro", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_p": float(p),
        "macro_r": float(r),
        "macro_f1": float(f1),
        "adjacent_accuracy": float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred)) <= 1)),
    }


def tune_model(data: pd.DataFrame, spec: dict[str, Any], model: ModelSpec, outer_fold: int) -> dict[str, Any]:
    y = data["ash_class"].to_numpy()
    class_labels = list(CLASS_LABELS)
    inner_designs = []
    for inner_fold in range(1, INNER_FOLDS + 1):
        tr_idx, val_idx = inner_split_indices(data, outer_fold, inner_fold)
        design = fold_design(data, spec, outer_fold, tr_idx, inner_fold=inner_fold)
        inner_designs.append((tr_idx, val_idx, design))

    def score_params(params: dict[str, Any]) -> tuple[dict[str, Any], float]:
        scores = []
        for tr_idx, val_idx, design in inner_designs:
            estimator = estimator_for(model, params, design["pca_components"])
            with warnings.catch_warnings():
                estimator.fit(model_input(data, tr_idx, design["features"]), y[tr_idx])
            pred = estimator.predict(model_input(data, val_idx, design["features"]))
            scores.append(f1_score(y[val_idx], pred, labels=class_labels, average="macro", zero_division=0))
        return params, float(np.mean(scores))

    scored = Parallel(n_jobs=CLASSIFICATION_TUNING_N_JOBS)(delayed(score_params)(params) for params in model.grid)
    best_params, best_score = max(scored, key=lambda item: item[1])
    return {"best_params": best_params or {}, "inner_macro_f1": best_score}


def default_params(model: ModelSpec) -> dict[str, Any]:
    for params in model.grid:
        return dict(params)
    return {}


def cleaned_feature_frame(data: pd.DataFrame, indices: np.ndarray, features: list[str]) -> pd.DataFrame:
    return data.loc[indices, features].replace([np.inf, -np.inf], np.nan).astype(float)


def nonconstant_features(data: pd.DataFrame, train_idx: np.ndarray, features: list[str]) -> list[str]:
    frame = cleaned_feature_frame(data, train_idx, features)
    keep = [col for col in features if frame[col].nunique(dropna=True) > 1]
    if not keep and features:
        keep = [features[0]]
    return keep


def feature_pool_for_spec(data: pd.DataFrame, spec: dict[str, Any]) -> list[str]:
    return list(spec.get("pool") or spec.get("features") or feature_columns(data))


def effective_pca_components(requested: int, n_train: int, n_features: int) -> int:
    return max(1, min(int(requested), max(n_train - 1, 1), max(n_features, 1)))


def fold_design(
    data: pd.DataFrame,
    spec: dict[str, Any],
    outer_fold: int,
    train_idx: np.ndarray,
    inner_fold: int | None = None,
    selected_features: list[str] | None = None,
) -> dict[str, Any]:
    split_kind = "inner" if inner_fold is not None else "outer"
    if selected_features is not None:
        requested_features = list(selected_features)
        source = f"random_same_size:{spec['match_condition']}"
    elif spec["type"] == "original":
        requested_features = list(spec["features"])
        source = "full_original_pool"
    elif spec["type"] == "decorrelated":
        requested_features = load_selected_features(spec["condition"], outer_fold, split_kind, inner_fold)
        source = f"decorrelation:{spec['condition']}:{split_kind}"
    elif spec["type"] == "pca":
        pool = feature_pool_for_spec(data, spec)
        features = nonconstant_features(data, train_idx, pool)
        matched_features = load_selected_features(spec["match_condition"], outer_fold, split_kind, inner_fold)
        requested_components = len(matched_features)
        components = effective_pca_components(requested_components, len(train_idx), len(features))
        return {
            "features": features,
            "input_feature_count": len(pool),
            "n_features": components,
            "dropped_constant_count": len(pool) - len(features),
            "pca_components": components,
            "pca_requested_components": requested_components,
            "selected_feature_source": f"pca:{spec['match_condition']}:{split_kind}",
        }
    else:
        raise ValueError(f"Unknown feature-set type {spec['type']}")
    features = nonconstant_features(data, train_idx, requested_features)
    return {
        "features": features,
        "input_feature_count": len(requested_features),
        "n_features": len(features),
        "dropped_constant_count": len(requested_features) - len(features),
        "pca_components": None,
        "pca_requested_components": np.nan,
        "selected_feature_source": source,
    }


def model_input(data: pd.DataFrame, indices: np.ndarray, features: list[str]) -> pd.DataFrame:
    return cleaned_feature_frame(data, indices, features)


def pca_artifact_rows(
    data: pd.DataFrame, spec: dict[str, Any], outer_fold: int, train_idx: np.ndarray
) -> list[dict[str, Any]]:
    design = fold_design(data, spec, outer_fold, train_idx)
    estimator = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=design["pca_components"], random_state=RANDOM_SEED)),
        ]
    )
    transformed = estimator.fit_transform(model_input(data, train_idx, design["features"]))
    pca = estimator.named_steps["pca"]
    rows = []
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    for idx, (ratio, total) in enumerate(zip(pca.explained_variance_ratio_, cumulative), 1):
        rows.append(
            {
                "section": spec["section"],
                "condition": spec["condition"],
                "feature_set_type": "pca",
                "match_condition": spec["match_condition"],
                "outer_fold": outer_fold,
                "requested_components": design["pca_requested_components"],
                "effective_components": design["pca_components"],
                "input_feature_count": design["input_feature_count"],
                "dropped_constant_count": design["dropped_constant_count"],
                "component": idx,
                "explained_variance_ratio": float(ratio),
                "cumulative_explained_variance_ratio": float(total),
                "transformed_train_rows": int(transformed.shape[0]),
            }
        )
    return rows


def classification_feature_sets(data: pd.DataFrame) -> list[dict[str, Any]]:
    groups = group_feature_map(data)
    specs: list[dict[str, Any]] = []
    for group, cols in groups.items():
        specs.append({"section": "intra_group", "condition": f"{group}_original", "features": cols, "type": "original"})
        specs.append(
            {
                "section": "intra_group",
                "condition": f"{group}_decorrelated",
                "features": None,
                "type": "decorrelated",
                "pool": cols,
            }
        )
        specs.append(
            {
                "section": "intra_group",
                "condition": f"{group}_random_same_size",
                "features": None,
                "type": "random",
                "pool": cols,
                "match_condition": f"{group}_decorrelated",
            }
        )
    all_features = feature_columns(data)
    specs.append({"section": "full_feature", "condition": "G_all", "features": all_features, "type": "original"})
    for condition in ["D_intra", "D_all"]:
        specs.append(
            {
                "section": "full_feature",
                "condition": condition,
                "features": None,
                "type": "decorrelated",
                "pool": all_features,
            }
        )
        specs.append(
            {
                "section": "full_feature",
                "condition": f"{condition}_random_same_size",
                "features": None,
                "type": "random",
                "pool": all_features,
                "match_condition": condition,
            }
        )
        specs.append(
            {
                "section": "full_feature",
                "condition": f"PCA_{condition}",
                "features": None,
                "type": "pca",
                "pool": all_features,
                "match_condition": condition,
            }
        )
    for condition_root in ["D_all", "D_intra"]:
        for threshold in THRESHOLD_GRID:
            cond = f"{condition_root}_tau_{threshold_label(threshold)}"
            specs.append(
                {
                    "section": "threshold_sensitivity",
                    "condition": cond,
                    "features": None,
                    "type": "decorrelated",
                    "pool": all_features,
                }
            )
            specs.append(
                {
                    "section": "threshold_sensitivity",
                    "condition": f"{cond}_random_same_size",
                    "features": None,
                    "type": "random",
                    "pool": all_features,
                    "match_condition": cond,
                }
            )
            specs.append(
                {
                    "section": "threshold_sensitivity",
                    "condition": f"PCA_{cond}",
                    "features": None,
                    "type": "pca",
                    "pool": all_features,
                    "match_condition": cond,
                }
            )
    return specs


def read_csv_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    try:
        return pd.read_csv(path).to_dict("records")
    except pd.errors.EmptyDataError:
        return []


def records_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(records) if records else pd.DataFrame()


def classification_condition_complete(
    spec: dict[str, Any],
    metrics: pd.DataFrame,
    hypers: pd.DataFrame,
    random_rows: pd.DataFrame,
    pca_rows: pd.DataFrame,
) -> bool:
    condition = spec["condition"]
    if metrics.empty or hypers.empty:
        return False
    metric_part = metrics[metrics["condition"] == condition]
    hyper_part = hypers[hypers["condition"] == condition]
    if metric_part.empty or hyper_part.empty:
        return False
    if spec["type"] == "random":
        for outer_fold in range(1, OUTER_FOLDS + 1):
            fold_part = metric_part[metric_part["outer_fold"] == outer_fold]
            reps = sorted(fold_part["repetition_id"].dropna().astype(int).unique().tolist())
            if reps != list(range(1, RANDOM_SUBSET_REPEATS + 1)):
                return False
            for _, rep_part in fold_part.groupby("repetition_id", dropna=False):
                if set(rep_part["model"]) != set(CLASSIFICATION_MODELS):
                    return False
        if random_rows.empty:
            return False
        selection_part = random_rows[random_rows["condition"] == condition]
        if selection_part.empty:
            return False
        return True
    for outer_fold in range(1, OUTER_FOLDS + 1):
        fold_part = metric_part[metric_part["outer_fold"] == outer_fold]
        if set(fold_part["model"]) != set(CLASSIFICATION_MODELS):
            return False
    if spec["type"] == "pca":
        if pca_rows.empty:
            return False
        return set(pca_rows[pca_rows["condition"] == condition]["outer_fold"].unique()) == set(
            range(1, OUTER_FOLDS + 1)
        )
    return True


def load_tuned_params(hyper_rows: list[dict[str, Any]]) -> dict[tuple[str, int, str], dict[str, Any]]:
    tuned_params: dict[tuple[str, int, str], dict[str, Any]] = {}
    for row in hyper_rows:
        if row.get("feature_set_type") == "random_same_size":
            continue
        if pd.isna(row.get("repetition_id", np.nan)):
            try:
                params = json.loads(row.get("best_params", "{}"))
            except TypeError:
                params = {}
            tuned_params[(str(row["condition"]), int(row["outer_fold"]), str(row["model"]))] = params
    return tuned_params


def run_classification() -> None:
    ensure_dirs()
    data = load_data()
    if not (DECORR_DIR / "decorrelation_manifest.csv").exists():
        run_decorrelation()
    rng = np.random.default_rng(RANDOM_SEED)
    metric_rows: list[dict[str, Any]] = read_csv_records(CLASS_RAW_DIR / "classification_fold_metrics.csv")
    pred_rows: list[dict[str, Any]] = read_csv_records(CLASS_RAW_DIR / "classification_predictions.csv")
    hyper_rows: list[dict[str, Any]] = read_csv_records(CLASS_RAW_DIR / "classification_hyperparameters.csv")
    random_selection_rows: list[dict[str, Any]] = read_csv_records(
        CLASS_RAW_DIR / "random_subset_selected_features.csv"
    )
    pca_rows: list[dict[str, Any]] = read_csv_records(CLASS_RAW_DIR / "pca_component_artifacts.csv")
    tuned_params: dict[tuple[str, int, str], dict[str, Any]] = load_tuned_params(hyper_rows)

    def write_classification_progress() -> None:
        pd.DataFrame(metric_rows).to_csv(CLASS_RAW_DIR / "classification_fold_metrics.csv", index=False)
        pd.DataFrame(pred_rows).to_csv(CLASS_RAW_DIR / "classification_predictions.csv", index=False)
        pd.DataFrame(hyper_rows).to_csv(CLASS_RAW_DIR / "classification_hyperparameters.csv", index=False)
        pd.DataFrame(random_selection_rows).to_csv(CLASS_RAW_DIR / "random_subset_selected_features.csv", index=False)
        pd.DataFrame(pca_rows).to_csv(CLASS_RAW_DIR / "pca_component_artifacts.csv", index=False)

    def drop_condition(condition: str) -> None:
        metric_rows[:] = [row for row in metric_rows if row.get("condition") != condition]
        pred_rows[:] = [row for row in pred_rows if row.get("condition") != condition]
        hyper_rows[:] = [row for row in hyper_rows if row.get("condition") != condition]
        random_selection_rows[:] = [row for row in random_selection_rows if row.get("condition") != condition]
        pca_rows[:] = [row for row in pca_rows if row.get("condition") != condition]

    for spec in classification_feature_sets(data):
        print(f"classification condition: {spec['condition']} ({spec['type']})", flush=True)
        if spec["condition"] == "D_intra_tau_0.05":
            # Preserve the validated threshold-sensitivity run, where D_intra
            # threshold random controls were generated from a fresh seed stream.
            rng = np.random.default_rng(RANDOM_SEED)
        if classification_condition_complete(
            spec,
            records_frame(metric_rows),
            records_frame(hyper_rows),
            records_frame(random_selection_rows),
            records_frame(pca_rows),
        ):
            print(f"  using existing complete outputs: {spec['condition']}", flush=True)
            if spec["type"] == "random":
                for _ in range(OUTER_FOLDS * RANDOM_SUBSET_REPEATS):
                    rng.integers(0, np.iinfo(np.int32).max)
            continue
        drop_condition(spec["condition"])
        if spec["type"] in {"original", "decorrelated", "pca"}:
            for outer_fold in range(1, OUTER_FOLDS + 1):
                train_idx, _ = split_indices(data, outer_fold)
                if spec["type"] == "pca":
                    pca_rows.extend(pca_artifact_rows(data, spec, outer_fold, train_idx))
                fold_rows, fold_preds, fold_hypers = evaluate_single_outer_fold(
                    data,
                    spec,
                    outer_fold,
                    use_tuning=True,
                )
                for row in fold_hypers:
                    tuned_params[(spec["condition"], outer_fold, row["model"])] = json.loads(row["best_params"])
                metric_rows.extend(fold_rows)
                pred_rows.extend(fold_preds)
                hyper_rows.extend(fold_hypers)
            write_classification_progress()
            continue
        match_condition = spec["match_condition"]
        for outer_fold in range(1, OUTER_FOLDS + 1):
            print(f"  random same-size fold {outer_fold}: {spec['condition']}", flush=True)
            m = len(load_selected_features(match_condition, outer_fold))
            pool = list(spec["pool"])
            if m > len(pool):
                raise AssertionError(f"Cannot select {m} features from pool of {len(pool)} for {spec['condition']}")
            for rep in range(1, RANDOM_SUBSET_REPEATS + 1):
                seed = int(rng.integers(0, np.iinfo(np.int32).max))
                rep_rng = np.random.default_rng(seed)
                selected = sorted(rep_rng.choice(pool, size=m, replace=False).tolist())
                for feature in selected:
                    random_selection_rows.append(
                        {
                            "section": spec["section"],
                            "condition": spec["condition"],
                            "match_condition": match_condition,
                            "outer_fold": outer_fold,
                            "repetition_id": rep,
                            "random_seed": seed,
                            "n_features": m,
                            "feature": feature,
                        }
                    )
                fold_rows, fold_preds, fold_hypers = evaluate_single_outer_fold(
                    data,
                    spec,
                    outer_fold,
                    selected_features=selected,
                    repetition_id=rep,
                    random_seed=seed,
                    use_tuning=False,
                    params_by_model={
                        model.name: tuned_params.get((match_condition, outer_fold, model.name), default_params(model))
                        for model in model_specs()
                    },
                )
                metric_rows.extend(fold_rows)
                pred_rows.extend(fold_preds)
                hyper_rows.extend(fold_hypers)
        write_classification_progress()
    write_classification_progress()
    confusion_rows = []
    for keys, part in pd.DataFrame(pred_rows).groupby(
        ["section", "condition", "feature_set_type", "repetition_id", "outer_fold", "model"], dropna=False
    ):
        matrix = confusion_matrix(part["true_class"], part["predicted_class"], labels=CLASS_LABELS)
        for i, true_label in enumerate(CLASS_LABELS):
            for j, pred_label in enumerate(CLASS_LABELS):
                confusion_rows.append(
                    {
                        "section": keys[0],
                        "condition": keys[1],
                        "feature_set_type": keys[2],
                        "repetition_id": keys[3],
                        "outer_fold": keys[4],
                        "model": keys[5],
                        "true_class": true_label,
                        "predicted_class": pred_label,
                        "count": int(matrix[i, j]),
                    }
                )
    pd.DataFrame(confusion_rows).to_csv(CLASS_RAW_DIR / "classification_confusion_matrices.csv", index=False)


def evaluate_single_outer_fold(
    data: pd.DataFrame,
    spec: dict[str, Any],
    outer_fold: int,
    selected_features: list[str] | None = None,
    repetition_id: int | None = None,
    random_seed: int | None = None,
    use_tuning: bool = True,
    params_by_model: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    y = data["ash_class"].to_numpy()
    train_idx, test_idx = split_indices(data, outer_fold)
    design = fold_design(data, spec, outer_fold, train_idx, selected_features=selected_features)
    metric_rows = []
    pred_rows = []
    hyper_rows = []
    for model in model_specs():
        if use_tuning:
            tuning = tune_model(data, spec, model, outer_fold)
        else:
            params = (params_by_model or {}).get(model.name, default_params(model))
            tuning = {"best_params": params, "inner_macro_f1": np.nan}
        estimator = estimator_for(model, tuning["best_params"], design["pca_components"])
        with warnings.catch_warnings():
            estimator.fit(model_input(data, train_idx, design["features"]), y[train_idx])
        pred = estimator.predict(model_input(data, test_idx, design["features"]))
        base = {
            "section": spec["section"],
            "condition": spec["condition"],
            "feature_set_type": spec["type"] if spec["type"] != "random" else "random_same_size",
            "repetition_id": repetition_id,
            "outer_fold": outer_fold,
            "model": model.name,
            "n_features": design["n_features"],
            "input_feature_count": design["input_feature_count"],
            "dropped_constant_count": design["dropped_constant_count"],
            "pca_components": design["pca_components"],
            "pca_requested_components": design["pca_requested_components"],
            "selected_feature_source": design["selected_feature_source"],
            "random_seed": random_seed,
        }
        metric_rows.append({**base, **metric_dict(y[test_idx], pred)})
        hyper_rows.append(
            {**base, "best_params": json.dumps(tuning["best_params"]), "inner_macro_f1": tuning["inner_macro_f1"]}
        )
        for sample_id, true, pred_label in zip(data.loc[test_idx, "sample_id"], y[test_idx], pred):
            pred_rows.append(
                {**base, "sample_id": sample_id, "true_class": int(true), "predicted_class": int(pred_label)}
            )
    return metric_rows, pred_rows, hyper_rows


def process_classification_results() -> None:
    ensure_dirs()
    metrics = pd.read_csv(CLASS_RAW_DIR / "classification_fold_metrics.csv")
    group_cols = ["section", "condition", "feature_set_type", "model"]
    summary = metrics.groupby(group_cols, dropna=False)[METRICS + ["n_features"]].agg(["mean", "std"]).reset_index()
    summary.columns = ["_".join([str(c) for c in col if c]) for col in summary.columns]
    summary.to_csv(CLASS_PROCESSED_DIR / "classification_metric_repeat_level_summary.csv", index=False)
    fold_summary = (
        metrics.groupby(group_cols + ["outer_fold"], dropna=False)[METRICS + ["n_features"]].mean().reset_index()
    )
    fold_summary.to_csv(CLASS_PROCESSED_DIR / "classification_fold_summary.csv", index=False)
    fold_collapsed = metrics.copy()
    random_mask = fold_collapsed["feature_set_type"] == "random_same_size"
    non_random_fold = fold_collapsed[~random_mask].copy()
    random_fold = (
        fold_collapsed[random_mask]
        .groupby(group_cols + ["outer_fold"], dropna=False)[METRICS + ["n_features"]]
        .mean()
        .reset_index()
    )
    fold_collapsed = pd.concat(
        [non_random_fold[group_cols + ["outer_fold"] + METRICS + ["n_features"]], random_fold], ignore_index=True
    )
    model_counts = fold_collapsed.groupby(["section", "condition", "feature_set_type", "outer_fold"])["model"].nunique()
    if not (model_counts == len(CLASSIFICATION_MODELS)).all():
        raise ValueError("Every fold-collapsed condition must contain all five classification models")
    n_feature_counts = fold_collapsed.groupby(["section", "condition", "feature_set_type", "outer_fold"])[
        "n_features"
    ].nunique()
    if not (n_feature_counts == 1).all():
        raise ValueError("Feature counts must be identical across models before within-fold model averaging")
    fold_collapsed.to_csv(CLASS_PROCESSED_DIR / "classification_fold_collapsed_summary.csv", index=False)
    collapsed_summary = (
        fold_collapsed.groupby(group_cols, dropna=False)[METRICS + ["n_features"]].agg(["mean", "std"]).reset_index()
    )
    collapsed_summary.columns = ["_".join([str(c) for c in col if c]) for col in collapsed_summary.columns]
    collapsed_summary.to_csv(CLASS_PROCESSED_DIR / "classification_metric_fold_collapsed_summary.csv", index=False)
    collapsed_summary.to_csv(CLASS_PROCESSED_DIR / "classification_metric_summary.csv", index=False)
    collapsed_summary.to_csv(TABLE_DIR / "classification_metric_summary.csv", index=False)
    intra_delta_rows = []
    for group in GROUP_ORDER:
        original_condition = f"{group}_original"
        for comparison_condition, comparison_label in [
            (f"{group}_decorrelated", "Decorrelated - Original"),
            (f"{group}_random_same_size", "Random same-size - Original"),
        ]:
            original = fold_collapsed[fold_collapsed["condition"] == original_condition]
            comparison = fold_collapsed[fold_collapsed["condition"] == comparison_condition]
            merged = comparison.merge(
                original[["outer_fold", "model", "macro_f1"]],
                on=["outer_fold", "model"],
                how="left",
                suffixes=("", "_original"),
            )
            for _, row in merged.iterrows():
                intra_delta_rows.append(
                    {
                        "feature_category": group,
                        "comparison": comparison_label,
                        "condition": comparison_condition,
                        "baseline_condition": original_condition,
                        "feature_set_type": row["feature_set_type"],
                        "outer_fold": row["outer_fold"],
                        "model": row["model"],
                        "macro_f1": row["macro_f1"],
                        "baseline_macro_f1": row["macro_f1_original"],
                        "delta_macro_f1": row["macro_f1"] - row["macro_f1_original"],
                        "n_features": row["n_features"],
                    }
                )
    intra_delta = pd.DataFrame(intra_delta_rows)
    intra_delta.to_csv(CLASS_PROCESSED_DIR / "intra_group_delta_macro_f1_fold.csv", index=False)
    if not intra_delta.empty:
        intra_delta_summary = intra_delta.groupby(
            ["feature_category", "comparison", "condition", "feature_set_type", "model"], as_index=False
        ).agg(
            delta_macro_f1_mean=("delta_macro_f1", "mean"),
            delta_macro_f1_std=("delta_macro_f1", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            baseline_macro_f1_mean=("baseline_macro_f1", "mean"),
            n_features_mean=("n_features", "mean"),
            n_outer_folds=("outer_fold", "nunique"),
        )
        intra_delta_summary.to_csv(CLASS_PROCESSED_DIR / "intra_group_delta_macro_f1_summary.csv", index=False)
    intra_model_averaged_rows = []
    intra_aggregation = (
        "random repeats within fold; paired delta by model; models averaged within fold; mean/SD across outer folds"
    )
    for group in GROUP_ORDER:
        original_condition = f"{group}_original"
        for comparison_condition, comparison_label in [
            (f"{group}_decorrelated", "Decorrelated - Original"),
            (f"{group}_random_same_size", "Random same-size - Original"),
        ]:
            original = fold_collapsed[fold_collapsed["condition"] == original_condition]
            comparison = fold_collapsed[fold_collapsed["condition"] == comparison_condition]
            merged = comparison.merge(
                original[["outer_fold", "model"] + PRIMARY_CLASSIFICATION_METRICS],
                on=["outer_fold", "model"],
                how="left",
                suffixes=("", "_original"),
                validate="one_to_one",
            )
            if merged[[f"{metric}_original" for metric in PRIMARY_CLASSIFICATION_METRICS]].isna().any().any():
                raise ValueError(f"Missing original-category baseline rows for {comparison_condition}")
            for metric in PRIMARY_CLASSIFICATION_METRICS:
                metric_fold = (
                    merged.assign(
                        delta_score=lambda x: x[metric] - x[f"{metric}_original"],
                        score=lambda x: x[metric],
                        baseline_score=lambda x: x[f"{metric}_original"],
                    )
                    .groupby("outer_fold", as_index=False)
                    .agg(
                        delta_score=("delta_score", "mean"),
                        score=("score", "mean"),
                        baseline_score=("baseline_score", "mean"),
                        n_features=("n_features", "mean"),
                        n_models=("model", "nunique"),
                    )
                )
                for _, row in metric_fold.iterrows():
                    intra_model_averaged_rows.append(
                        {
                            "feature_category": group,
                            "comparison": comparison_label,
                            "condition": comparison_condition,
                            "baseline_condition": original_condition,
                            "feature_set_type": comparison["feature_set_type"].iloc[0],
                            "metric": metric,
                            "outer_fold": int(row["outer_fold"]),
                            "delta_score": row["delta_score"],
                            "score": row["score"],
                            "baseline_score": row["baseline_score"],
                            "n_features": row["n_features"],
                            "n_models": int(row["n_models"]),
                            "aggregation": intra_aggregation,
                        }
                    )
    intra_model_averaged_fold = pd.DataFrame(intra_model_averaged_rows)
    intra_model_averaged_fold.to_csv(CLASS_PROCESSED_DIR / "intra_group_delta_model_averaged_fold.csv", index=False)
    intra_model_averaged_summary = intra_model_averaged_fold.groupby(
        ["feature_category", "comparison", "condition", "baseline_condition", "feature_set_type", "metric"],
        as_index=False,
    ).agg(
        delta_mean=("delta_score", "mean"),
        delta_std=("delta_score", "std"),
        score_mean=("score", "mean"),
        baseline_score_mean=("baseline_score", "mean"),
        n_features_mean=("n_features", "mean"),
        n_models=("n_models", "min"),
        n_outer_folds=("outer_fold", "nunique"),
    )
    intra_model_averaged_summary["aggregation"] = intra_aggregation
    intra_model_averaged_summary.to_csv(
        CLASS_PROCESSED_DIR / "intra_group_delta_model_averaged_summary.csv", index=False
    )
    full_feature_comparisons = [
        ("D_intra", "D_intra - G_all", "intra", "decorrelated"),
        ("D_intra_random_same_size", "D_intra random same-size - G_all", "intra", "random_same_size"),
        ("PCA_D_intra", "PCA_D_intra - G_all", "intra", "pca"),
        ("D_all", "D_all - G_all", "global", "decorrelated"),
        ("D_all_random_same_size", "D_all random same-size - G_all", "global", "random_same_size"),
        ("PCA_D_all", "PCA_D_all - G_all", "global", "pca"),
    ]
    full_baseline = fold_collapsed[
        (fold_collapsed["section"] == "full_feature") & (fold_collapsed["condition"] == "G_all")
    ]
    full_delta_rows = []
    full_aggregation = (
        "random repeats within fold; paired delta by model versus G_all; "
        "models averaged within fold; mean/SD across outer folds"
    )
    for comparison_condition, comparison_label, decorrelation_scope, method_family in full_feature_comparisons:
        comparison = fold_collapsed[
            (fold_collapsed["section"] == "full_feature") & (fold_collapsed["condition"] == comparison_condition)
        ]
        merged = comparison.merge(
            full_baseline[["outer_fold", "model"] + PRIMARY_CLASSIFICATION_METRICS],
            on=["outer_fold", "model"],
            how="left",
            suffixes=("", "_baseline"),
            validate="one_to_one",
        )
        if (
            merged.empty
            or merged[[f"{metric}_baseline" for metric in PRIMARY_CLASSIFICATION_METRICS]].isna().any().any()
        ):
            raise ValueError(f"Missing G_all baseline rows for {comparison_condition}")
        for metric in PRIMARY_CLASSIFICATION_METRICS:
            metric_fold = (
                merged.assign(
                    delta_score=lambda x: x[metric] - x[f"{metric}_baseline"],
                    score=lambda x: x[metric],
                    baseline_score=lambda x: x[f"{metric}_baseline"],
                )
                .groupby("outer_fold", as_index=False)
                .agg(
                    delta_score=("delta_score", "mean"),
                    score=("score", "mean"),
                    baseline_score=("baseline_score", "mean"),
                    n_features=("n_features", "mean"),
                    n_models=("model", "nunique"),
                )
            )
            for _, row in metric_fold.iterrows():
                full_delta_rows.append(
                    {
                        "comparison": comparison_label,
                        "condition": comparison_condition,
                        "baseline_condition": "G_all",
                        "decorrelation_scope": decorrelation_scope,
                        "method_family": method_family,
                        "feature_set_type": comparison["feature_set_type"].iloc[0],
                        "metric": metric,
                        "outer_fold": int(row["outer_fold"]),
                        "delta_score": row["delta_score"],
                        "score": row["score"],
                        "baseline_score": row["baseline_score"],
                        "n_features": row["n_features"],
                        "n_models": int(row["n_models"]),
                        "aggregation": full_aggregation,
                    }
                )
    full_delta_fold = pd.DataFrame(full_delta_rows)
    full_delta_fold.to_csv(CLASS_PROCESSED_DIR / "full_feature_delta_model_averaged_fold.csv", index=False)
    full_delta_summary = full_delta_fold.groupby(
        [
            "comparison",
            "condition",
            "baseline_condition",
            "decorrelation_scope",
            "method_family",
            "feature_set_type",
            "metric",
        ],
        as_index=False,
    ).agg(
        delta_mean=("delta_score", "mean"),
        delta_std=("delta_score", "std"),
        score_mean=("score", "mean"),
        baseline_score_mean=("baseline_score", "mean"),
        n_features_mean=("n_features", "mean"),
        n_models=("n_models", "min"),
        n_outer_folds=("outer_fold", "nunique"),
    )
    full_delta_summary["aggregation"] = full_aggregation
    full_delta_summary.to_csv(CLASS_PROCESSED_DIR / "full_feature_delta_model_averaged_summary.csv", index=False)
    threshold_collapsed = fold_collapsed[fold_collapsed["section"] == "threshold_sensitivity"].copy()
    if not threshold_collapsed.empty:
        extracted = threshold_collapsed["condition"].str.extract(r"(D_intra|D_all)_tau_([0-9.]+)")
        threshold_collapsed["threshold_scope"] = extracted[0]
        threshold_collapsed["threshold"] = extracted[1].astype(float)
        threshold_collapsed["method_family"] = threshold_collapsed["feature_set_type"].replace(
            {"decorrelated": "decorrelated", "random_same_size": "random_same_size", "pca": "pca"}
        )
        threshold_summary = threshold_collapsed.groupby(
            ["threshold_scope", "threshold", "method_family", "feature_set_type", "condition", "model"], as_index=False
        )[PRIMARY_CLASSIFICATION_METRICS + ["n_features"]].agg(["mean", "std"])
        threshold_summary.columns = ["_".join([str(c) for c in col if c]) for col in threshold_summary.columns]
        for metric in PRIMARY_CLASSIFICATION_METRICS:
            threshold_summary[f"{metric}_std"] = threshold_summary[f"{metric}_std"].fillna(0.0)
            threshold_summary[f"{metric}_ribbon_lower"] = np.maximum(
                0.0, threshold_summary[f"{metric}_mean"] - threshold_summary[f"{metric}_std"]
            )
            threshold_summary[f"{metric}_ribbon_upper"] = np.minimum(
                1.0, threshold_summary[f"{metric}_mean"] + threshold_summary[f"{metric}_std"]
            )
        threshold_summary.to_csv(CLASS_PROCESSED_DIR / "threshold_sensitivity_fold_collapsed_summary.csv", index=False)
        threshold_model_fold_base = threshold_collapsed.groupby(
            ["threshold_scope", "threshold", "method_family", "feature_set_type", "condition", "outer_fold"],
            as_index=False,
        ).agg(
            accuracy=("accuracy", "mean"),
            macro_f1=("macro_f1", "mean"),
            adjacent_accuracy=("adjacent_accuracy", "mean"),
            n_features=("n_features", "mean"),
            n_models=("model", "nunique"),
        )
        threshold_model_averaged_fold = threshold_model_fold_base.melt(
            id_vars=[
                "threshold_scope",
                "threshold",
                "method_family",
                "feature_set_type",
                "condition",
                "outer_fold",
                "n_features",
                "n_models",
            ],
            value_vars=PRIMARY_CLASSIFICATION_METRICS,
            var_name="metric",
            value_name="score",
        )
        threshold_aggregation = "random repeats within fold; models averaged within fold; mean/SD across outer folds"
        threshold_model_averaged_fold["aggregation"] = threshold_aggregation
        threshold_model_averaged_fold.to_csv(
            CLASS_PROCESSED_DIR / "threshold_sensitivity_model_averaged_fold.csv", index=False
        )
        threshold_model_averaged_summary = threshold_model_averaged_fold.groupby(
            ["threshold_scope", "threshold", "method_family", "feature_set_type", "condition", "metric"], as_index=False
        ).agg(
            mean_score=("score", "mean"),
            sd_score=("score", "std"),
            n_features_mean=("n_features", "mean"),
            n_features_std=("n_features", "std"),
            n_models=("n_models", "min"),
            n_outer_folds=("outer_fold", "nunique"),
        )
        threshold_model_averaged_summary["ribbon_lower"] = np.maximum(
            0.0, threshold_model_averaged_summary["mean_score"] - threshold_model_averaged_summary["sd_score"]
        )
        threshold_model_averaged_summary["ribbon_upper"] = np.minimum(
            1.0, threshold_model_averaged_summary["mean_score"] + threshold_model_averaged_summary["sd_score"]
        )
        threshold_model_averaged_summary["aggregation"] = threshold_aggregation
        threshold_model_averaged_summary.to_csv(
            CLASS_PROCESSED_DIR / "threshold_sensitivity_model_averaged_summary.csv", index=False
        )
    random_summary = (
        fold_collapsed[fold_collapsed["feature_set_type"] == "random_same_size"]
        .groupby(group_cols, dropna=False)[METRICS + ["n_features"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    random_summary.columns = ["_".join([str(c) for c in col if c]) for col in random_summary.columns]
    random_summary.to_csv(CLASS_PROCESSED_DIR / "random_control_metric_summary.csv", index=False)
    pca_summary = (
        metrics[metrics["feature_set_type"] == "pca"]
        .groupby(group_cols, dropna=False)[METRICS + ["n_features"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    pca_summary.columns = ["_".join([str(c) for c in col if c]) for col in pca_summary.columns]
    pca_summary.to_csv(CLASS_PROCESSED_DIR / "pca_metric_summary.csv", index=False)
    if (CLASS_RAW_DIR / "pca_component_artifacts.csv").exists():
        pca = pd.read_csv(CLASS_RAW_DIR / "pca_component_artifacts.csv")
        pca.groupby(["section", "condition", "outer_fold"], as_index=False).agg(
            requested_components=("requested_components", "first"),
            effective_components=("effective_components", "first"),
            input_feature_count=("input_feature_count", "first"),
            dropped_constant_count=("dropped_constant_count", "first"),
            cumulative_explained_variance_ratio=("cumulative_explained_variance_ratio", "max"),
        ).to_csv(CLASS_PROCESSED_DIR / "pca_component_summary.csv", index=False)
    if (DECORR_DIR / "decorrelation_manifest.csv").exists():
        decor = pd.read_csv(DECORR_DIR / "decorrelation_manifest.csv")
        decor[decor["split_kind"] == "outer"].groupby(["section", "condition"], as_index=False).agg(
            selected_feature_count_mean=("selected_feature_count", "mean"),
            selected_feature_count_std=("selected_feature_count", "std"),
            removed_feature_count_mean=("removed_feature_count", "mean"),
            removed_feature_count_std=("removed_feature_count", "std"),
        ).to_csv(CLASS_PROCESSED_DIR / "retained_feature_count_summary.csv", index=False)
        frequency_rows = []
        for _, row in decor[decor["split_kind"] == "outer"].iterrows():
            selected_path = RESULTS_DIR / row["artifact_dir"] / "selected_features.csv"
            if selected_path.exists():
                selected = pd.read_csv(selected_path)
                for feature in selected["feature"]:
                    frequency_rows.append(
                        {
                            "section": row["section"],
                            "condition": row["condition"],
                            "outer_fold": row["outer_fold"],
                            "feature": feature,
                            "feature_category": feature_category(feature),
                        }
                    )
        if frequency_rows:
            freq = pd.DataFrame(frequency_rows)
            freq.groupby(["section", "condition", "feature", "feature_category"], as_index=False).agg(
                selected_fold_count=("outer_fold", "nunique")
            ).assign(selection_frequency=lambda x: x["selected_fold_count"] / OUTER_FOLDS).to_csv(
                CLASS_PROCESSED_DIR / "selected_feature_frequency.csv", index=False
            )


def save_pub(fig: mpl.figure.Figure, stem: str) -> None:
    for suffix in ["png", "pdf", "svg"]:
        dpi = 600 if suffix == "png" else None
        fig.savefig(FIGURE_DIR / f"{stem}.{suffix}", bbox_inches="tight", dpi=dpi)
    plt.close(fig)


def preserve_tight_bbox_width(fig: mpl.figure.Figure, right: float = 1.0) -> None:
    """Keep tight export from trimming below the intended double-column width."""

    fig.add_artist(
        mpl.lines.Line2D(
            [0.0, right],
            [0.0, 0.0],
            transform=fig.transFigure,
            color="white",
            linewidth=0.1,
            solid_capstyle="butt",
            clip_on=False,
        )
    )


def write_source(stem: str, frame: pd.DataFrame) -> None:
    frame.to_csv(FIGURE_DIR / f"{stem}_source.csv", index=False)


def remove_figure_artifacts(stem: str) -> None:
    for suffix in ["png", "pdf", "svg"]:
        (FIGURE_DIR / f"{stem}.{suffix}").unlink(missing_ok=True)
    (FIGURE_DIR / f"{stem}_source.csv").unlink(missing_ok=True)


def remove_numbered_figure_artifacts(*figure_numbers: int) -> None:
    for figure_number in figure_numbers:
        for path in FIGURE_DIR.glob(f"fig{figure_number:02d}_*"):
            if path.is_file():
                path.unlink()


CORRELATION_CATEGORY_COLORS = {
    "color": "#4C78A8",
    "texture": "#72B7B2",
    "morph": "#59A14F",
    "velocity": "#F28E2B",
    "stability": "#B07AA1",
}

CORRELATION_CATEGORY_PAIR_COLORS = {
    "color-texture": "#4C78A8",
    "color-morph": "#72B7B2",
    "color-velocity": "#59A14F",
    "color-stability": "#F28E2B",
    "texture-morph": "#B07AA1",
    "texture-velocity": "#9D755D",
    "texture-stability": "#E15759",
    "morph-velocity": "#BAB0AC",
    "morph-stability": "#EDC948",
    "velocity-stability": "#8CD17D",
}

CORRELATION_METHOD_ORDER = ["pearson", "spearman", "nmi"]
CORRELATION_METHOD_LABELS = {"pearson": "Pearson", "spearman": "Spearman", "nmi": "NMI"}
CORRELATION_METHOD_COLORS = {"pearson": "#4C78A8", "spearman": "#F28E2B", "nmi": "#59A14F"}
NEUTRAL_BOX_COLOR = "#D9D9D9"
NEUTRAL_EDGE_COLOR = "#4D4D4D"
GRID_COLOR = "#E6E6E6"
ASH_INTERVAL_COLORS = [
    "#4C78A8",
    "#72B7B2",
    "#59A14F",
    "#F28E2B",
    "#B07AA1",
    "#9D755D",
    "#E15759",
    "#BAB0AC",
]
CV_ROLE_COLORS = {"train": "#D9D9D9", "test": "#1399A9", "validation": "#244FDB", "outer_test": "#8A8A8A"}


def category_legend_handles() -> list[mpl.patches.Patch]:
    return [
        mpl.patches.Patch(
            facecolor=CORRELATION_CATEGORY_COLORS[category],
            edgecolor=NEUTRAL_EDGE_COLOR,
            linewidth=0.45,
            label=category,
        )
        for category in GROUP_ORDER
    ]


def set_association_axis(ax: mpl.axes.Axes) -> None:
    ax.set_ylim(-0.02, 1.02)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.axhline(0, color="#8A8A8A", linewidth=0.6, zorder=0)
    ax.axhline(1, color="#8A8A8A", linewidth=0.6, zorder=0)


def format_pub_axis(ax: mpl.axes.Axes, grid_axis: str | None = "x") -> None:
    sns.despine(ax=ax)
    ax.tick_params(axis="both", width=0.6, length=2.5, color="#333333")
    for spine in ax.spines.values():
        spine.set_linewidth(0.7)
        spine.set_color("#333333")
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID_COLOR, linewidth=0.35, zorder=0)
    else:
        ax.grid(False)


def set_association_xaxis(ax: mpl.axes.Axes) -> None:
    ax.set_xlim(-0.02, 1.02)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.axvline(0, color="#8A8A8A", linewidth=0.6, zorder=0)
    ax.axvline(1, color="#8A8A8A", linewidth=0.6, zorder=0)
    format_pub_axis(ax, grid_axis="x")


def bounded_errors(center: pd.Series, spread: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    centers = center.astype(float).to_numpy()
    spreads = spread.fillna(0.0).astype(float).to_numpy()
    lower = np.minimum(spreads, np.maximum(centers, 0.0))
    upper = np.minimum(spreads, np.maximum(1.0 - centers, 0.0))
    return lower, upper


def add_panel_label(ax: mpl.axes.Axes, label: str) -> None:
    ax.text(-0.10, 1.025, label, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="right")


def ash_interval_distribution_source(data: pd.DataFrame) -> pd.DataFrame:
    counts = data["ash_class"].astype(int).value_counts()
    ordered_classes = (
        counts.rename_axis("ash_class")
        .reset_index(name="n_samples")
        .sort_values(["n_samples", "ash_class"], ascending=[False, True])["ash_class"]
        .astype(int)
        .tolist()
    )
    total = int(counts.sum())
    small_threshold = max(4, int(math.ceil(0.06 * total)))
    rows = []
    for plot_order, ash_class in enumerate(ordered_classes, 1):
        n_samples = int(counts.loc[ash_class])
        rows.append(
            {
                "ash_class": int(ash_class),
                "interval_label": f"Ash {int(ash_class)}",
                "n_samples": n_samples,
                "percentage": 100.0 * n_samples / total,
                "plot_order": plot_order,
                "explode": 0.10 if n_samples <= small_threshold else 0.0,
                "color": ASH_INTERVAL_COLORS[(plot_order - 1) % len(ASH_INTERVAL_COLORS)],
            }
        )
    return pd.DataFrame(
        rows, columns=["ash_class", "interval_label", "n_samples", "percentage", "plot_order", "explode", "color"]
    )


def _anonymized_group_map(data: pd.DataFrame) -> dict[str, str]:
    groups = sorted(data["operating_instance"].astype(str).unique())
    return {group: f"G{index:02d}" for index, group in enumerate(groups, 1)}


def _split_with_groups(data: pd.DataFrame, split: pd.DataFrame) -> pd.DataFrame:
    return split.merge(
        data[["sample_id", "operating_instance"]],
        on="sample_id",
        how="left",
        validate="many_to_one",
    )


def grouped_cv_design_source(
    data: pd.DataFrame,
    outer: pd.DataFrame,
    inner: pd.DataFrame,
    representative_outer_fold: int = 1,
) -> pd.DataFrame:
    group_map = _anonymized_group_map(data)
    group_order = {label: index for index, label in enumerate(sorted(group_map.values()), 1)}
    group_sizes = data.groupby("operating_instance")["sample_id"].nunique().to_dict()
    rows: list[dict[str, Any]] = []

    outer_joined = _split_with_groups(data, outer)
    if outer_joined["operating_instance"].isna().any():
        raise AssertionError("outer split contains unknown sample identifiers")
    for (outer_fold, group), part in outer_joined.groupby(["outer_fold", "operating_instance"], sort=True):
        roles = sorted(part["role"].astype(str).unique())
        if len(roles) != 1:
            raise AssertionError(f"outer fold {outer_fold} leaks operating instance {group}")
        label = group_map[str(group)]
        rows.append(
            {
                "panel": "outer",
                "outer_fold": int(outer_fold),
                "inner_fold": np.nan,
                "group_label": label,
                "role": roles[0],
                "n_samples": int(part["sample_id"].nunique()),
                "group_order": group_order[label],
            }
        )

    outer_test_groups = set(
        outer_joined[(outer_joined["outer_fold"] == representative_outer_fold) & (outer_joined["role"] == "test")][
            "operating_instance"
        ].astype(str)
    )
    inner_joined = _split_with_groups(data, inner[inner["outer_fold"] == representative_outer_fold])
    if inner_joined["operating_instance"].isna().any():
        raise AssertionError("inner split contains unknown sample identifiers")
    for inner_fold in sorted(inner_joined["inner_fold"].dropna().astype(int).unique()):
        fold_part = inner_joined[inner_joined["inner_fold"] == inner_fold]
        for group in sorted(group_map):
            label = group_map[group]
            if group in outer_test_groups:
                rows.append(
                    {
                        "panel": "inner",
                        "outer_fold": int(representative_outer_fold),
                        "inner_fold": int(inner_fold),
                        "group_label": label,
                        "role": "outer_test",
                        "n_samples": int(group_sizes[group]),
                        "group_order": group_order[label],
                    }
                )
                continue
            group_part = fold_part[fold_part["operating_instance"].astype(str) == group]
            roles = sorted(group_part["role"].astype(str).unique())
            if len(roles) != 1:
                raise AssertionError(f"inner fold {inner_fold} leaks operating instance {group}")
            rows.append(
                {
                    "panel": "inner",
                    "outer_fold": int(representative_outer_fold),
                    "inner_fold": int(inner_fold),
                    "group_label": label,
                    "role": roles[0],
                    "n_samples": int(group_part["sample_id"].nunique()),
                    "group_order": group_order[label],
                }
            )

    result = pd.DataFrame(
        rows,
        columns=["panel", "outer_fold", "inner_fold", "group_label", "role", "n_samples", "group_order"],
    )
    result["panel_order"] = result["panel"].map({"outer": 1, "inner": 2})
    result = result.sort_values(["panel_order", "outer_fold", "inner_fold", "group_order"], na_position="first")
    return result.drop(columns="panel_order")


def plot_ash_interval_pie(data: pd.DataFrame, stem: str) -> dict[str, Any]:
    source = ash_interval_distribution_source(data)
    labels = [
        f"{row.interval_label}\n{row.n_samples} ({row.percentage:.1f}%)" for row in source.itertuples(index=False)
    ]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    wedges, _ = ax.pie(
        source["n_samples"],
        colors=source["color"],
        explode=source["explode"],
        startangle=2,
        counterclock=True,
        wedgeprops={"linewidth": 0.55, "edgecolor": "white"},
        radius=1.0,
    )
    label_positions: list[tuple[float, float, int]] = []
    for index, wedge in enumerate(wedges):
        theta = math.radians((wedge.theta1 + wedge.theta2) / 2.0)
        label_positions.append((math.cos(theta), math.sin(theta), index))

    right_labels = sorted([item for item in label_positions if item[0] >= 0], key=lambda item: item[1])
    if len(right_labels) > 1:
        spread = np.linspace(-0.82, 0.82, len(right_labels))
        right_y = {index: float(y) for (_, _, index), y in zip(right_labels, spread)}
    else:
        right_y = {index: y for _, y, index in right_labels}

    for x_unit, y_unit, index in label_positions:
        side = 1 if x_unit >= 0 else -1
        y_text = right_y[index] if side == 1 else 1.18 * y_unit
        x_text = 1.42 * side if side == 1 else 1.23 * side
        ax.annotate(
            labels[index],
            xy=(1.02 * x_unit, 1.02 * y_unit),
            xytext=(x_text, y_text),
            ha="left" if side == 1 else "right",
            va="center",
            fontsize=6.5,
            arrowprops={
                "arrowstyle": "-",
                "color": NEUTRAL_EDGE_COLOR,
                "linewidth": 0.45,
                "shrinkA": 0,
                "shrinkB": 0,
                "connectionstyle": "arc3,rad=0.08" if side == 1 else "arc3,rad=0.0",
            },
        )
    ax.set(aspect="equal")
    ax.set_xlim(-1.55, 1.85)
    ax.set_ylim(-1.25, 1.25)
    ax.set_axis_off()
    add_panel_label(ax, "a")
    fig.tight_layout()
    preserve_tight_bbox_width(fig)
    save_pub(fig, stem)
    write_source(stem, source)
    return {
        "stem": stem,
        "conclusion": "Output-ash samples are concentrated in the middle ash intervals with sparse edge intervals.",
        "plot_type": "solid_exploded_ash_interval_pie",
        "panel_count": 1,
        "dimensions_inches": [7.2, 3.8],
        "source_rows": int(source.shape[0]),
        "privacy": "aggregate class counts only; no sample identifiers",
    }


def _cv_matrix(panel: pd.DataFrame, roles: list[str], row_column: str) -> tuple[np.ndarray, list[str], list[int]]:
    groups = panel.drop_duplicates("group_label").sort_values("group_order")["group_label"].tolist()
    rows = sorted(panel[row_column].dropna().astype(int).unique())
    role_codes = {role: index for index, role in enumerate(roles)}
    matrix = np.full((len(rows), len(groups)), np.nan)
    for row_index, row_value in enumerate(rows):
        part = panel[panel[row_column].astype(float) == float(row_value)]
        for group_index, group in enumerate(groups):
            role = str(part.loc[part["group_label"] == group, "role"].iloc[0])
            matrix[row_index, group_index] = role_codes[role]
    return matrix, groups, rows


def _draw_cv_matrix(
    ax: mpl.axes.Axes,
    panel: pd.DataFrame,
    roles: list[str],
    row_column: str,
    ylabel: str,
) -> tuple[list[str], list[int]]:
    matrix, groups, rows = _cv_matrix(panel, roles, row_column)
    for row_index in range(matrix.shape[0]):
        for group_index in range(matrix.shape[1]):
            role = roles[int(matrix[row_index, group_index])]
            ax.add_patch(
                mpl.patches.Rectangle(
                    (group_index - 0.5, row_index - 0.5),
                    1,
                    1,
                    facecolor=CV_ROLE_COLORS[role],
                    edgecolor="white",
                    linewidth=0.55,
                )
            )
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels(groups, rotation=90)
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels(rows)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="both", width=0.0, length=0, pad=1.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return groups, rows


def plot_grouped_cv_design(data: pd.DataFrame, outer: pd.DataFrame, inner: pd.DataFrame, stem: str) -> dict[str, Any]:
    representative_outer_fold = 1
    source = grouped_cv_design_source(data, outer, inner, representative_outer_fold=representative_outer_fold)
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(7.2, 4.6),
        gridspec_kw={"height_ratios": [1.0, 0.95], "hspace": 0.48},
    )
    outer_panel = source[source["panel"] == "outer"]
    inner_panel = source[source["panel"] == "inner"]

    outer_groups, outer_rows = _draw_cv_matrix(axes[0], outer_panel, ["train", "test"], "outer_fold", "Outer fold")
    axes[0].set_title("Grouped outer cross-validation")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", labelbottom=False)
    for row_index, outer_fold in enumerate(outer_rows):
        test = outer_panel[(outer_panel["outer_fold"] == outer_fold) & (outer_panel["role"] == "test")]
        axes[0].text(
            len(outer_groups) + 0.35,
            row_index,
            f"{int(test['n_samples'].sum())} samples / {test.shape[0]} groups",
            va="center",
            ha="left",
            fontsize=6.5,
            color=NEUTRAL_EDGE_COLOR,
        )
    axes[0].set_xlim(-0.5, len(outer_groups) + 4.6)
    add_panel_label(axes[0], "a")

    inner_groups, _ = _draw_cv_matrix(
        axes[1],
        inner_panel,
        ["train", "validation", "outer_test"],
        "inner_fold",
        "Inner fold",
    )
    axes[1].set_title("Nested tuning splits within outer fold 1")
    axes[1].set_xlabel("Anonymized operating instance")
    axes[1].text(
        len(inner_groups) + 0.35,
        1.0,
        "Outer test groups\nare not used\nfor tuning",
        va="center",
        ha="left",
        fontsize=6.5,
        color=NEUTRAL_EDGE_COLOR,
    )
    axes[1].set_xlim(-0.5, len(inner_groups) + 4.6)
    add_panel_label(axes[1], "b")

    legend_handles = [
        mpl.patches.Patch(facecolor=CV_ROLE_COLORS["train"], edgecolor="white", label="Train"),
        mpl.patches.Patch(facecolor=CV_ROLE_COLORS["test"], edgecolor="white", label="Outer test"),
        mpl.patches.Patch(facecolor=CV_ROLE_COLORS["validation"], edgecolor="white", label="Inner validation"),
        mpl.patches.Patch(facecolor=CV_ROLE_COLORS["outer_test"], edgecolor="white", label="Held out"),
    ]
    fig.legend(
        legend_handles,
        [handle.get_label() for handle in legend_handles],
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.005),
    )
    fig.subplots_adjust(left=0.07, right=0.91, top=0.92, bottom=0.19, hspace=0.55)
    preserve_tight_bbox_width(fig, right=0.96)
    save_pub(fig, stem)
    write_source(stem, source)
    return {
        "stem": stem,
        "conclusion": (
            "Grouped nested cross-validation keeps operating-instance cells together and separates tuning from outer "
            "testing."
        ),
        "plot_type": "grouped_nested_cross_validation_design_matrix",
        "panel_count": 2,
        "dimensions_inches": [7.2, 4.6],
        "source_rows": int(source.shape[0]),
        "representative_outer_fold": representative_outer_fold,
        "privacy": "anonymized group labels only; no sample identifiers",
    }


def plot_horizontal_box_panel(
    ax: mpl.axes.Axes,
    frame: pd.DataFrame,
    group_col: str,
    order: list[str],
    value_col: str,
    colors: dict[str, str],
    show_labels: bool,
    singleton_points: bool = False,
    display_labels: dict[str, str] | None = None,
) -> None:
    positions = np.arange(len(order))
    for position, group in enumerate(order):
        values = frame.loc[frame[group_col].astype(str) == group, value_col].dropna().astype(float).to_numpy()
        if values.size == 0:
            continue
        if singleton_points and values.size == 1:
            ax.scatter(
                values[0],
                position,
                marker="o",
                s=13,
                color=colors[group],
                edgecolor=NEUTRAL_EDGE_COLOR,
                linewidth=0.4,
                zorder=4,
            )
        else:
            artists = ax.boxplot(
                [values],
                positions=[position],
                vert=False,
                widths=0.56,
                patch_artist=True,
                manage_ticks=False,
                showfliers=True,
                boxprops={"linewidth": 0.65, "edgecolor": NEUTRAL_EDGE_COLOR},
                medianprops={"linewidth": 0.8, "color": "#222222"},
                whiskerprops={"linewidth": 0.65, "color": NEUTRAL_EDGE_COLOR},
                capprops={"linewidth": 0.65, "color": NEUTRAL_EDGE_COLOR},
                flierprops={
                    "marker": ".",
                    "markersize": 1.2,
                    "markerfacecolor": colors[group],
                    "markeredgecolor": colors[group],
                    "alpha": 0.45,
                },
            )
            artists["boxes"][0].set_facecolor(colors[group])
            artists["boxes"][0].set_alpha(0.72)
            ax.scatter(
                float(np.mean(values)),
                position,
                marker="D",
                s=9,
                color="#222222",
                edgecolor="white",
                linewidth=0.25,
                zorder=4,
            )
    ax.set_yticks(positions)
    labels = [display_labels.get(group, group) for group in order] if display_labels else order
    ax.set_yticklabels(labels if show_labels else [])
    ax.set_ylim(len(order) - 0.35, -0.65)
    set_association_xaxis(ax)


def plot_horizontal_distribution_panel(
    ax: mpl.axes.Axes,
    frame: pd.DataFrame,
    group_col: str,
    order: list[str],
    value_col: str,
    colors: dict[str, str],
) -> None:
    positions = np.arange(len(order))
    for position, group in enumerate(order):
        values = frame.loc[frame[group_col].astype(str) == group, value_col].dropna().astype(float).to_numpy()
        if values.size == 0:
            continue
        rng = np.random.default_rng(20260605 + position)
        jitter = np.clip(rng.normal(0.0, 0.085, size=values.size), -0.20, 0.20)
        ax.scatter(
            values,
            position + jitter,
            s=7,
            color=colors[group],
            edgecolor="none",
            alpha=0.32,
            zorder=1,
        )
        artists = ax.boxplot(
            [values],
            positions=[position],
            vert=False,
            widths=0.32,
            patch_artist=True,
            manage_ticks=False,
            showfliers=False,
            boxprops={"linewidth": 0.65, "edgecolor": NEUTRAL_EDGE_COLOR},
            medianprops={"linewidth": 0.8, "color": "#222222"},
            whiskerprops={"linewidth": 0.65, "color": NEUTRAL_EDGE_COLOR},
            capprops={"linewidth": 0.65, "color": NEUTRAL_EDGE_COLOR},
        )
        artists["boxes"][0].set_facecolor(colors[group])
        artists["boxes"][0].set_alpha(0.42)
        ax.scatter(
            float(np.mean(values)),
            position,
            marker="D",
            s=13,
            color="#222222",
            edgecolor="white",
            linewidth=0.3,
            zorder=4,
        )
    ax.set_yticks(positions)
    ax.set_yticklabels(order)
    ax.set_ylim(len(order) - 0.45, -0.55)
    set_association_xaxis(ax)


def adaptive_score_limits(frame: pd.DataFrame) -> tuple[float, float]:
    lower = float(frame["ribbon_lower"].min())
    upper = float(frame["ribbon_upper"].max())
    margin = max(0.03, 0.08 * max(upper - lower, 0.05))
    lower = max(0.0, math.floor((lower - margin) / 0.05) * 0.05)
    upper = min(1.0, math.ceil((upper + margin) / 0.05) * 0.05)
    if upper - lower < 0.10:
        center = (upper + lower) / 2
        lower = max(0.0, math.floor((center - 0.05) / 0.05) * 0.05)
        upper = min(1.0, math.ceil((center + 0.05) / 0.05) * 0.05)
    return round(lower, 2), round(upper, 2)


def classification_condition_label(condition: str) -> str:
    label = condition
    replacements = {
        "_original": " original",
        "_decorrelated": " D",
        "_random_same_size": " random",
        "D_intra": "D_intra",
        "D_all": "D_all",
        "G_all": "ALL",
        "PCA_": "PCA ",
        "_tau_": " tau=",
    }
    for old, new in replacements.items():
        label = label.replace(old, new)
    return label


def plot_classification_dot_grid(frame: pd.DataFrame, condition_order: list[str], stem: str) -> None:
    plot = frame.copy()
    plot = plot[plot["condition"].isin(condition_order)].copy()
    plot["condition"] = pd.Categorical(plot["condition"], categories=condition_order, ordered=True)
    plot["condition_label"] = plot["condition"].astype(str).map(classification_condition_label)
    plot["plot_order"] = (
        plot["condition"].astype(str).map({condition: idx + 1 for idx, condition in enumerate(condition_order)})
    )
    plot.sort_values(["plot_order", "model"], inplace=True)
    y_positions = np.arange(len(condition_order))
    offsets = np.linspace(-0.26, 0.26, len(CLASSIFICATION_MODELS))
    fig_height = max(2.8, 0.28 * len(condition_order) + 0.8)
    fig, axes = plt.subplots(1, 3, figsize=(7.1, fig_height), sharey=True)
    for ax, metric in zip(axes, PRIMARY_CLASSIFICATION_METRICS):
        for offset, model in zip(offsets, CLASSIFICATION_MODELS):
            part = plot[plot["model"] == model].set_index("condition").reindex(condition_order).reset_index()
            x = part[f"{metric}_mean"].astype(float)
            lower, upper = bounded_errors(x, part[f"{metric}_std"])
            ax.errorbar(
                x,
                y_positions + offset,
                xerr=np.vstack([lower, upper]),
                fmt=CLASSIFICATION_MODEL_MARKERS[model],
                markersize=3.2,
                markerfacecolor=CLASSIFICATION_MODEL_COLORS[model],
                markeredgecolor=NEUTRAL_EDGE_COLOR,
                markeredgewidth=0.3,
                ecolor=NEUTRAL_EDGE_COLOR,
                elinewidth=0.55,
                capsize=1.6,
                capthick=0.55,
                label=model if metric == PRIMARY_CLASSIFICATION_METRICS[0] else None,
            )
        ax.set_xlim(0, 1.02)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_title(metric.replace("_", " "))
        ax.set_xlabel("Mean score")
        format_pub_axis(ax, grid_axis="x")
    axes[0].set_yticks(y_positions)
    axes[0].set_yticklabels([classification_condition_label(c) for c in condition_order])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            title="",
            loc="lower center",
            bbox_to_anchor=(0.5, -0.005),
            ncol=len(CLASSIFICATION_MODELS),
            handlelength=1.0,
        )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save_pub(fig, stem)
    source_cols = [
        "section",
        "condition",
        "condition_label",
        "feature_set_type",
        "model",
        "plot_order",
        "n_features_mean",
        "n_features_std",
    ]
    for metric in PRIMARY_CLASSIFICATION_METRICS:
        source_cols.extend([f"{metric}_mean", f"{metric}_std"])
    write_source(stem, plot[[col for col in source_cols if col in plot.columns]])


def plot_intra_model_averaged_deltas(frame: pd.DataFrame, stem: str) -> None:
    plot = frame.copy()
    comparison_order = ["Decorrelated - Original", "Random same-size - Original"]
    plot["comparison"] = pd.Categorical(plot["comparison"], categories=comparison_order, ordered=True)
    plot["feature_category"] = pd.Categorical(plot["feature_category"], categories=GROUP_ORDER, ordered=True)
    plot["plot_type"] = "model_averaged_delta_dot_whisker"
    plot["panel_count"] = 3
    plot["reference_delta"] = 0.0
    plot["plot_order"] = (
        plot["feature_category"].astype(str).map({group: idx + 1 for idx, group in enumerate(GROUP_ORDER)})
    )
    max_abs = float((plot["delta_mean"].abs() + plot["delta_std"].fillna(0.0)).max())
    limit = max(0.08, math.ceil((max_abs + 0.015) / 0.02) * 0.02)
    comparison_offsets = {"Decorrelated - Original": -0.12, "Random same-size - Original": 0.12}
    y_positions = np.arange(len(GROUP_ORDER))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0), sharex=True, sharey=True)
    for ax, metric in zip(axes, PRIMARY_CLASSIFICATION_METRICS):
        metric_part = plot[plot["metric"] == metric]
        for comparison in comparison_order:
            part = (
                metric_part[metric_part["comparison"].astype(str) == comparison]
                .set_index("feature_category")
                .reindex(GROUP_ORDER)
                .reset_index()
            )
            ax.errorbar(
                part["delta_mean"],
                y_positions + comparison_offsets[comparison],
                xerr=part["delta_std"].fillna(0.0),
                fmt=INTRA_COMPARISON_MARKERS[comparison],
                markersize=3.8,
                markerfacecolor=INTRA_COMPARISON_COLORS[comparison],
                markeredgecolor=NEUTRAL_EDGE_COLOR,
                markeredgewidth=0.35,
                ecolor=INTRA_COMPARISON_COLORS[comparison],
                elinewidth=0.65,
                capsize=1.8,
                capthick=0.65,
                label=comparison if metric == PRIMARY_CLASSIFICATION_METRICS[0] else None,
            )
        ax.axvline(0, color="#333333", linewidth=0.75, zorder=0)
        ax.set_xlim(-limit, limit)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
        ax.set_title(PRIMARY_CLASSIFICATION_METRIC_LABELS[metric])
        ax.set_xlabel("Delta relative to original")
        format_pub_axis(ax, grid_axis="x")
        add_panel_label(ax, "abc"[PRIMARY_CLASSIFICATION_METRICS.index(metric)])
    axes[0].set_yticks(y_positions)
    axes[0].set_yticklabels(GROUP_ORDER)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, title="", loc="lower center", bbox_to_anchor=(0.5, -0.01), ncol=2, handlelength=1.0)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    save_pub(fig, stem)
    source_index = [
        "feature_category",
        "comparison",
        "condition",
        "baseline_condition",
        "feature_set_type",
        "plot_type",
        "panel_count",
        "reference_delta",
        "plot_order",
        "n_features_mean",
        "n_models",
        "n_outer_folds",
        "aggregation",
    ]
    source = plot.pivot(
        index=source_index,
        columns="metric",
        values=["delta_mean", "delta_std", "score_mean", "baseline_score_mean"],
    ).reset_index()
    source.columns = [
        column if isinstance(column, str) else (column[0] if not column[1] else f"{column[1]}_{column[0]}")
        for column in source.columns
    ]
    source.sort_values(["plot_order", "comparison"], inplace=True)
    write_source(stem, source)


def plot_threshold_model_averaged(frame: pd.DataFrame, threshold_scope: str, stem: str) -> None:
    plot = frame[frame["threshold_scope"] == threshold_scope].copy()
    family_order = ["decorrelated", "random_same_size", "pca"]
    family_labels = {"decorrelated": threshold_scope, "random_same_size": "Random same-size", "pca": "PCA"}
    plot["method_family"] = pd.Categorical(plot["method_family"], categories=family_order, ordered=True)
    plot["plot_type"] = "model_averaged_threshold_mean_sd_ribbon"
    plot["panel_count"] = 3
    plot["y_axis_lower"] = 0.0
    plot["y_axis_upper"] = 1.0
    plot["reference_threshold"] = PRIMARY_DECORRELATION_TAU
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharex=True, sharey=True)
    for ax, metric in zip(axes, PRIMARY_CLASSIFICATION_METRICS):
        metric_part = plot[plot["metric"] == metric]
        for family in family_order:
            part = metric_part[metric_part["method_family"].astype(str) == family].sort_values("threshold")
            if part.empty:
                continue
            x = part["threshold"].astype(float).to_numpy()
            mean = part["mean_score"].astype(float).to_numpy()
            lower = part["ribbon_lower"].astype(float).to_numpy()
            upper = part["ribbon_upper"].astype(float).to_numpy()
            color = METHOD_FAMILY_COLORS[family]
            ax.fill_between(
                x, lower, upper, color=color, alpha=0.10 if family != "random_same_size" else 0.08, linewidth=0
            )
            ax.plot(
                x,
                mean,
                color=color,
                marker=METHOD_FAMILY_MARKERS[family],
                markersize=3.2,
                linewidth=0.95,
                alpha=0.95 if family != "random_same_size" else 0.82,
                label=family_labels[family] if metric == PRIMARY_CLASSIFICATION_METRICS[0] else None,
            )
        ax.axvline(PRIMARY_DECORRELATION_TAU, color="#666666", linestyle="--", linewidth=0.65, zorder=0)
        ax.set_title(PRIMARY_CLASSIFICATION_METRIC_LABELS[metric])
        ax.set_xlabel("Decorrelation threshold")
        ax.set_ylim(0, 1)
        ax.set_xticks([0.05, 0.20, 0.40, 0.60, 0.80, 0.99])
        ax.tick_params(axis="x", labelrotation=45)
        format_pub_axis(ax, grid_axis="y")
    axes[0].set_ylabel("Model-averaged score")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, title="", loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=3, handlelength=1.2)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    save_pub(fig, stem)
    source_index = [
        "threshold_scope",
        "threshold",
        "method_family",
        "feature_set_type",
        "condition",
        "plot_type",
        "panel_count",
        "y_axis_lower",
        "y_axis_upper",
        "reference_threshold",
        "n_features_mean",
        "n_features_std",
        "n_models",
        "n_outer_folds",
        "aggregation",
    ]
    source = plot.pivot(
        index=source_index,
        columns="metric",
        values=["mean_score", "sd_score", "ribbon_lower", "ribbon_upper"],
    ).reset_index()
    source.columns = [
        column if isinstance(column, str) else (column[0] if not column[1] else f"{column[1]}_{column[0]}")
        for column in source.columns
    ]
    source.sort_values(["threshold", "method_family"], inplace=True)
    write_source(stem, source)


def plot_full_feature_model_averaged_deltas(frame: pd.DataFrame, stem: str) -> dict[str, Any]:
    comparison_order = [
        "D_intra - G_all",
        "D_intra random same-size - G_all",
        "PCA_D_intra - G_all",
        "D_all - G_all",
        "D_all random same-size - G_all",
        "PCA_D_all - G_all",
    ]
    display_labels = {
        "D_intra - G_all": "D_intra",
        "D_intra random same-size - G_all": "D_intra random",
        "PCA_D_intra - G_all": "PCA_D_intra",
        "D_all - G_all": "D_all",
        "D_all random same-size - G_all": "D_all random",
        "PCA_D_all - G_all": "PCA_D_all",
    }
    colors = {
        "D_intra - G_all": "#70AD75",
        "D_intra random same-size - G_all": "#C3C3C3",
        "PCA_D_intra - G_all": "#F3A65A",
        "D_all - G_all": "#2E7D5B",
        "D_all random same-size - G_all": "#7F7F7F",
        "PCA_D_all - G_all": "#D97706",
    }
    markers = {"decorrelated": "o", "random_same_size": "s", "pca": "^"}
    plot = frame.copy()
    plot["comparison"] = pd.Categorical(plot["comparison"], categories=comparison_order, ordered=True)
    plot["plot_order"] = (
        plot["comparison"].astype(str).map({value: idx + 1 for idx, value in enumerate(comparison_order)})
    )
    plot["comparison_color"] = plot["comparison"].astype(str).map(colors)
    plot["plot_type"] = "model_averaged_paired_delta_dot_whisker"
    plot["panel_count"] = 3
    plot["reference_delta"] = 0.0
    max_abs = float((plot["delta_mean"].abs() + plot["delta_std"].fillna(0.0)).max())
    limit = max(0.08, math.ceil((max_abs + 0.015) / 0.02) * 0.02)
    positions = np.arange(len(comparison_order))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.25), sharex=True)
    for panel_index, (ax, metric) in enumerate(zip(axes, PRIMARY_CLASSIFICATION_METRICS)):
        part = plot[plot["metric"] == metric].set_index("comparison").reindex(comparison_order).reset_index()
        for position, (_, row) in enumerate(part.iterrows()):
            ax.errorbar(
                row["delta_mean"],
                position,
                xerr=0.0 if pd.isna(row["delta_std"]) else row["delta_std"],
                fmt=markers[row["method_family"]],
                markersize=3.8,
                markerfacecolor=colors[str(row["comparison"])],
                markeredgecolor=NEUTRAL_EDGE_COLOR,
                markeredgewidth=0.35,
                ecolor=colors[str(row["comparison"])],
                elinewidth=0.7,
                capsize=1.8,
                capthick=0.7,
            )
        ax.axvline(0, color="#333333", linewidth=0.75, zorder=0)
        ax.set_xlim(-limit, limit)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
        ax.set_title(PRIMARY_CLASSIFICATION_METRIC_LABELS[metric])
        ax.set_xlabel("Delta relative to G_all")
        ax.set_yticks(positions)
        ax.set_yticklabels([display_labels[value] for value in comparison_order] if panel_index == 0 else [])
        ax.set_ylim(len(comparison_order) - 0.35, -0.65)
        format_pub_axis(ax, grid_axis="x")
        add_panel_label(ax, "abc"[panel_index])
    fig.tight_layout()
    save_pub(fig, stem)
    source_index = [
        "comparison",
        "condition",
        "baseline_condition",
        "decorrelation_scope",
        "method_family",
        "feature_set_type",
        "comparison_color",
        "plot_type",
        "panel_count",
        "reference_delta",
        "plot_order",
        "n_features_mean",
        "n_models",
        "n_outer_folds",
        "aggregation",
    ]
    source = plot.pivot(
        index=source_index,
        columns="metric",
        values=["delta_mean", "delta_std", "score_mean", "baseline_score_mean"],
    ).reset_index()
    source.columns = [
        column if isinstance(column, str) else (column[0] if not column[1] else f"{column[1]}_{column[0]}")
        for column in source.columns
    ]
    source.sort_values("plot_order", inplace=True)
    write_source(stem, source)
    return {
        "stem": stem,
        "conclusion": "Full-feature decorrelation and matched controls differ relative to G_all.",
        "plot_type": "model_averaged_paired_delta_dot_whisker",
        "panel_count": 3,
        "dimensions_inches": [7.2, 3.25],
        "source_rows": int(source.shape[0]),
        "baseline": "G_all",
        "error_definition": "SD across five outer-fold model-averaged paired deltas",
    }


def plot_threshold_composite(frame: pd.DataFrame, g_all_reference: pd.DataFrame, stem: str) -> dict[str, Any]:
    plot = frame.copy()
    reference_rows = g_all_reference[g_all_reference["baseline_condition"] == "G_all"].copy()
    reference_by_metric = reference_rows.groupby("metric")["baseline_score_mean"].nunique()
    if not (reference_by_metric == 1).all():
        raise ValueError("G_all reference scores must contain one unique baseline_score_mean per metric")
    g_all_scores = (
        reference_rows.drop_duplicates("metric").set_index("metric")["baseline_score_mean"].astype(float).to_dict()
    )
    missing_metrics = set(PRIMARY_CLASSIFICATION_METRICS) - set(g_all_scores)
    if missing_metrics:
        raise ValueError(f"G_all reference scores are missing metrics: {sorted(missing_metrics)}")
    scope_order = ["D_all", "D_intra"]
    family_order = ["decorrelated", "random_same_size", "pca"]
    family_labels = {"decorrelated": "Decorrelated", "random_same_size": "Random same-size", "pca": "PCA"}
    axis_limits: dict[tuple[str, str], tuple[float, float]] = {}
    count_overlay = (
        plot[plot["method_family"] == "decorrelated"]
        .drop_duplicates(["threshold_scope", "threshold"])
        .loc[:, ["threshold_scope", "threshold", "n_features_mean", "n_features_std"]]
        .copy()
    )
    count_overlay["feature_count_lower"] = np.maximum(
        0.0,
        count_overlay["n_features_mean"].astype(float) - count_overlay["n_features_std"].fillna(0.0).astype(float),
    )
    count_overlay["feature_count_upper"] = count_overlay["n_features_mean"].astype(float) + count_overlay[
        "n_features_std"
    ].fillna(0.0).astype(float)
    count_axis_limits: dict[str, tuple[float, float]] = {}
    for scope in scope_order:
        count_part = count_overlay[count_overlay["threshold_scope"] == scope]
        lower = max(0.0, float(count_part["feature_count_lower"].min()) - 2.0)
        upper = float(count_part["feature_count_upper"].max()) + 2.0
        count_axis_limits[scope] = (lower, upper)
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.8), sharex=True)
    for row_index, scope in enumerate(scope_order):
        for column_index, metric in enumerate(PRIMARY_CLASSIFICATION_METRICS):
            ax = axes[row_index, column_index]
            panel = plot[(plot["threshold_scope"] == scope) & (plot["metric"] == metric)].copy()
            lower_limit, upper_limit = adaptive_score_limits(panel)
            g_all_score = float(g_all_scores[metric])
            lower_limit = min(lower_limit, max(0.0, g_all_score - 0.02))
            upper_limit = max(upper_limit, min(1.0, g_all_score + 0.02))
            axis_limits[(scope, metric)] = (lower_limit, upper_limit)
            for family in family_order:
                part = panel[panel["method_family"] == family].sort_values("threshold")
                x = part["threshold"].astype(float).to_numpy()
                mean = part["mean_score"].astype(float).to_numpy()
                lower = part["ribbon_lower"].astype(float).to_numpy()
                upper = part["ribbon_upper"].astype(float).to_numpy()
                color = METHOD_FAMILY_COLORS[family]
                ax.fill_between(
                    x, lower, upper, color=color, alpha=0.11 if family != "random_same_size" else 0.08, linewidth=0
                )
                ax.plot(
                    x,
                    mean,
                    color=color,
                    marker=METHOD_FAMILY_MARKERS[family],
                    markersize=2.8,
                    linewidth=0.95,
                    label=family_labels[family] if row_index == 0 and column_index == 0 else None,
                )
            ax.axvline(PRIMARY_DECORRELATION_TAU, color="#555555", linestyle="--", linewidth=0.65, zorder=0)
            ax.axhline(
                g_all_score,
                color="#4A4A4A",
                linestyle=(0, (1.5, 1.5)),
                linewidth=0.75,
                alpha=0.70,
                zorder=1,
            )
            ax.set_ylim(lower_limit, upper_limit)
            ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
            ax.set_xticks([0.05, 0.20, 0.40, 0.60, 0.80, 0.99])
            ax.tick_params(axis="x", labelrotation=45)
            ax.set_title(PRIMARY_CLASSIFICATION_METRIC_LABELS[metric] if row_index == 0 else "")
            ax.set_xlabel("Decorrelation threshold" if row_index == 1 else "")
            if column_index == 0:
                ax.set_ylabel(f"{scope}\nModel-averaged score")
            format_pub_axis(ax, grid_axis="y")
            count_part = count_overlay[count_overlay["threshold_scope"] == scope].sort_values("threshold")
            count_ax = ax.twinx()
            count_ax.plot(
                count_part["threshold"].astype(float).to_numpy(),
                count_part["n_features_mean"].astype(float).to_numpy(),
                color="#2F2F2F",
                marker="x",
                markersize=2.8,
                linewidth=0.8,
                alpha=0.85,
            )
            count_ax.set_ylim(*count_axis_limits[scope])
            count_ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
            count_ax.tick_params(axis="y", labelsize=6.0, colors="#2F2F2F", pad=1.5)
            count_ax.spines["right"].set_color("#2F2F2F")
            count_ax.spines["top"].set_visible(False)
            count_ax.grid(False)
            if column_index == 2:
                count_ax.set_ylabel("Retained features", color="#2F2F2F")
            else:
                count_ax.set_ylabel("")
            add_panel_label(ax, "abcdef"[row_index * 3 + column_index])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    count_handle = mpl.lines.Line2D(
        [0],
        [0],
        color="#2F2F2F",
        marker="x",
        linewidth=0.8,
        markersize=2.8,
        label="Retained features",
    )
    g_all_handle = mpl.lines.Line2D(
        [0],
        [0],
        color="#4A4A4A",
        linestyle=(0, (1.5, 1.5)),
        linewidth=0.75,
        label="G_all",
    )
    fig.legend(
        handles + [count_handle, g_all_handle],
        labels + ["Retained features", "G_all"],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.005),
        ncol=5,
        handlelength=1.3,
    )
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save_pub(fig, stem)
    plot["plot_type"] = (
        "combined_model_averaged_threshold_mean_sd_ribbon_with_feature_count_overlay_and_g_all_reference"
    )
    plot["panel_count"] = 6
    plot["reference_threshold"] = PRIMARY_DECORRELATION_TAU
    source_index = [
        "threshold_scope",
        "threshold",
        "method_family",
        "feature_set_type",
        "condition",
        "plot_type",
        "panel_count",
        "reference_threshold",
        "n_features_mean",
        "n_features_std",
        "n_models",
        "n_outer_folds",
        "aggregation",
    ]
    source = plot.pivot(
        index=source_index,
        columns="metric",
        values=["mean_score", "sd_score", "ribbon_lower", "ribbon_upper"],
    ).reset_index()
    source.columns = [
        column if isinstance(column, str) else (column[0] if not column[1] else f"{column[1]}_{column[0]}")
        for column in source.columns
    ]
    count_source = count_overlay.rename(
        columns={
            "n_features_mean": "retained_feature_count_mean",
            "n_features_std": "retained_feature_count_std",
        }
    )[["threshold_scope", "threshold", "retained_feature_count_mean", "retained_feature_count_std"]]
    source = source.merge(count_source, on=["threshold_scope", "threshold"], how="left", validate="many_to_one")
    source["feature_count_overlay_included"] = source["method_family"] == "decorrelated"
    source["feature_count_y_axis_lower"] = source["threshold_scope"].map(lambda scope: count_axis_limits[scope][0])
    source["feature_count_y_axis_upper"] = source["threshold_scope"].map(lambda scope: count_axis_limits[scope][1])
    source["accuracy_g_all_reference_score"] = float(g_all_scores["accuracy"])
    source["macro_f1_g_all_reference_score"] = float(g_all_scores["macro_f1"])
    source["adjacent_accuracy_g_all_reference_score"] = float(g_all_scores["adjacent_accuracy"])
    source["g_all_reference_condition"] = "G_all"
    source["g_all_reference_source"] = "full_feature_delta_model_averaged_summary.csv:baseline_score_mean"
    for metric in PRIMARY_CLASSIFICATION_METRICS:
        source[f"{metric}_y_axis_lower"] = source["threshold_scope"].map(lambda scope: axis_limits[(scope, metric)][0])
        source[f"{metric}_y_axis_upper"] = source["threshold_scope"].map(lambda scope: axis_limits[(scope, metric)][1])
    source["scope_order"] = source["threshold_scope"].map({scope: idx + 1 for idx, scope in enumerate(scope_order)})
    source["family_order"] = source["method_family"].map({family: idx + 1 for idx, family in enumerate(family_order)})
    source.sort_values(["scope_order", "threshold", "family_order"], inplace=True)
    write_source(stem, source)
    return {
        "stem": stem,
        "conclusion": (
            "Performance sensitivity to decorrelation threshold differs by decorrelation scope, retained feature "
            "count, and the complete-feature G_all reference."
        ),
        "plot_type": "combined_model_averaged_threshold_mean_sd_ribbon_with_feature_count_overlay_and_g_all_reference",
        "panel_count": 6,
        "dimensions_inches": [7.2, 4.8],
        "source_rows": int(source.shape[0]),
        "reference_threshold": PRIMARY_DECORRELATION_TAU,
        "feature_count_overlay": "retained decorrelated feature count on right y-axis",
        "g_all_reference": "complete-feature G_all baseline score shown as horizontal reference lines",
        "g_all_reference_source": "full_feature_delta_model_averaged_summary.csv:baseline_score_mean",
        "g_all_reference_scores": {metric: float(g_all_scores[metric]) for metric in PRIMARY_CLASSIFICATION_METRICS},
        "axis_limits": {
            f"{scope}:{metric}": list(axis_limits[(scope, metric)])
            for scope in scope_order
            for metric in PRIMARY_CLASSIFICATION_METRICS
        },
        "feature_count_axis_limits": {scope: list(count_axis_limits[scope]) for scope in scope_order},
        "error_definition": (
            "Score ribbons show SD across five outer-fold model-averaged scores; retained-feature overlay shows mean "
            "count only."
        ),
    }


def plot_classifier_effects(frame: pd.DataFrame, stem: str) -> dict[str, Any]:
    condition_order = ["G_all", "D_intra", "D_all"]
    condition_labels = {
        "G_all": "Original complete features",
        "D_intra": "Intra-category decorrelation",
        "D_all": "Global decorrelation",
    }
    metric_colors = {"accuracy": "#4C78A8", "macro_f1": "#E15759", "adjacent_accuracy": "#59A14F"}
    metric_markers = {"accuracy": "o", "macro_f1": "s", "adjacent_accuracy": "^"}
    plot = frame[frame["condition"].isin(condition_order)].copy()
    plot["condition_label"] = plot["condition"].map(condition_labels)
    plot["condition_order"] = plot["condition"].map(
        {condition: idx + 1 for idx, condition in enumerate(condition_order)}
    )
    plot["model_order"] = plot["model"].map({model: idx + 1 for idx, model in enumerate(CLASSIFICATION_MODELS)})
    plot["plot_type"] = "classifier_metric_grouped_dot_whisker"
    plot["panel_count"] = 3
    positions = np.arange(len(CLASSIFICATION_MODELS))
    offsets = {"accuracy": -0.16, "macro_f1": 0.0, "adjacent_accuracy": 0.16}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.2), sharex=True)
    for panel_index, condition in enumerate(condition_order):
        ax = axes[panel_index]
        condition_part = (
            plot[plot["condition"] == condition].set_index("model").reindex(CLASSIFICATION_MODELS).reset_index()
        )
        for metric in PRIMARY_CLASSIFICATION_METRICS:
            center = condition_part[f"{metric}_mean"]
            lower, upper = bounded_errors(center, condition_part[f"{metric}_std"])
            ax.errorbar(
                center,
                positions + offsets[metric],
                xerr=np.vstack([lower, upper]),
                fmt=metric_markers[metric],
                markersize=3.5,
                markerfacecolor=metric_colors[metric],
                markeredgecolor=NEUTRAL_EDGE_COLOR,
                markeredgewidth=0.35,
                ecolor=metric_colors[metric],
                elinewidth=0.65,
                capsize=1.7,
                capthick=0.65,
                label=PRIMARY_CLASSIFICATION_METRIC_LABELS[metric] if panel_index == 0 else None,
            )
        ax.set_xlim(0, 1.02)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_title(condition_labels[condition])
        ax.set_xlabel("Outer-fold score")
        ax.set_yticks(positions)
        ax.set_yticklabels(CLASSIFICATION_MODELS if panel_index == 0 else [])
        ax.set_ylim(len(CLASSIFICATION_MODELS) - 0.35, -0.65)
        format_pub_axis(ax, grid_axis="x")
        add_panel_label(ax, "abc"[panel_index])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.005), ncol=3, handlelength=1.0)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save_pub(fig, stem)
    source_columns = [
        "section",
        "condition",
        "condition_label",
        "condition_order",
        "feature_set_type",
        "model",
        "model_order",
        "plot_type",
        "panel_count",
        "n_features_mean",
        "n_features_std",
    ]
    for metric in PRIMARY_CLASSIFICATION_METRICS:
        source_columns.extend([f"{metric}_mean", f"{metric}_std"])
    source = plot[source_columns].sort_values(["condition_order", "model_order"])
    write_source(stem, source)
    return {
        "stem": stem,
        "conclusion": "Classifier performance depends on classifier family and fixed feature configuration.",
        "plot_type": "classifier_metric_grouped_dot_whisker",
        "panel_count": 3,
        "dimensions_inches": [7.2, 3.2],
        "source_rows": int(source.shape[0]),
        "error_definition": "SD across five grouped outer folds",
    }


def make_figures() -> None:
    ensure_dirs()
    remove_numbered_figure_artifacts(*range(1, 100))
    (FIGURE_DIR / "correlation_boxplot_audit.json").unlink(missing_ok=True)
    audit: list[dict[str, Any]] = []

    intra = pd.read_csv(CORR_PROCESSED_DIR / "intra_group_property_pair_distributions.csv")
    intra["property_label"] = intra["feature_category"] + ":" + intra["feature_property"]
    intra_orders = {
        method: intra[intra["method"] == method]
        .groupby("property_label")["association"]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
        for method in CORRELATION_METHOD_ORDER
    }
    intra["plot_order"] = intra.apply(
        lambda row: intra_orders[str(row["method"])].index(str(row["property_label"])) + 1,
        axis=1,
    )
    intra["feature_category_color"] = intra["feature_category"].map(CORRELATION_CATEGORY_COLORS)
    intra["plot_type"] = "three_panel_horizontal_pair_distribution_boxplot"
    intra["panel_count"] = 3
    intra["order_policy"] = "panel-specific descending property median"
    intra_labels = {label: label.split(":", 1)[1] for label in intra["property_label"].unique()}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 6.0), sharex=True)
    for panel_index, method in enumerate(CORRELATION_METHOD_ORDER):
        panel_order = intra_orders[method]
        intra_colors = {label: CORRELATION_CATEGORY_COLORS[label.split(":", 1)[0]] for label in panel_order}
        plot_horizontal_box_panel(
            axes[panel_index],
            intra[intra["method"] == method],
            "property_label",
            panel_order,
            "association",
            intra_colors,
            show_labels=True,
            display_labels=intra_labels,
        )
        axes[panel_index].set_title(CORRELATION_METHOD_LABELS[method])
        axes[panel_index].set_xlabel("Pairwise association")
        add_panel_label(axes[panel_index], "abc"[panel_index])
    fig.legend(
        category_legend_handles(),
        GROUP_ORDER,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.005),
        ncol=5,
        handlelength=1.0,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    stem = "fig01_intra_property_composite"
    save_pub(fig, stem)
    write_source(stem, intra.sort_values(["method", "plot_order"]))
    audit.append(
        {
            "stem": stem,
            "conclusion": "Within-category redundancy differs among feature properties and association measures.",
            "plot_type": "three_panel_horizontal_pair_distribution_boxplot",
            "panel_count": 3,
            "dimensions_inches": [7.2, 6.0],
            "source_rows": int(intra.shape[0]),
            "panel_orders": intra_orders,
            "error_definition": "complete pair-level distributions; no uncertainty interval",
        }
    )

    inter = pd.read_csv(CORR_PROCESSED_DIR / "inter_group_category_pair_distributions.csv")
    inter_orders = {
        method: inter[inter["method"] == method]
        .groupby("category_pair")["association"]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
        for method in CORRELATION_METHOD_ORDER
    }
    inter["plot_order"] = inter.apply(
        lambda row: inter_orders[str(row["method"])].index(str(row["category_pair"])) + 1,
        axis=1,
    )
    inter["category_pair_color"] = inter["category_pair"].map(CORRELATION_CATEGORY_PAIR_COLORS)
    inter["plot_type"] = "three_panel_horizontal_pair_distribution_boxplot"
    inter["panel_count"] = 3
    inter["order_policy"] = "panel-specific descending category-pair median"
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.5), sharex=True)
    for panel_index, method in enumerate(CORRELATION_METHOD_ORDER):
        panel_order = inter_orders[method]
        plot_horizontal_box_panel(
            axes[panel_index],
            inter[inter["method"] == method],
            "category_pair",
            panel_order,
            "association",
            CORRELATION_CATEGORY_PAIR_COLORS,
            show_labels=True,
        )
        axes[panel_index].set_title(CORRELATION_METHOD_LABELS[method])
        axes[panel_index].set_xlabel("Pairwise association")
        add_panel_label(axes[panel_index], "abc"[panel_index])
    fig.tight_layout()
    stem = "fig02_inter_group_composite"
    save_pub(fig, stem)
    write_source(stem, inter.sort_values(["method", "plot_order"]))
    audit.append(
        {
            "stem": stem,
            "conclusion": "Cross-category association strength differs among the ten feature-category pairs.",
            "plot_type": "three_panel_horizontal_pair_distribution_boxplot",
            "panel_count": 3,
            "dimensions_inches": [7.2, 3.5],
            "source_rows": int(inter.shape[0]),
            "panel_orders": inter_orders,
            "palette": CORRELATION_CATEGORY_PAIR_COLORS,
            "error_definition": "complete pair-level distributions; no uncertainty interval",
        }
    )

    ash_category_summary = pd.read_csv(CORR_PROCESSED_DIR / "category_ash_associations.csv")
    ash_category = pd.read_csv(CORR_PROCESSED_DIR / "feature_ash_associations.csv").merge(
        ash_category_summary,
        on=["method", "feature_category"],
        validate="many_to_one",
    )
    ash_category_orders = {
        method: ash_category_summary[ash_category_summary["method"] == method]
        .sort_values("mean_abs_association", ascending=False)["feature_category"]
        .tolist()
        for method in CORRELATION_METHOD_ORDER
    }
    ash_category["method_label"] = ash_category["method"].map(CORRELATION_METHOD_LABELS)
    ash_category["plot_order"] = ash_category.apply(
        lambda row: ash_category_orders[str(row["method"])].index(str(row["feature_category"])) + 1,
        axis=1,
    )
    ash_category["feature_category_color"] = ash_category["feature_category"].map(CORRELATION_CATEGORY_COLORS)
    ash_category["plot_type"] = "three_panel_horizontal_feature_distribution_boxplot"
    ash_category["panel_count"] = 3
    ash_category["order_policy"] = "panel-specific descending category mean"
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharex=True)
    for panel_index, method in enumerate(CORRELATION_METHOD_ORDER):
        plot_horizontal_distribution_panel(
            axes[panel_index],
            ash_category[ash_category["method"] == method],
            "feature_category",
            ash_category_orders[method],
            "abs_association",
            CORRELATION_CATEGORY_COLORS,
        )
        axes[panel_index].set_title(CORRELATION_METHOD_LABELS[method])
        axes[panel_index].set_xlabel("Absolute feature-ash association")
        add_panel_label(axes[panel_index], "abc"[panel_index])
    fig.tight_layout()
    stem = "fig03_category_ash"
    save_pub(fig, stem)
    write_source(stem, ash_category.sort_values(["method", "plot_order", "feature"]))
    audit.append(
        {
            "stem": stem,
            "conclusion": "Feature categories differ in their average absolute association with output ash.",
            "plot_type": "three_panel_horizontal_feature_distribution_boxplot",
            "panel_count": 3,
            "dimensions_inches": [7.2, 2.7],
            "source_rows": int(ash_category.shape[0]),
            "panel_orders": ash_category_orders,
            "error_definition": "complete feature-level distributions; no uncertainty interval",
        }
    )

    ash_property = pd.read_csv(CORR_PROCESSED_DIR / "feature_ash_associations.csv")
    ash_property["property_label"] = ash_property["feature_category"] + ":" + ash_property["feature_property"]
    ash_property["n_features_in_property"] = ash_property.groupby(["method", "property_label"])["feature"].transform(
        "size"
    )
    ash_property["is_singleton"] = ash_property["n_features_in_property"] == 1
    property_orders = {
        method: ash_property[ash_property["method"] == method]
        .groupby("property_label")["abs_association"]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
        for method in CORRELATION_METHOD_ORDER
    }
    ash_property["plot_order"] = ash_property.apply(
        lambda row: property_orders[str(row["method"])].index(str(row["property_label"])) + 1,
        axis=1,
    )
    ash_property["feature_category_color"] = ash_property["feature_category"].map(CORRELATION_CATEGORY_COLORS)
    ash_property["plot_type"] = "three_panel_horizontal_feature_distribution_boxplot_with_singletons"
    ash_property["panel_count"] = 3
    ash_property["order_policy"] = "panel-specific descending property median"
    property_labels = {label: label.split(":", 1)[1] for label in ash_property["property_label"].unique()}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 6.0), sharex=True)
    for panel_index, method in enumerate(CORRELATION_METHOD_ORDER):
        panel_order = property_orders[method]
        property_colors = {label: CORRELATION_CATEGORY_COLORS[label.split(":", 1)[0]] for label in panel_order}
        plot_horizontal_box_panel(
            axes[panel_index],
            ash_property[ash_property["method"] == method],
            "property_label",
            panel_order,
            "abs_association",
            property_colors,
            show_labels=True,
            singleton_points=True,
            display_labels=property_labels,
        )
        axes[panel_index].set_title(CORRELATION_METHOD_LABELS[method])
        axes[panel_index].set_xlabel("Absolute feature-ash association")
        add_panel_label(axes[panel_index], "abc"[panel_index])
    fig.legend(
        category_legend_handles(),
        GROUP_ORDER,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.005),
        ncol=5,
        handlelength=1.0,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    stem = "fig04_property_ash_composite"
    save_pub(fig, stem)
    write_source(stem, ash_property.sort_values(["method", "plot_order", "feature"]))
    audit.append(
        {
            "stem": stem,
            "conclusion": "Feature properties differ in feature-level association with output ash.",
            "plot_type": "three_panel_horizontal_feature_distribution_boxplot_with_singletons",
            "panel_count": 3,
            "dimensions_inches": [7.2, 6.0],
            "source_rows": int(ash_property.shape[0]),
            "panel_orders": property_orders,
            "singleton_policy": "explicit point",
            "error_definition": "complete feature-level distributions; no uncertainty interval",
        }
    )

    intra_delta = pd.read_csv(CLASS_PROCESSED_DIR / "intra_group_delta_model_averaged_summary.csv")
    plot_intra_model_averaged_deltas(intra_delta, "fig05_intra_classification")
    audit.append(
        {
            "stem": "fig05_intra_classification",
            "conclusion": (
                "Intra-category decorrelation and same-size random controls have different category-specific effects."
            ),
            "plot_type": "model_averaged_delta_dot_whisker",
            "panel_count": 3,
            "dimensions_inches": [7.2, 3.0],
            "source_rows": 10,
            "error_definition": "SD across five outer-fold model-averaged paired deltas",
        }
    )
    full_delta = pd.read_csv(CLASS_PROCESSED_DIR / "full_feature_delta_model_averaged_summary.csv")
    audit.append(plot_full_feature_model_averaged_deltas(full_delta, "fig06_full_feature_deltas"))
    threshold = pd.read_csv(CLASS_PROCESSED_DIR / "threshold_sensitivity_model_averaged_summary.csv")
    audit.append(plot_threshold_composite(threshold, full_delta, "fig07_threshold_sensitivity"))
    classification_summary = pd.read_csv(CLASS_PROCESSED_DIR / "classification_metric_fold_collapsed_summary.csv")
    audit.append(
        plot_classifier_effects(
            classification_summary[classification_summary["section"] == "full_feature"], "fig08_classifier_effects"
        )
    )
    data = pd.read_csv(DERIVED_DATA_PATH)
    audit.append(plot_ash_interval_pie(data, "fig09_ash_interval_distribution"))
    outer = pd.read_csv(SPLIT_DIR / "outer_grouped_5fold.csv")
    inner = pd.read_csv(SPLIT_DIR / "inner_grouped_3fold.csv")
    audit.append(plot_grouped_cv_design(data, outer, inner, "fig10_grouped_cv_design"))

    with (FIGURE_DIR / "results_figure_audit.json").open("w") as handle:
        json.dump(audit, handle, indent=2)


def metric_panel_plot(frame: pd.DataFrame, x_col: str, title: str, stem: str) -> None:
    fig, axes = plt.subplots(1, 5, figsize=(12, 3.1), sharey=False)
    for ax, metric in zip(axes, METRICS):
        y = f"{metric}_mean"
        err = f"{metric}_std"
        part = frame.sort_values(x_col)
        ax.errorbar(np.arange(len(part)), part[y], yerr=part[err].fillna(0), fmt="o", capsize=2)
        ax.set_xticks(np.arange(len(part)))
        ax.set_xticklabels(part[x_col], rotation=90)
        ax.set_title(metric)
        ax.set_ylim(0, 1.05)
    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    save_pub(fig, stem)
    write_source(stem, frame)


def verify_pipeline() -> None:
    ensure_dirs()
    issues: list[str] = []

    def add_issue(message: str) -> None:
        issues.append(message)

    def require_columns(frame: pd.DataFrame, columns: set[str], label: str) -> None:
        missing = sorted(columns - set(frame.columns))
        if missing:
            add_issue(f"{label} missing columns {missing}")

    def require_close(actual: float, expected: float, label: str, atol: float = 1e-10) -> None:
        if not np.isclose(actual, expected, atol=atol, rtol=1e-8, equal_nan=True):
            add_issue(f"{label}: observed {actual}, expected {expected}")

    data = load_data()
    try:
        validate_data(data)
    except Exception as exc:
        add_issue(str(exc))

    required_outputs = [
        RAW_DATA_DIR / "selected_feature_manifest.csv",
        SPLIT_DIR / "outer_grouped_5fold.csv",
        SPLIT_DIR / "inner_grouped_3fold.csv",
        MATRIX_DIR / "pearson_matrix.csv",
        MATRIX_DIR / "spearman_matrix.csv",
        MATRIX_DIR / "nmi_matrix.csv",
        DECORR_DIR / "decorrelation_manifest.csv",
        CLASS_RAW_DIR / "classification_fold_metrics.csv",
        CLASS_RAW_DIR / "classification_predictions.csv",
        CLASS_RAW_DIR / "random_subset_selected_features.csv",
        CLASS_RAW_DIR / "pca_component_artifacts.csv",
        CORR_PROCESSED_DIR / "feature_intra_inter_correlation_summary.csv",
        CORR_PROCESSED_DIR / "feature_ash_associations.csv",
        CORR_PROCESSED_DIR / "intra_group_property_pair_distributions.csv",
        CORR_PROCESSED_DIR / "inter_group_category_pair_distributions.csv",
        CORR_PROCESSED_DIR / "intra_group_property_summary.csv",
        CORR_PROCESSED_DIR / "category_ash_associations.csv",
        CLASS_PROCESSED_DIR / "classification_fold_collapsed_summary.csv",
        CLASS_PROCESSED_DIR / "classification_metric_fold_collapsed_summary.csv",
        CLASS_PROCESSED_DIR / "intra_group_delta_model_averaged_fold.csv",
        CLASS_PROCESSED_DIR / "intra_group_delta_model_averaged_summary.csv",
        CLASS_PROCESSED_DIR / "full_feature_delta_model_averaged_fold.csv",
        CLASS_PROCESSED_DIR / "full_feature_delta_model_averaged_summary.csv",
        CLASS_PROCESSED_DIR / "threshold_sensitivity_model_averaged_fold.csv",
        CLASS_PROCESSED_DIR / "threshold_sensitivity_model_averaged_summary.csv",
    ]
    for path in required_outputs:
        if not path.exists():
            add_issue(f"missing required output {path.relative_to(ROOT)}")

    for method in CORRELATION_METHOD_ORDER:
        matrix_path = MATRIX_DIR / f"{method}_matrix.csv"
        if matrix_path.exists():
            matrix = pd.read_csv(matrix_path, index_col=0)
            if matrix.shape != (157, 157):
                add_issue(f"{method} matrix shape {matrix.shape}, expected (157, 157)")
            elif not np.isfinite(matrix.to_numpy(dtype=float)).all():
                add_issue(f"{method} matrix contains non-finite values")

    outer_path = SPLIT_DIR / "outer_grouped_5fold.csv"
    if outer_path.exists():
        outer = pd.read_csv(outer_path)
        if set(outer["outer_fold"]) != set(range(1, OUTER_FOLDS + 1)):
            add_issue("outer split does not contain folds 1-5")
        for fold, part in outer.groupby("outer_fold"):
            train = set(part.loc[part["role"] == "train", "sample_id"])
            test = set(part.loc[part["role"] == "test", "sample_id"])
            if train & test:
                add_issue(f"outer fold {fold} has sample leakage")
            train_groups = set(data.loc[data["sample_id"].isin(train), "operating_instance"])
            test_groups = set(data.loc[data["sample_id"].isin(test), "operating_instance"])
            if train_groups & test_groups:
                add_issue(f"outer fold {fold} has operating-instance leakage")

    feature_ash_path = CORR_PROCESSED_DIR / "feature_ash_associations.csv"
    if feature_ash_path.exists():
        feature_ash = pd.read_csv(feature_ash_path)
        if feature_ash.shape[0] != 468:
            add_issue(f"feature ash association rows {feature_ash.shape[0]}, expected 468")
        if feature_ash.groupby("method").size().to_dict() != {"nmi": 156, "pearson": 156, "spearman": 156}:
            add_issue("feature ash associations do not contain 156 features per method")
        if not np.allclose(feature_ash["abs_association"], feature_ash["signed_association"].abs()):
            add_issue("feature ash absolute associations do not equal absolute signed associations")

    raw_metrics_path = CLASS_RAW_DIR / "classification_fold_metrics.csv"
    if raw_metrics_path.exists():
        raw_metrics = pd.read_csv(raw_metrics_path)
        if set(raw_metrics["model"]) != set(CLASSIFICATION_MODELS):
            add_issue("raw classification metrics do not contain all five models")
        random_metrics = raw_metrics[raw_metrics["feature_set_type"] == "random_same_size"]
        random_repeats = random_metrics.groupby(["section", "condition", "outer_fold"])["repetition_id"].nunique()
        if random_repeats.empty or (random_repeats != RANDOM_SUBSET_REPEATS).any():
            add_issue("not every random same-size condition has exactly 100 repetitions per outer fold")

    collapsed_path = CLASS_PROCESSED_DIR / "classification_fold_collapsed_summary.csv"
    if collapsed_path.exists():
        collapsed = pd.read_csv(collapsed_path)
        model_counts = collapsed.groupby(["section", "condition", "outer_fold"])["model"].nunique()
        if not (model_counts == len(CLASSIFICATION_MODELS)).all():
            add_issue("fold-collapsed classification output does not contain all five models in every condition/fold")
        random_collapsed = collapsed[collapsed["feature_set_type"] == "random_same_size"]
        if not random_collapsed.empty:
            counts = random_collapsed.groupby(["section", "condition", "outer_fold", "model"]).size()
            if not (counts == 1).all():
                add_issue("random controls were not collapsed to one row per condition/fold/model")

    full_fold_path = CLASS_PROCESSED_DIR / "full_feature_delta_model_averaged_fold.csv"
    full_summary_path = CLASS_PROCESSED_DIR / "full_feature_delta_model_averaged_summary.csv"
    if full_fold_path.exists() and full_summary_path.exists() and collapsed_path.exists():
        full_fold = pd.read_csv(full_fold_path)
        full_summary = pd.read_csv(full_summary_path)
        if full_fold.shape[0] != 90:
            add_issue(f"full-feature model-averaged delta fold rows {full_fold.shape[0]}, expected 90")
        if full_summary.shape[0] != 18:
            add_issue(f"full-feature model-averaged delta summary rows {full_summary.shape[0]}, expected 18")
        if not (full_fold["n_models"] == len(CLASSIFICATION_MODELS)).all():
            add_issue("full-feature paired deltas do not average all five models")
        if not (full_summary["n_outer_folds"] == 5).all():
            add_issue("full-feature paired-delta summaries do not use five outer folds")
        collapsed = pd.read_csv(collapsed_path)
        baseline = collapsed[(collapsed["section"] == "full_feature") & (collapsed["condition"] == "G_all")]
        for condition in [
            "D_intra",
            "D_intra_random_same_size",
            "PCA_D_intra",
            "D_all",
            "D_all_random_same_size",
            "PCA_D_all",
        ]:
            comparison = collapsed[(collapsed["section"] == "full_feature") & (collapsed["condition"] == condition)]
            merged = comparison.merge(
                baseline[["outer_fold", "model"] + PRIMARY_CLASSIFICATION_METRICS],
                on=["outer_fold", "model"],
                suffixes=("", "_baseline"),
                validate="one_to_one",
            )
            for metric in PRIMARY_CLASSIFICATION_METRICS:
                expected = (
                    merged.assign(delta=lambda x: x[metric] - x[f"{metric}_baseline"])
                    .groupby("outer_fold")["delta"]
                    .mean()
                )
                observed = full_fold[(full_fold["condition"] == condition) & (full_fold["metric"] == metric)].set_index(
                    "outer_fold"
                )["delta_score"]
                if not expected.index.equals(observed.index) or not np.allclose(expected, observed):
                    add_issue(
                        f"full-feature paired deltas do not trace fold-collapsed metrics for {condition}/{metric}"
                    )
                    break

    canonical_stems = [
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
    expected_numbered_artifacts = {
        f"{stem}.{suffix}" for stem in canonical_stems for suffix in ["png", "pdf", "svg"]
    } | {f"{stem}_source.csv" for stem in canonical_stems}
    observed_numbered_artifacts = {path.name for path in FIGURE_DIR.glob("fig[0-9][0-9]_*") if path.is_file()}
    if observed_numbered_artifacts != expected_numbered_artifacts:
        missing = sorted(expected_numbered_artifacts - observed_numbered_artifacts)
        extra = sorted(observed_numbered_artifacts - expected_numbered_artifacts)
        if missing:
            add_issue(f"missing canonical numbered figure artifacts: {missing}")
        if extra:
            add_issue(f"obsolete or unexpected numbered figure artifacts: {extra}")
    for stem in canonical_stems:
        svg = FIGURE_DIR / f"{stem}.svg"
        if svg.exists():
            svg_text = svg.read_text(errors="ignore")
            if "<text" not in svg_text:
                add_issue(f"{stem}.svg does not preserve editable text")
            if "<image" in svg_text:
                add_issue(f"{stem}.svg contains embedded raster images")
            size_match = re.search(r'<svg[^>]*width="([0-9.]+)pt" height="([0-9.]+)pt"', svg_text)
            if size_match is None:
                add_issue(f"{stem}.svg does not expose measurable point dimensions")
            else:
                width_inches = float(size_match.group(1)) / 72.0
                height_inches = float(size_match.group(2)) / 72.0
                if not 7.0 <= width_inches <= 7.4:
                    add_issue(f"{stem}.svg width {width_inches:.3f} in is outside the double-column target")
                if height_inches > 6.2:
                    add_issue(f"{stem}.svg height {height_inches:.3f} in exceeds the planned maximum")
            if "font-size: 6.5" not in svg_text:
                add_issue(f"{stem}.svg does not preserve the planned tick/body typography")
            if "font-size: 8" not in svg_text:
                add_issue(f"{stem}.svg does not preserve the planned multi-panel label typography")

    audit_path = FIGURE_DIR / "results_figure_audit.json"
    if not audit_path.exists():
        add_issue("missing results figure audit")
        audit = []
    else:
        with audit_path.open() as handle:
            audit = json.load(handle)
        if [entry.get("stem") for entry in audit] != canonical_stems:
            add_issue("results figure audit does not contain the ten canonical stems in order")
        if any(entry.get("panel_count", 0) < 1 for entry in audit):
            add_issue("results figure audit contains an invalid panel count")

    fig1_path = FIGURE_DIR / "fig01_intra_property_composite_source.csv"
    if fig1_path.exists():
        fig1 = pd.read_csv(fig1_path)
        require_columns(
            fig1,
            {"method", "property_label", "association", "plot_order", "feature_category_color", "panel_count"},
            "Fig. 1 source",
        )
        if fig1.shape[0] != 20130:
            add_issue(f"Fig. 1 source rows {fig1.shape[0]}, expected 20130")
        if set(fig1["method"]) != set(CORRELATION_METHOD_ORDER) or fig1["property_label"].nunique() != 25:
            add_issue("Fig. 1 source does not contain three methods and 25 properties")
        for method in CORRELATION_METHOD_ORDER:
            method_part = fig1[fig1["method"] == method]
            expected_order = (
                method_part.groupby("property_label")["association"]
                .median()
                .sort_values(ascending=False)
                .index.tolist()
            )
            observed_order = (
                method_part.drop_duplicates("property_label").sort_values("plot_order")["property_label"].tolist()
            )
            if observed_order != expected_order:
                add_issue(f"Fig. 1 {method} source order is not descending by panel-specific median")
        if not ((fig1["association"] >= 0) & (fig1["association"] <= 1)).all():
            add_issue("Fig. 1 associations are outside [0, 1]")
        upstream = pd.read_csv(CORR_PROCESSED_DIR / "intra_group_property_pair_distributions.csv")
        keys = [column for column in upstream.columns if column != "association"]
        trace = fig1[keys + ["association"]].merge(
            upstream,
            on=keys,
            suffixes=("", "_upstream"),
            how="outer",
            indicator=True,
            validate="one_to_one",
        )
        if not (trace["_merge"] == "both").all() or not np.allclose(
            trace["association"], trace["association_upstream"]
        ):
            add_issue("Fig. 1 source values do not trace the processed intra-group pair distribution")

    fig2_path = FIGURE_DIR / "fig02_inter_group_composite_source.csv"
    if fig2_path.exists():
        fig2 = pd.read_csv(fig2_path)
        require_columns(
            fig2,
            {"method", "category_pair", "association", "plot_order", "category_pair_color", "panel_count"},
            "Fig. 2 source",
        )
        if fig2.shape[0] != 25425:
            add_issue(f"Fig. 2 source rows {fig2.shape[0]}, expected 25425")
        if fig2["category_pair"].nunique() != 10 or fig2["category_pair_color"].nunique() != 10:
            add_issue("Fig. 2 source does not contain ten distinctly colored category pairs")
        expected_colors = fig2["category_pair"].map(CORRELATION_CATEGORY_PAIR_COLORS)
        if not (fig2["category_pair_color"] == expected_colors).all():
            add_issue("Fig. 2 pair colors are not consistent with the canonical pair palette")
        for method in CORRELATION_METHOD_ORDER:
            method_part = fig2[fig2["method"] == method]
            expected_order = (
                method_part.groupby("category_pair")["association"].median().sort_values(ascending=False).index.tolist()
            )
            observed_order = (
                method_part.drop_duplicates("category_pair").sort_values("plot_order")["category_pair"].tolist()
            )
            if observed_order != expected_order:
                add_issue(f"Fig. 2 {method} source order is not descending by panel-specific median")
        upstream = pd.read_csv(CORR_PROCESSED_DIR / "inter_group_category_pair_distributions.csv")
        keys = [column for column in upstream.columns if column != "association"]
        trace = fig2[keys + ["association"]].merge(
            upstream,
            on=keys,
            suffixes=("", "_upstream"),
            how="outer",
            indicator=True,
            validate="one_to_one",
        )
        if not (trace["_merge"] == "both").all() or not np.allclose(
            trace["association"], trace["association_upstream"]
        ):
            add_issue("Fig. 2 source values do not trace the processed inter-group pair distribution")

    fig3_path = FIGURE_DIR / "fig03_category_ash_source.csv"
    if fig3_path.exists():
        fig3 = pd.read_csv(fig3_path)
        require_columns(
            fig3,
            {
                "method",
                "feature",
                "feature_category",
                "abs_association",
                "mean_abs_association",
                "plot_order",
                "feature_category_color",
                "plot_type",
            },
            "Fig. 3 source",
        )
        if fig3.shape[0] != 468 or set(fig3["plot_type"]) != {"three_panel_horizontal_feature_distribution_boxplot"}:
            add_issue("Fig. 3 source does not identify three feature-level category distribution panels")
        if not ((fig3["abs_association"] >= 0) & (fig3["abs_association"] <= 1)).all():
            add_issue("Fig. 3 associations are outside [0, 1]")
        category_upstream = pd.read_csv(CORR_PROCESSED_DIR / "category_ash_associations.csv")
        category_trace = fig3.drop_duplicates(["method", "feature_category"]).merge(
            category_upstream,
            on=["method", "feature_category"],
            suffixes=("", "_upstream"),
            validate="one_to_one",
        )
        for column in ["n_features", "mean_abs_association", "sd_abs_association"]:
            if not np.allclose(category_trace[column], category_trace[f"{column}_upstream"], equal_nan=True):
                add_issue(f"Fig. 3 {column} does not trace the processed category-ash summary")
        for method in CORRELATION_METHOD_ORDER:
            method_part = fig3[fig3["method"] == method]
            expected_order = (
                method_part.drop_duplicates("feature_category")
                .sort_values("mean_abs_association", ascending=False)["feature_category"]
                .tolist()
            )
            observed_order = (
                method_part.drop_duplicates("feature_category").sort_values("plot_order")["feature_category"].tolist()
            )
            if observed_order != expected_order:
                add_issue(f"Fig. 3 {method} source order is not descending by category mean")
        feature_upstream = pd.read_csv(CORR_PROCESSED_DIR / "feature_ash_associations.csv")
        feature_trace = fig3.merge(
            feature_upstream,
            on=["method", "feature"],
            suffixes=("", "_upstream"),
            validate="one_to_one",
        )
        for column in ["signed_association", "abs_association"]:
            if not np.allclose(feature_trace[column], feature_trace[f"{column}_upstream"]):
                add_issue(f"Fig. 3 {column} does not trace the processed feature-ash associations")

    fig4_path = FIGURE_DIR / "fig04_property_ash_composite_source.csv"
    if fig4_path.exists():
        fig4 = pd.read_csv(fig4_path)
        require_columns(
            fig4,
            {
                "method",
                "feature",
                "property_label",
                "abs_association",
                "n_features_in_property",
                "is_singleton",
                "plot_order",
            },
            "Fig. 4 source",
        )
        if fig4.shape[0] != 468 or fig4["property_label"].nunique() != 25:
            add_issue("Fig. 4 source does not contain 468 feature-level values across 25 properties")
        total_burst = fig4[fig4["property_label"] == "stability:Total_Burst_Bubbles"]
        if (
            total_burst.shape[0] != 3
            or not total_burst["is_singleton"].all()
            or not (total_burst["n_features_in_property"] == 1).all()
        ):
            add_issue("Fig. 4 does not encode Total_Burst_Bubbles as one singleton point per method")
        for method in CORRELATION_METHOD_ORDER:
            method_part = fig4[fig4["method"] == method]
            expected_order = (
                method_part.groupby("property_label")["abs_association"]
                .median()
                .sort_values(ascending=False)
                .index.tolist()
            )
            observed_order = (
                method_part.drop_duplicates("property_label").sort_values("plot_order")["property_label"].tolist()
            )
            if observed_order != expected_order:
                add_issue(f"Fig. 4 {method} source order is not descending by panel-specific median")
        upstream = pd.read_csv(CORR_PROCESSED_DIR / "feature_ash_associations.csv")
        trace = fig4.merge(upstream, on=["method", "feature"], suffixes=("", "_upstream"), validate="one_to_one")
        for column in ["signed_association", "abs_association"]:
            if not np.allclose(trace[column], trace[f"{column}_upstream"]):
                add_issue(f"Fig. 4 {column} does not trace the processed feature-ash associations")

    fig5_path = FIGURE_DIR / "fig05_intra_classification_source.csv"
    if fig5_path.exists():
        fig5 = pd.read_csv(fig5_path)
        if fig5.shape[0] != 10 or set(fig5["feature_category"]) != set(GROUP_ORDER):
            add_issue("Fig. 5 source does not contain both comparisons for all five feature categories")
        if not (fig5["n_models"] == 5).all() or not (fig5["n_outer_folds"] == 5).all():
            add_issue("Fig. 5 source does not represent five models and five outer folds")
        upstream = pd.read_csv(CLASS_PROCESSED_DIR / "intra_group_delta_model_averaged_summary.csv")
        for _, row in upstream.iterrows():
            observed = fig5[
                (fig5["feature_category"] == row["feature_category"])
                & (fig5["comparison"] == row["comparison"])
                & (fig5["condition"] == row["condition"])
            ]
            if observed.shape[0] != 1:
                add_issue(f"Fig. 5 does not uniquely contain {row['condition']}")
                break
            require_close(
                observed.iloc[0][f"{row['metric']}_delta_mean"],
                row["delta_mean"],
                f"Fig. 5 {row['condition']}/{row['metric']} delta mean",
            )
            require_close(
                observed.iloc[0][f"{row['metric']}_delta_std"],
                row["delta_std"],
                f"Fig. 5 {row['condition']}/{row['metric']} delta SD",
            )

    fig6_path = FIGURE_DIR / "fig06_full_feature_deltas_source.csv"
    if fig6_path.exists() and full_summary_path.exists():
        fig6 = pd.read_csv(fig6_path)
        full_summary = pd.read_csv(full_summary_path)
        if fig6.shape[0] != 6 or set(fig6["baseline_condition"]) != {"G_all"}:
            add_issue("Fig. 6 source does not contain six paired comparisons against G_all")
        for _, row in full_summary.iterrows():
            observed = fig6[fig6["condition"] == row["condition"]]
            if observed.shape[0] != 1:
                add_issue(f"Fig. 6 does not uniquely contain {row['condition']}")
                break
            require_close(
                observed.iloc[0][f"{row['metric']}_delta_mean"],
                row["delta_mean"],
                f"Fig. 6 {row['condition']}/{row['metric']} delta mean",
            )
            require_close(
                observed.iloc[0][f"{row['metric']}_delta_std"],
                row["delta_std"],
                f"Fig. 6 {row['condition']}/{row['metric']} delta SD",
            )

    fig7_path = FIGURE_DIR / "fig07_threshold_sensitivity_source.csv"
    if fig7_path.exists():
        fig7 = pd.read_csv(fig7_path)
        fig7_count_columns = {
            "feature_count_overlay_included",
            "retained_feature_count_mean",
            "retained_feature_count_std",
            "feature_count_y_axis_lower",
            "feature_count_y_axis_upper",
        }
        fig7_g_all_columns = {
            "accuracy_g_all_reference_score",
            "macro_f1_g_all_reference_score",
            "adjacent_accuracy_g_all_reference_score",
            "g_all_reference_condition",
            "g_all_reference_source",
        }
        require_columns(fig7, fig7_count_columns, "Fig. 7 source")
        require_columns(fig7, fig7_g_all_columns, "Fig. 7 source")
        if fig7.shape[0] != 72 or set(fig7["threshold_scope"]) != {"D_all", "D_intra"}:
            add_issue("Fig. 7 source does not contain 72 rows across both threshold scopes")
        if set(fig7["method_family"]) != {"decorrelated", "random_same_size", "pca"}:
            add_issue("Fig. 7 source does not contain all three method families")
        if not np.allclose(sorted(fig7["threshold"].unique()), THRESHOLD_GRID):
            add_issue("Fig. 7 source does not contain the complete threshold grid")
        if not (fig7["panel_count"] == 6).all() or not np.allclose(
            fig7["reference_threshold"], PRIMARY_DECORRELATION_TAU
        ):
            add_issue("Fig. 7 source does not encode six panels and the tau=0.80 reference")
        if fig7_count_columns <= set(fig7.columns):
            if fig7["feature_count_overlay_included"].dtype == bool:
                count_included = fig7["feature_count_overlay_included"]
            else:
                count_included = (
                    fig7["feature_count_overlay_included"].astype(str).str.lower().map({"true": True, "false": False})
                )
            if not count_included.equals(fig7["method_family"].eq("decorrelated")):
                add_issue("Fig. 7 feature-count overlay inclusion does not match decorrelated rows")
        for scope in ["D_all", "D_intra"]:
            scope_rows = fig7[fig7["threshold_scope"] == scope]
            for metric in PRIMARY_CLASSIFICATION_METRICS:
                lower = float(scope_rows[f"{metric}_y_axis_lower"].iloc[0])
                upper = float(scope_rows[f"{metric}_y_axis_upper"].iloc[0])
                if (
                    not (scope_rows[f"{metric}_y_axis_lower"] == lower).all()
                    or not (scope_rows[f"{metric}_y_axis_upper"] == upper).all()
                ):
                    add_issue(f"Fig. 7 {scope}/{metric} axis limits are inconsistent")
                if (
                    lower > scope_rows[f"{metric}_ribbon_lower"].min() + 1e-9
                    or upper < scope_rows[f"{metric}_ribbon_upper"].max() - 1e-9
                ):
                    add_issue(f"Fig. 7 {scope}/{metric} adaptive limits do not contain ribbon extrema")
                if fig7_g_all_columns <= set(fig7.columns):
                    reference_score = float(scope_rows[f"{metric}_g_all_reference_score"].iloc[0])
                    if lower > reference_score + 1e-9 or upper < reference_score - 1e-9:
                        add_issue(f"Fig. 7 {scope}/{metric} axis limits do not contain the G_all reference")
            if fig7_count_columns <= set(fig7.columns):
                count_lower = float(scope_rows["feature_count_y_axis_lower"].iloc[0])
                count_upper = float(scope_rows["feature_count_y_axis_upper"].iloc[0])
                if (
                    not (scope_rows["feature_count_y_axis_lower"] == count_lower).all()
                    or not (scope_rows["feature_count_y_axis_upper"] == count_upper).all()
                ):
                    add_issue(f"Fig. 7 {scope} feature-count axis limits are inconsistent")
                if (
                    count_lower > scope_rows["retained_feature_count_mean"].min() + 1e-9
                    or count_upper < scope_rows["retained_feature_count_mean"].max() - 1e-9
                ):
                    add_issue(f"Fig. 7 {scope} feature-count axis limits do not contain retained counts")
        upstream = pd.read_csv(CLASS_PROCESSED_DIR / "threshold_sensitivity_model_averaged_summary.csv")
        if fig7_count_columns <= set(fig7.columns):
            upstream_count = (
                upstream[upstream["method_family"] == "decorrelated"]
                .drop_duplicates(["threshold_scope", "threshold"])
                .loc[:, ["threshold_scope", "threshold", "n_features_mean", "n_features_std"]]
            )
            count_trace = fig7.merge(
                upstream_count,
                on=["threshold_scope", "threshold"],
                suffixes=("", "_upstream"),
                how="left",
                validate="many_to_one",
            )
            if (
                count_trace["n_features_mean_upstream"].isna().any()
                or not np.allclose(count_trace["retained_feature_count_mean"], count_trace["n_features_mean_upstream"])
                or not np.allclose(
                    count_trace["retained_feature_count_std"], count_trace["n_features_std_upstream"], equal_nan=True
                )
            ):
                add_issue("Fig. 7 retained feature-count overlay does not trace decorrelated threshold summaries")
        if fig7_g_all_columns <= set(fig7.columns):
            full_delta = pd.read_csv(CLASS_PROCESSED_DIR / "full_feature_delta_model_averaged_summary.csv")
            g_all_source = full_delta[full_delta["baseline_condition"] == "G_all"]
            for metric in PRIMARY_CLASSIFICATION_METRICS:
                expected_values = g_all_source[g_all_source["metric"] == metric]["baseline_score_mean"].unique()
                if expected_values.shape[0] != 1:
                    add_issue(f"Fig. 7 G_all reference for {metric} is not unique in full-feature delta summary")
                else:
                    column = f"{metric}_g_all_reference_score"
                    if not np.allclose(fig7[column], float(expected_values[0])):
                        add_issue(f"Fig. 7 {metric} G_all reference does not trace the full-feature baseline")
            if set(fig7["g_all_reference_condition"]) != {"G_all"}:
                add_issue("Fig. 7 G_all reference condition is not encoded as G_all")
            if set(fig7["g_all_reference_source"]) != {
                "full_feature_delta_model_averaged_summary.csv:baseline_score_mean"
            }:
                add_issue("Fig. 7 G_all reference source is not encoded consistently")
        for _, row in upstream.iterrows():
            observed = fig7[
                (fig7["threshold_scope"] == row["threshold_scope"])
                & np.isclose(fig7["threshold"], row["threshold"])
                & (fig7["method_family"] == row["method_family"])
                & (fig7["condition"] == row["condition"])
            ]
            if observed.shape[0] != 1:
                add_issue(f"Fig. 7 does not uniquely contain {row['condition']}")
                break
            for upstream_column, source_suffix in [
                ("mean_score", "mean_score"),
                ("sd_score", "sd_score"),
                ("ribbon_lower", "ribbon_lower"),
                ("ribbon_upper", "ribbon_upper"),
            ]:
                require_close(
                    observed.iloc[0][f"{row['metric']}_{source_suffix}"],
                    row[upstream_column],
                    f"Fig. 7 {row['condition']}/{row['metric']} {upstream_column}",
                )

    fig8_path = FIGURE_DIR / "fig08_classifier_effects_source.csv"
    if fig8_path.exists() and collapsed_path.exists():
        fig8 = pd.read_csv(fig8_path)
        if (
            fig8.shape[0] != 15
            or set(fig8["condition"]) != {"G_all", "D_intra", "D_all"}
            or set(fig8["model"]) != set(CLASSIFICATION_MODELS)
        ):
            add_issue("Fig. 8 source does not contain three conditions and five models")
        collapsed = pd.read_csv(collapsed_path)
        expected = (
            collapsed[
                (collapsed["section"] == "full_feature") & collapsed["condition"].isin(["G_all", "D_intra", "D_all"])
            ]
            .groupby(["condition", "model"], as_index=False)[PRIMARY_CLASSIFICATION_METRICS]
            .agg(["mean", "std"])
            .reset_index()
        )
        expected.columns = ["_".join([str(value) for value in column if value]) for column in expected.columns]
        checked = fig8.merge(expected, on=["condition", "model"], suffixes=("", "_expected"), validate="one_to_one")
        for metric in PRIMARY_CLASSIFICATION_METRICS:
            if not np.allclose(checked[f"{metric}_mean"], checked[f"{metric}_mean_expected"]):
                add_issue(f"Fig. 8 {metric} means do not trace fold-collapsed values")
            if not np.allclose(checked[f"{metric}_std"], checked[f"{metric}_std_expected"]):
                add_issue(f"Fig. 8 {metric} SDs do not trace fold-collapsed values")

    fig9_path = FIGURE_DIR / "fig09_ash_interval_distribution_source.csv"
    if fig9_path.exists():
        fig9 = pd.read_csv(fig9_path)
        require_columns(
            fig9,
            {"ash_class", "interval_label", "n_samples", "percentage", "plot_order", "explode", "color"},
            "Fig. 9 source",
        )
        if {"sample_id", "operating_instance"} & set(fig9.columns):
            add_issue("Fig. 9 source exposes sample identifiers or raw group identifiers")
        expected_counts = data["ash_class"].value_counts().sort_index()
        observed_counts = fig9.set_index("ash_class")["n_samples"].sort_index()
        if not observed_counts.equals(expected_counts):
            add_issue("Fig. 9 source counts do not trace output-ash class counts")

    fig10_path = FIGURE_DIR / "fig10_grouped_cv_design_source.csv"
    if fig10_path.exists():
        fig10 = pd.read_csv(fig10_path)
        require_columns(
            fig10,
            {"panel", "outer_fold", "inner_fold", "group_label", "role", "n_samples"},
            "Fig. 10 source",
        )
        if {"sample_id", "operating_instance"} & set(fig10.columns):
            add_issue("Fig. 10 source exposes sample identifiers or raw group identifiers")
        if not fig10["group_label"].astype(str).str.fullmatch(r"G[0-9]{2}").all():
            add_issue("Fig. 10 source does not use anonymized group labels")

    report = {
        "status": "pass" if not issues else "fail",
        "issues": issues,
        "n_samples": int(data.shape[0]),
        "n_features": int(len(feature_columns(data))),
        "canonical_figures": canonical_stems,
        "random_subset_repeats": RANDOM_SUBSET_REPEATS,
    }
    with (LOG_DIR / "verification_report.json").open("w") as handle:
        json.dump(report, handle, indent=2)
    if issues:
        raise SystemExit("Verification failed:\n" + "\n".join(f"- {issue}" for issue in issues))


def run_all() -> None:
    build_data()
    make_splits()
    compute_correlation_matrices()
    process_correlation_results()
    run_decorrelation()
    run_classification()
    process_classification_results()
    make_figures()
    verify_pipeline()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=[
            "build_data",
            "make_splits",
            "compute_correlation_matrices",
            "process_correlation_results",
            "run_decorrelation",
            "run_classification",
            "process_classification_results",
            "make_figures",
            "verify_pipeline",
            "run_all",
        ],
    )
    args = parser.parse_args()
    globals()[args.stage]()


if __name__ == "__main__":
    main()
