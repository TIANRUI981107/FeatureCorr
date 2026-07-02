"""Pure label-free decorrelation and random-control helpers."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from .correlation import nmi_matrix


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
    """Select deterministic representatives from a training-only redundancy graph."""

    if not features:
        return {"selected_features": [], "removed_features": [], "components": [], "edges": [], "scores": []}
    subset = frame.loc[:, features].replace([np.inf, -np.inf], np.nan).astype(float)
    pearson = subset.corr("pearson").fillna(0.0)
    spearman = subset.corr("spearman").fillna(0.0)
    nmi = nmi_matrix(subset.fillna(subset.median()))
    variance = subset.var().fillna(0.0)
    pairs = nmi.to_numpy()[np.triu_indices(len(features), 1)]
    tau_m = float(np.percentile(pairs, nmi_percentile)) if pairs.size else 1.0
    adjacency: dict[int, set[int]] = {index: set() for index in range(len(features))}
    edges: list[dict[str, Any]] = []
    for left in range(len(features)):
        for right in range(left + 1, len(features)):
            p = float(pearson.iat[left, right])
            s = float(spearman.iat[left, right])
            m = float(nmi.iat[left, right])
            if abs(p) >= pearson_tau or abs(s) >= spearman_tau or m >= tau_m:
                adjacency[left].add(right)
                adjacency[right].add(left)
                edges.append(
                    {
                        "feature_1": features[left],
                        "feature_2": features[right],
                        "pearson": p,
                        "spearman": s,
                        "nmi": m,
                    }
                )
    mean_association = (
        (pearson.abs().sum(axis=1) - 1.0) + (spearman.abs().sum(axis=1) - 1.0) + (nmi.sum(axis=1) - 1.0)
    ) / max(3 * (len(features) - 1), 1)
    visited: set[int] = set()
    selected: list[str] = []
    components: list[dict[str, Any]] = []
    scores: list[dict[str, Any]] = []
    for start in range(len(features)):
        if start in visited:
            continue
        stack = [start]
        component: list[int] = []
        visited.add(start)
        while stack:
            node = stack.pop()
            component.append(node)
            for neighbor in sorted(adjacency[node]):
                if neighbor not in visited:
                    visited.add(neighbor)
                    stack.append(neighbor)
        chosen = sorted(
            component,
            key=lambda index: (
                -float(mean_association.iloc[index]),
                -float(variance.iloc[index]),
                features[index],
            ),
        )[0]
        selected.append(features[chosen])
        component_id = len(components) + 1
        components.append(
            {
                "component_id": component_id,
                "features": "|".join(sorted(features[index] for index in component)),
                "selected_feature": features[chosen],
            }
        )
        for index in component:
            scores.append(
                {
                    "feature": features[index],
                    "component_id": component_id,
                    "representative_score": float(mean_association.iloc[index]),
                    "variance": float(variance.iloc[index]),
                    "selected": index == chosen,
                }
            )
    selected = sorted(selected)
    return {
        "selected_features": selected,
        "removed_features": sorted(set(features) - set(selected)),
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
    return decorrelate_frame(
        data.loc[train_idx, features],
        features,
        tau,
        tau,
        nmi_percentile,
        scope,
        outer_fold,
        split_kind,
        inner_fold,
    )


def select_random_same_size(pool: list[str], size: int, seed: int) -> dict[str, Any]:
    """Select a deterministic same-size random control from a canonicalized pool."""

    canonical = sorted(set(pool))
    if size < 0 or size > len(canonical):
        raise ValueError(f"selection size {size} is invalid for pool of {len(canonical)}")
    selected = sorted(np.random.default_rng(seed).choice(canonical, size=size, replace=False).tolist())
    counts = defaultdict(int)
    for feature in selected:
        counts[feature.split("__", 1)[0]] += 1
    return {
        "seed": seed,
        "pool_size": len(canonical),
        "selected_count": len(selected),
        "selected_features": selected,
        "selected_counts_by_group": dict(counts),
    }
