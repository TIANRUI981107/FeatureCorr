"""Pure association primitives."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score


def discretize_quantile(values: np.ndarray, max_bins: int = 8) -> np.ndarray:
    """Discretize values deterministically for NMI calculation."""

    series = pd.Series(values)
    if series.nunique(dropna=False) <= 1:
        return np.zeros(len(series), dtype=int)
    bins = min(max_bins, int(series.nunique()))
    codes = pd.qcut(series.rank(method="average"), q=bins, labels=False, duplicates="drop")
    return pd.Series(codes).fillna(0).astype(int).to_numpy()


def nmi_matrix(frame: pd.DataFrame, max_bins: int = 8) -> pd.DataFrame:
    """Calculate a symmetric normalized-mutual-information matrix."""

    columns = list(frame.columns)
    values = {column: discretize_quantile(frame[column].to_numpy(dtype=float), max_bins=max_bins) for column in columns}
    output = pd.DataFrame(np.eye(len(columns)), index=columns, columns=columns)
    for left_index, left in enumerate(columns):
        for right_index in range(left_index + 1, len(columns)):
            score = normalized_mutual_info_score(values[left], values[columns[right_index]], average_method="geometric")
            output.iat[left_index, right_index] = score
            output.iat[right_index, left_index] = score
    return output
