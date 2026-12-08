"""Elbow + Silhouette K selection and preprocessing sensitivity helper.

Derived from TPs/tp2/tp2.ipynb (Cell 15) and TPs/tp3/tp3.ipynb (Cell 9).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src.preprocessing import PreprocessingConfig, run_preprocessing


@dataclass
class KSelectionResult:
    """Results from sweeping K over [k_min, k_max]."""

    results_df: pd.DataFrame
    elbow_k: Optional[int]
    silhouette_k: Optional[int]
    best_silhouette_score: Optional[float]
    notes: tuple[str, ...] = ()


def detect_automatic_elbow(k_values: list[int], inertias: list[float]) -> Optional[int]:
    """TP2 automatic elbow detection: z-score both axes and pick max distance to first-last line."""
    if len(k_values) < 3:
        return k_values[0] if k_values else None

    x = np.asarray(k_values, dtype=float)
    y = np.asarray(inertias, dtype=float)

    x_std = float(x.std())
    y_std = float(y.std())
    if x_std == 0.0 or y_std == 0.0:
        return int(k_values[0])

    x_n = (x - x.mean()) / x_std
    y_n = (y - y.mean()) / y_std

    p1 = np.array([x_n[0], y_n[0]])
    p2 = np.array([x_n[-1], y_n[-1]])
    diff = p2 - p1
    norm = float(np.linalg.norm(diff))
    if norm == 0.0:
        return int(k_values[0])

    line = diff / norm
    vecs = np.column_stack([x_n, y_n]) - p1
    dist = np.abs(vecs[:, 0] * line[1] - vecs[:, 1] * line[0])
    return int(k_values[int(np.argmax(dist))])


def compute_k_selection(
    X_scaled: np.ndarray,
    k_min: int = 1,
    k_max: int = 10,
    random_state: int = 42,
    n_init: int = 10,
    silhouette_sample_limit: int = 5000,
) -> KSelectionResult:
    """Compute K-Means inertia and silhouette across K values and suggest elbow / silhouette K."""
    n_samples = X_scaled.shape[0]
    if n_samples < 3:
        raise ValueError("At least 3 samples are required to run K selection.")

    notes: list[str] = []
    effective_k_min = max(1, int(k_min))
    effective_k_max = min(int(k_max), n_samples - 1)
    if effective_k_max < int(k_max):
        notes.append(f"k_max capped at {effective_k_max} because dataset has {n_samples} rows.")
    if effective_k_max < effective_k_min:
        raise ValueError("k_max must be >= k_min and smaller than the number of samples.")

    k_values = list(range(effective_k_min, effective_k_max + 1))
    inertias: list[float] = []
    silhouettes: dict[int, float] = {}

    sample_size = silhouette_sample_limit if n_samples > silhouette_sample_limit else None
    if sample_size is not None:
        notes.append(f"Silhouette computed on a random sample of {sample_size} rows for responsiveness.")

    for k in k_values:
        model = KMeans(n_clusters=k, random_state=random_state, n_init=n_init)
        labels = model.fit_predict(X_scaled)
        inertias.append(float(model.inertia_))
        if k >= 2 and len(np.unique(labels)) >= 2:
            silhouettes[k] = float(
                silhouette_score(
                    X_scaled,
                    labels,
                    sample_size=sample_size,
                    random_state=random_state if sample_size is not None else None,
                )
            )

    elbow_k = detect_automatic_elbow(k_values, inertias)
    if silhouettes:
        silhouette_k = int(max(silhouettes, key=silhouettes.get))
        best_sil = float(silhouettes[silhouette_k])
    else:
        silhouette_k = None
        best_sil = None

    df_res = pd.DataFrame(
        {
            "k": k_values,
            "inertia": inertias,
            "silhouette": [silhouettes.get(k, np.nan) for k in k_values],
        }
    )

    return KSelectionResult(
        results_df=df_res,
        elbow_k=elbow_k,
        silhouette_k=silhouette_k,
        best_silhouette_score=best_sil,
        notes=tuple(notes),
    )


def compute_preprocessing_sensitivity(
    df_raw: pd.DataFrame,
    feature_cols: list[str],
    column_types: dict[str, str],
    label_col: Optional[str],
    base_config: PreprocessingConfig,
    k_min: int = 1,
    k_max: int = 10,
    random_state: int = 42,
) -> dict[str, KSelectionResult | str]:
    """Compare K selection between numeric-only ('ignore') and numeric + one-hot encoding."""
    outputs: dict[str, KSelectionResult | str] = {}
    for mode_label, cat_mode in [("Numeric only", "ignore"), ("Numeric + One-hot", "onehot")]:
        cfg = PreprocessingConfig(
            drop_duplicates=base_config.drop_duplicates,
            missing_col_threshold=base_config.missing_col_threshold,
            numeric_imputation=base_config.numeric_imputation,
            categorical_imputation=base_config.categorical_imputation,
            drop_near_constant=base_config.drop_near_constant,
            near_constant_threshold=base_config.near_constant_threshold,
            outlier_method=base_config.outlier_method,
            outlier_std_n=base_config.outlier_std_n,
            log1p_cols=base_config.log1p_cols,
            treat_value_as_missing=base_config.treat_value_as_missing,
            categorical_handling=cat_mode,
            scaling=base_config.scaling,
        )
        try:
            prep = run_preprocessing(df_raw, feature_cols, column_types, label_col, cfg)
            outputs[mode_label] = compute_k_selection(
                prep.X_scaled,
                k_min=k_min,
                k_max=k_max,
                random_state=random_state,
            )
        except ValueError as exc:
            outputs[mode_label] = str(exc)
    return outputs
