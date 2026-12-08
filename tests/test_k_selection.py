"""Unit tests for src/k_selection.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

from src.k_selection import compute_k_selection, compute_preprocessing_sensitivity, detect_automatic_elbow
from src.preprocessing import PreprocessingConfig


def test_detect_automatic_elbow_synthetic_curve():
    k_vals = [1, 2, 3, 4, 5, 6, 7, 8]
    inertias = [1000.0, 450.0, 80.0, 70.0, 62.0, 56.0, 51.0, 48.0]
    elbow = detect_automatic_elbow(k_vals, inertias)
    assert elbow == 3


def test_compute_k_selection_on_three_blobs():
    X, _ = make_blobs(n_samples=120, centers=3, n_features=4, cluster_std=0.4, random_state=42)
    X_scaled = StandardScaler().fit_transform(X)
    res = compute_k_selection(X_scaled, k_min=1, k_max=6, random_state=42)
    assert res.elbow_k == 3
    assert res.silhouette_k == 3
    assert len(res.results_df) == 6


def test_preprocessing_sensitivity_runs_both_modes():
    X, _ = make_blobs(n_samples=60, centers=3, n_features=2, cluster_std=0.5, random_state=42)
    df = pd.DataFrame(X, columns=["num1", "num2"])
    df["cat1"] = np.where(np.arange(60) % 2 == 0, "low", "high")
    out = compute_preprocessing_sensitivity(
        df_raw=df,
        feature_cols=["num1", "num2", "cat1"],
        column_types={"num1": "numeric", "num2": "numeric", "cat1": "categorical"},
        label_col=None,
        base_config=PreprocessingConfig(),
        k_min=1,
        k_max=5,
        random_state=42,
    )
    assert "Numeric only" in out and "Numeric + One-hot" in out
    assert not isinstance(out["Numeric only"], str)
    assert not isinstance(out["Numeric + One-hot"], str)
