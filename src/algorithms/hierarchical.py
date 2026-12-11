"""Hierarchical clustering algorithms: AGNES (agglomerative) and DIANA (divisive).

Derived from TPs/tp3/tp3.ipynb (Cells 11, 12).
"""

from __future__ import annotations

import time
from typing import Tuple

import numpy as np
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import AgglomerativeClustering, BisectingKMeans

from src.algorithms.kmeans import MAX_PAIRWISE_ROWS, ClusteringResult


def run_agnes(
    X_scaled: np.ndarray,
    k: int,
    linkage_method: str = "ward",
) -> ClusteringResult:
    """Run AGNES (AgglomerativeClustering) with the requested linkage criterion."""
    n_samples = X_scaled.shape[0]
    if k < 1 or k > n_samples:
        raise ValueError(f"Number of clusters K={k} must be between 1 and {n_samples} (sample count).")

    valid_linkages = ("ward", "complete", "average", "single")
    if linkage_method not in valid_linkages:
        raise ValueError(f"Invalid linkage '{linkage_method}'. Choose from {valid_linkages}.")

    if n_samples > MAX_PAIRWISE_ROWS:
        raise ValueError(
            f"AGNES is limited to {MAX_PAIRWISE_ROWS:,} rows (this data has {n_samples:,}) to avoid running out of memory."
        )

    t0 = time.perf_counter()
    model = AgglomerativeClustering(n_clusters=int(k), linkage=linkage_method)
    labels = model.fit_predict(X_scaled)
    elapsed = time.perf_counter() - t0

    return ClusteringResult(
        algorithm="AGNES",
        labels=labels,
        execution_time=elapsed,
        params={"k": int(k), "linkage": linkage_method},
    )


def run_diana(
    X_scaled: np.ndarray,
    k: int,
    random_state: int = 42,
) -> ClusteringResult:
    """Run DIANA (implemented with BisectingKMeans as in TP3 Cell 11)."""
    n_samples = X_scaled.shape[0]
    if k < 1 or k > n_samples:
        raise ValueError(f"Number of clusters K={k} must be between 1 and {n_samples} (sample count).")

    t0 = time.perf_counter()
    model = BisectingKMeans(n_clusters=int(k), random_state=int(random_state))
    labels = model.fit_predict(X_scaled)
    elapsed = time.perf_counter() - t0

    return ClusteringResult(
        algorithm="DIANA",
        labels=labels,
        execution_time=elapsed,
        params={"k": int(k), "random_state": int(random_state)},
        centers=model.cluster_centers_,
    )


def compute_dendrogram_linkage(
    X_scaled: np.ndarray,
    linkage_method: str = "ward",
    max_samples: int = 150,
    random_state: int = 42,
) -> Tuple[np.ndarray, bool, int, int]:
    """Compute scipy linkage matrix on at most max_samples rows for legible dendrograms."""
    n_total = X_scaled.shape[0]
    if n_total < 2:
        raise ValueError("At least 2 samples are required to compute a dendrogram.")

    if n_total > max_samples:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(n_total, size=max_samples, replace=False)
        X_sub = X_scaled[idx]
        sampled = True
    else:
        X_sub = X_scaled
        sampled = False

    Z = linkage(X_sub, method=linkage_method)
    return Z, sampled, n_total, len(X_sub)
