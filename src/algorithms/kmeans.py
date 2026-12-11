"""K-Means clustering algorithm wrapper.

Derived from TPs/tp2/tp2.ipynb (Cells 17, 25) and TPs/tp3/tp3.ipynb (Cell 20).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from sklearn.cluster import KMeans

# Methods that build all pairwise distances need memory proportional to rows squared
MAX_PAIRWISE_ROWS = 10_000


@dataclass
class ClusteringResult:
    """Standardized output container across all 5 clustering algorithms."""

    algorithm: str
    labels: np.ndarray
    execution_time: float
    params: dict[str, Any]
    centers: Optional[np.ndarray] = None
    medoid_indices: Optional[np.ndarray] = None
    n_iter: Optional[int] = None
    extra: dict[str, Any] = field(default_factory=dict)


def run_kmeans(
    X_scaled: np.ndarray,
    k: int,
    n_init: int = 10,
    random_state: int = 42,
) -> ClusteringResult:
    """Fit K-Means and return cluster labels, centroids, iteration count, and timing."""
    n_samples = X_scaled.shape[0]
    if k < 1 or k > n_samples:
        raise ValueError(f"Number of clusters K={k} must be between 1 and {n_samples} (sample count).")

    t0 = time.perf_counter()
    model = KMeans(n_clusters=int(k), n_init=int(n_init), random_state=int(random_state))
    labels = model.fit_predict(X_scaled)
    elapsed = time.perf_counter() - t0

    return ClusteringResult(
        algorithm="K-Means",
        labels=labels,
        execution_time=elapsed,
        params={"k": int(k), "n_init": int(n_init), "random_state": int(random_state)},
        centers=model.cluster_centers_,
        n_iter=int(model.n_iter_),
        extra={"sklearn_inertia": float(model.inertia_)},
    )
