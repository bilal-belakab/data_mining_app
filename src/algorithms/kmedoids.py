"""K-Medoids clustering algorithm with safe fallbacks.

Derived from TPs/tp3/tp3.ipynb (Cells 2, 20) and TPs/tp2/tp2.ipynb (Cells 20, 21).
Never crashes on import if sklearn_extra is missing or incompatible with recent numpy/sklearn.
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np
from sklearn.metrics import pairwise_distances

from src.algorithms.kmeans import MAX_PAIRWISE_ROWS, ClusteringResult

try:
    from sklearn_extra.cluster import KMedoids as _SklearnExtraKMedoids
except Exception:
    _SklearnExtraKMedoids = None

try:
    import kmedoids as _kmedoids_pkg
except Exception:
    _kmedoids_pkg = None


def _kmedoids_plusplus_init(D: np.ndarray, k: int, rng: np.random.RandomState) -> np.ndarray:
    """Initialize k distinct medoids using k-medoids++ (D^2 weighted sampling)."""
    n = D.shape[0]
    medoids = [int(rng.randint(0, n))]
    min_dist_sq = D[:, medoids[0]] ** 2

    for _ in range(1, k):
        total = float(min_dist_sq.sum())
        if total <= 0.0:
            remaining = [i for i in range(n) if i not in medoids]
            next_m = int(rng.choice(remaining))
        else:
            probs = min_dist_sq / total
            # Ensure zero probability for already chosen medoids
            probs[medoids] = 0.0
            p_sum = float(probs.sum())
            if p_sum <= 0.0:
                remaining = [i for i in range(n) if i not in medoids]
                next_m = int(rng.choice(remaining))
            else:
                probs /= p_sum
                next_m = int(rng.choice(n, p=probs))
        medoids.append(next_m)
        min_dist_sq = np.minimum(min_dist_sq, D[:, next_m] ** 2)

    return np.array(medoids, dtype=int)


def _numpy_pam_fallback(
    D: np.ndarray,
    k: int,
    init: str = "k-medoids++",
    random_state: int = 42,
    max_iter: int = 100,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Pure-NumPy K-Medoids (k-medoids++ init + Voronoi medoid update + PAM swap for small n)."""
    n = D.shape[0]
    rng = np.random.RandomState(int(random_state))
    if init == "k-medoids++":
        medoids = _kmedoids_plusplus_init(D, k, rng)
    else:
        medoids = rng.choice(n, size=k, replace=False)

    iterations = 0
    for it in range(1, max_iter + 1):
        iterations = it
        labels = np.argmin(D[:, medoids], axis=1)
        new_medoids = medoids.copy()
        for c in range(k):
            members = np.where(labels == c)[0]
            if len(members) == 0:
                continue
            sub_dist = D[np.ix_(members, members)]
            new_medoids[c] = members[int(np.argmin(sub_dist.sum(axis=1)))]
        if np.array_equal(new_medoids, medoids):
            break
        medoids = new_medoids

    # For moderate datasets, run exact PAM swap pass to ensure local optimality
    if n <= 800 and k > 1:
        labels = np.argmin(D[:, medoids], axis=1)
        current_cost = float(D[np.arange(n), medoids[labels]].sum())
        improved = True
        swap_iters = 0
        while improved and swap_iters < 20:
            improved = False
            swap_iters += 1
            medoid_set = set(medoids.tolist())
            non_medoids = [i for i in range(n) if i not in medoid_set]
            for m_pos in range(k):
                best_cand: Optional[int] = None
                best_cost = current_cost
                for cand in non_medoids:
                    trial = medoids.copy()
                    trial[m_pos] = cand
                    trial_labels = np.argmin(D[:, trial], axis=1)
                    trial_cost = float(D[np.arange(n), trial[trial_labels]].sum())
                    if trial_cost + 1e-12 < best_cost:
                        best_cost = trial_cost
                        best_cand = cand
                if best_cand is not None:
                    medoids[m_pos] = best_cand
                    current_cost = best_cost
                    improved = True
                    break

    labels = np.argmin(D[:, medoids], axis=1)
    return medoids, labels, iterations


def run_kmedoids(
    X_scaled: np.ndarray,
    k: int,
    method: str = "pam",
    init: str = "k-medoids++",
    random_state: int = 42,
) -> ClusteringResult:
    """Fit K-Medoids using sklearn_extra if compatible, else kmedoids FasterPAM, else NumPy PAM."""
    n_samples = X_scaled.shape[0]
    if k < 1 or k > n_samples:
        raise ValueError(f"Number of clusters K={k} must be between 1 and {n_samples} (sample count).")

    if n_samples > MAX_PAIRWISE_ROWS:
        raise ValueError(
            f"K-Medoids is limited to {MAX_PAIRWISE_ROWS:,} rows (this data has {n_samples:,}) to avoid running out of memory."
        )

    t0 = time.perf_counter()
    backend_used = "numpy-pam"
    medoid_indices: Optional[np.ndarray] = None
    n_iter: Optional[int] = None
    labels: Optional[np.ndarray] = None

    # 1. Try sklearn_extra if installed and compatible
    if _SklearnExtraKMedoids is not None:
        try:
            model = _SklearnExtraKMedoids(
                n_clusters=int(k),
                method=method,
                init=init,
                random_state=int(random_state),
            )
            labels = model.fit_predict(X_scaled)
            medoid_indices = np.asarray(model.medoid_indices_, dtype=int)
            n_iter = int(getattr(model, "n_iter_", 0))
            backend_used = "sklearn_extra"
        except Exception:
            labels = None

    # 2. Try kmedoids Rust package (FasterPAM)
    if labels is None and _kmedoids_pkg is not None:
        try:
            D = pairwise_distances(X_scaled)
            if hasattr(_kmedoids_pkg, "fasterpam"):
                rng = np.random.RandomState(int(random_state))
                if init == "k-medoids++":
                    start = _kmedoids_plusplus_init(D, int(k), rng)
                else:
                    start = rng.choice(n_samples, size=int(k), replace=False)
                res = _kmedoids_pkg.fasterpam(D, start, random_state=int(random_state))
                method = "fasterpam"
                labels = np.asarray(res.labels, dtype=int)
                medoid_indices = np.asarray(res.medoids, dtype=int)
                n_iter = int(getattr(res, "n_iter", 0))
                backend_used = "kmedoids (fasterpam)"
            elif hasattr(_kmedoids_pkg, "KMedoids"):
                km = _kmedoids_pkg.KMedoids(
                    n_clusters=int(k),
                    method="fasterpam",
                    init="build",
                    random_state=int(random_state),
                )
                labels = km.fit_predict(D)
                medoid_indices = np.asarray(km.medoid_indices_, dtype=int)
                n_iter = int(getattr(km, "n_iter_", 0))
                backend_used = "kmedoids (KMedoids)"
        except Exception:
            labels = None

    # 3. Pure-NumPy PAM fallback
    if labels is None:
        D = pairwise_distances(X_scaled)
        medoid_indices, labels, n_iter = _numpy_pam_fallback(
            D, k=int(k), init=init, random_state=int(random_state)
        )
        backend_used = "numpy-pam"

    elapsed = time.perf_counter() - t0
    centers = X_scaled[medoid_indices] if medoid_indices is not None else None

    return ClusteringResult(
        algorithm="K-Medoids",
        labels=labels,
        execution_time=elapsed,
        params={
            "k": int(k),
            "method": method,
            "init": init,
            "random_state": int(random_state),
            "backend": backend_used,
        },
        centers=centers,
        medoid_indices=medoid_indices,
        n_iter=n_iter,
    )
