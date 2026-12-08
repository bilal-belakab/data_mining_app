"""DBSCAN density-based clustering, k-distance curve, and adaptive (EPS, MinPts) search.

Derived from TPs/tp3/tp3.ipynb (Cells 15, 16, 17, 18).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

from src.algorithms.kmeans import ClusteringResult
from src.metrics import compute_cluster_sizes


@dataclass
class DBScanSearchResult:
    """Outputs of the adaptive (EPS, MinPts) grid search for K clusters."""

    grid_df: pd.DataFrame
    candidates_df: pd.DataFrame
    best_eps: Optional[float]
    best_min_pts: Optional[int]
    min_pts_ref: int
    message: str


def compute_k_distance(X_scaled: np.ndarray, min_pts: Optional[int] = None) -> tuple[np.ndarray, int]:
    """Compute sorted distances to the min_pts-th nearest neighbor (TP3 Cell 15)."""
    n_samples, n_features = X_scaled.shape
    if n_samples < 2:
        raise ValueError("At least 2 samples are required to compute k-distances.")

    min_pts_ref = int(min_pts) if min_pts is not None else (n_features + 1)
    effective_k = min(max(2, min_pts_ref), n_samples)
    nn = NearestNeighbors(n_neighbors=effective_k)
    distances, _ = nn.fit(X_scaled).kneighbors(X_scaled)
    dist_k = np.sort(distances[:, -1])
    return dist_k, min_pts_ref


def search_dbscan_params(
    X_scaled: np.ndarray,
    target_k: int,
    max_noise_pct: float = 10.0,
    min_pts_max: int = 20,
    n_eps_steps: int = 26,
    silhouette_sample_limit: int = 3000,
    random_state: int = 42,
) -> DBScanSearchResult:
    """Adaptive grid search over (EPS, MinPts) pairs producing exactly target_k clusters."""
    n_samples, n_features = X_scaled.shape
    if target_k < 1:
        raise ValueError("Target K must be >= 1.")
    if n_samples < 5:
        raise ValueError("At least 5 samples are required for DBSCAN parameter search.")

    dist_k, min_pts_ref = compute_k_distance(X_scaled)
    pos_dists = dist_k[dist_k > 0]
    if len(pos_dists) == 0:
        return DBScanSearchResult(
            grid_df=pd.DataFrame(),
            candidates_df=pd.DataFrame(),
            best_eps=None,
            best_min_pts=None,
            min_pts_ref=min_pts_ref,
            message="All pairwise neighbor distances are zero; cannot search EPS.",
        )

    # Adaptive EPS range derived from k-distance quantiles
    q_low = float(np.quantile(pos_dists, 0.02))
    q_mid = float(np.quantile(pos_dists, 0.75))
    q_high = float(np.quantile(pos_dists, 0.995))

    eps_min = max(1e-4, q_low * 0.5)
    eps_max = max(eps_min * 2.0, q_high * 1.15)
    # Dense coverage in the lower-to-mid knee region plus upper tail
    eps_lower = np.linspace(eps_min, max(eps_min * 1.1, q_mid * 1.1), max(10, n_eps_steps // 2))
    eps_upper = np.linspace(max(eps_min * 1.1, q_mid * 1.1), eps_max, max(10, n_eps_steps - len(eps_lower) + 1))
    eps_grid = np.unique(np.round(np.concatenate([eps_lower, eps_upper]), 4))
    eps_grid = eps_grid[eps_grid > 0]

    # Adaptive MinPts range covering dim+1 up to ~20 (or higher if dim >= 20)
    low_mp = max(3, min(min_pts_ref, n_samples - 1))
    high_mp = min(max(int(min_pts_max), min_pts_ref + 6), max(low_mp, n_samples - 1))
    if high_mp - low_mp + 1 > 12 and n_samples > 1500:
        min_pts_grid = sorted(set(list(range(low_mp, high_mp + 1, 2)) + [min_pts_ref]))
    elif high_mp - low_mp + 1 > 18:
        min_pts_grid = sorted(set(np.linspace(low_mp, high_mp, 16, dtype=int).tolist() + [min_pts_ref]))
    else:
        min_pts_grid = list(range(low_mp, high_mp + 1))

    rows = []
    sample_sil = silhouette_sample_limit if n_samples > silhouette_sample_limit else None

    for eps in eps_grid:
        for mp in min_pts_grid:
            lab = DBSCAN(eps=float(eps), min_samples=int(mp), n_jobs=-1).fit_predict(X_scaled)
            mask = lab != -1
            n_valid = int(mask.sum())
            if n_valid == 0:
                # Larger MinPts at the same eps will also yield 100% noise
                break
            n_cl = len(set(lab[mask]))
            if n_cl == target_k and n_valid > n_cl:
                if n_cl >= 2:
                    sil = float(
                        silhouette_score(
                            X_scaled[mask],
                            lab[mask],
                            sample_size=min(sample_sil, n_valid) if sample_sil is not None else None,
                            random_state=random_state if sample_sil is not None else None,
                        )
                    )
                else:
                    sil = float("nan")
                rows.append(
                    {
                        "EPS": float(eps),
                        "MinPts": int(mp),
                        "Noise (%)": round(float(100.0 * (~mask).mean()), 2),
                        "Sizes": str(list(compute_cluster_sizes(lab[mask]).values())),
                        "Silhouette": sil,
                    }
                )

    grid_df = pd.DataFrame(rows)
    if grid_df.empty:
        return DBScanSearchResult(
            grid_df=grid_df,
            candidates_df=pd.DataFrame(),
            best_eps=None,
            best_min_pts=None,
            min_pts_ref=min_pts_ref,
            message=(
                f"No (EPS, MinPts) pair in the adaptive grid produced exactly {target_k} clusters. "
                "Try manual EPS / MinPts sliders or a different K."
            ),
        )

    candidates = grid_df[(grid_df["MinPts"] >= min_pts_ref) & (grid_df["Noise (%)"] < max_noise_pct)].copy()
    if candidates.empty:
        # Relax MinPts >= min_pts_ref if needed, else relax noise filter
        relaxed = grid_df[grid_df["Noise (%)"] < max_noise_pct].copy()
        if not relaxed.empty:
            relaxed = relaxed.sort_values("Silhouette", ascending=False)
            top = relaxed.iloc[0]
            return DBScanSearchResult(
                grid_df=grid_df.sort_values("Silhouette", ascending=False),
                candidates_df=relaxed,
                best_eps=float(top["EPS"]),
                best_min_pts=int(top["MinPts"]),
                min_pts_ref=min_pts_ref,
                message=(
                    f"Found {len(grid_df)} pairs with {target_k} clusters; none had MinPts >= {min_pts_ref} "
                    f"with noise < {max_noise_pct:.1f}%, so best pair among MinPts >= {low_mp} was selected."
                ),
            )
        grid_sorted = grid_df.sort_values(["Noise (%)", "Silhouette"], ascending=[True, False])
        top = grid_sorted.iloc[0]
        return DBScanSearchResult(
            grid_df=grid_sorted,
            candidates_df=pd.DataFrame(),
            best_eps=float(top["EPS"]),
            best_min_pts=int(top["MinPts"]),
            min_pts_ref=min_pts_ref,
            message=(
                f"Found {len(grid_df)} pairs with {target_k} clusters, all with noise >= {max_noise_pct:.1f}%. "
                "Showing lowest-noise pair; consider raising the max noise % threshold."
            ),
        )

    candidates = candidates.sort_values("Silhouette", ascending=False)
    best_row = candidates.iloc[0]
    return DBScanSearchResult(
        grid_df=grid_df.sort_values("Silhouette", ascending=False),
        candidates_df=candidates,
        best_eps=float(best_row["EPS"]),
        best_min_pts=int(best_row["MinPts"]),
        min_pts_ref=min_pts_ref,
        message=(
            f"Found {len(grid_df)} pairs with {target_k} clusters "
            f"({len(candidates)} with MinPts >= {min_pts_ref} and noise < {max_noise_pct:.1f}%)."
        ),
    )


def run_dbscan(
    X_scaled: np.ndarray,
    eps: float,
    min_samples: int,
) -> ClusteringResult:
    """Run DBSCAN with explicit eps and min_samples."""
    if eps <= 0:
        raise ValueError("DBSCAN eps must be strictly positive.")
    if min_samples < 1:
        raise ValueError("DBSCAN MinPts (min_samples) must be >= 1.")

    t0 = time.perf_counter()
    model = DBSCAN(eps=float(eps), min_samples=int(min_samples))
    labels = model.fit_predict(X_scaled)
    elapsed = time.perf_counter() - t0

    return ClusteringResult(
        algorithm="DBSCAN",
        labels=labels,
        execution_time=elapsed,
        params={"eps": float(eps), "min_samples": int(min_samples)},
    )
