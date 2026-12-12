"""Hierarchical clustering algorithms: AGNES (agglomerative) and DIANA (divisive).

Derived from TPs/tp3/tp3.ipynb (Cells 11, 12).
"""

from __future__ import annotations

import time
from typing import Tuple

import numpy as np
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import pairwise_distances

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


def _split_cluster(D: np.ndarray, members: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split one cluster in two with DIANA's splinter-group procedure.

    1. The object with the largest average dissimilarity to the other members
       starts the splinter group S.
    2. Repeatedly, for every object i still in the old group R compute
           diff(i) = avg dissimilarity of i to the rest of R  -  avg dissimilarity of i to S
       and move the object with the largest diff to S, as long as that diff is > 0
       (and R keeps at least one object).
    """
    m = len(members)
    sub = D[np.ix_(members, members)]  # zero diagonal

    in_s = np.zeros(m, dtype=bool)
    first = int(np.argmax(sub.sum(axis=1) / (m - 1)))
    in_s[first] = True

    sum_s = sub[:, first].copy()  # distance of every object to the objects of S
    sum_r = sub.sum(axis=1) - sub[:, first]  # distance of every object to the objects of R (self counts 0)
    n_s, n_r = 1, m - 1

    while n_r > 1:
        diff = sum_r / (n_r - 1) - sum_s / n_s
        diff[in_s] = -np.inf
        cand = int(np.argmax(diff))
        if diff[cand] <= 0.0:
            break
        in_s[cand] = True
        sum_s += sub[:, cand]
        sum_r -= sub[:, cand]
        n_s += 1
        n_r -= 1

    return members[~in_s], members[in_s]


def _diana_splits(D: np.ndarray) -> list[tuple[int, int, int, np.ndarray, np.ndarray, float]]:
    """Run DIANA on a full distance matrix until every cluster is a single object.

    At each step the cluster with the largest diameter (largest pairwise distance
    inside it) is split. Returns the n-1 splits in the order they happen, each as
    (parent_id, child_a_id, child_b_id, members_a, members_b, height) where height
    is the diameter of the parent cluster. Heights never increase from one split to
    the next.
    """
    n = D.shape[0]
    clusters: dict[int, np.ndarray] = {0: np.arange(n)}
    diameter: dict[int, float] = {0: float(D.max()) if n > 0 else 0.0}
    active: list[int] = [0] if n >= 2 else []
    next_id = 1
    splits: list[tuple[int, int, int, np.ndarray, np.ndarray, float]] = []

    while active:
        # largest diameter first; on ties the oldest cluster (smallest id) goes first
        pick = max(active, key=lambda c: (diameter[c], -c))
        active.remove(pick)
        members = clusters.pop(pick)
        height = diameter.pop(pick)

        part_a, part_b = _split_cluster(D, members)
        id_a, id_b = next_id, next_id + 1
        next_id += 2
        splits.append((pick, id_a, id_b, part_a, part_b, height))

        for cid, part in ((id_a, part_a), (id_b, part_b)):
            clusters[cid] = part
            if len(part) >= 2:
                diameter[cid] = float(D[np.ix_(part, part)].max())
                active.append(cid)

    return splits


def _labels_from_splits(splits: list, n: int, k: int) -> np.ndarray:
    """Cluster labels after the first k-1 splits (labels are numbered by smallest member index)."""
    current: dict[int, np.ndarray] = {0: np.arange(n)}
    for parent, id_a, id_b, part_a, part_b, _height in splits[: k - 1]:
        del current[parent]
        current[id_a] = part_a
        current[id_b] = part_b

    labels = np.zeros(n, dtype=int)
    for label, members in enumerate(sorted(current.values(), key=lambda mem: int(mem.min()))):
        labels[members] = label
    return labels


def _splits_to_linkage(splits: list, n: int) -> np.ndarray:
    """Turn the split history into a scipy linkage matrix (read backwards, splits become merges)."""
    Z = np.zeros((max(n - 1, 0), 4), dtype=float)
    node_of: dict[int, int] = {}  # cluster id -> scipy node id of the merge that creates it
    for row, (parent, id_a, id_b, part_a, part_b, height) in enumerate(reversed(splits)):
        node_a = int(part_a[0]) if len(part_a) == 1 else node_of[id_a]
        node_b = int(part_b[0]) if len(part_b) == 1 else node_of[id_b]
        low, high = sorted((node_a, node_b))
        Z[row] = (low, high, height, len(part_a) + len(part_b))
        node_of[parent] = n + row
    return Z


def run_diana(
    X_scaled: np.ndarray,
    k: int,
) -> ClusteringResult:
    """Original DIANA (Kaufman & Rousseeuw, 1990): divisive hierarchical clustering.

    Euclidean distances. The algorithm is deterministic (no random_state). The full
    split tree is returned as a scipy linkage matrix in result.extra["linkage"] so a
    dendrogram can be drawn; its top k-1 splits are exactly the ones used for the labels.
    """
    n_samples = X_scaled.shape[0]
    if k < 1 or k > n_samples:
        raise ValueError(f"Number of clusters K={k} must be between 1 and {n_samples} (sample count).")

    if n_samples > MAX_PAIRWISE_ROWS:
        raise ValueError(
            f"DIANA is limited to {MAX_PAIRWISE_ROWS:,} rows (this data has {n_samples:,}) to avoid running out of memory."
        )

    t0 = time.perf_counter()
    D = pairwise_distances(X_scaled)
    splits = _diana_splits(D)
    labels = _labels_from_splits(splits, n_samples, int(k))
    Z = _splits_to_linkage(splits, n_samples)
    elapsed = time.perf_counter() - t0

    return ClusteringResult(
        algorithm="DIANA",
        labels=labels,
        execution_time=elapsed,
        params={"k": int(k)},
        extra={"linkage": Z},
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
