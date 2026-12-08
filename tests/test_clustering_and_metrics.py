"""Unit tests for all 5 clustering algorithms and TP3 evaluation()."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

from src.algorithms.dbscan import compute_k_distance, run_dbscan, search_dbscan_params
from src.algorithms.hierarchical import compute_dendrogram_linkage, run_agnes, run_diana
from src.algorithms.kmeans import run_kmeans
from src.algorithms.kmedoids import run_kmedoids
from src.metrics import evaluation


def test_five_clustering_algorithms_and_evaluation():
    X, y = make_blobs(n_samples=90, centers=3, n_features=4, cluster_std=0.35, random_state=42)
    X_scaled = StandardScaler().fit_transform(X)
    y_ser = pd.Series([f"cls_{v}" for v in y])

    km = run_kmeans(X_scaled, k=3, n_init=10, random_state=42)
    md = run_kmedoids(X_scaled, k=3, method="pam", init="k-medoids++", random_state=42)
    ag = run_agnes(X_scaled, k=3, linkage_method="ward")
    dn = run_diana(X_scaled, k=3, random_state=42)

    dist_k, mp_ref = compute_k_distance(X_scaled)
    assert len(dist_k) == 90 and mp_ref == 5

    db_search = search_dbscan_params(X_scaled, target_k=3, max_noise_pct=15.0, random_state=42)
    assert db_search.best_eps is not None and db_search.best_min_pts is not None
    db = run_dbscan(X_scaled, eps=db_search.best_eps, min_samples=db_search.best_min_pts)

    for res in (km, md, ag, dn, db):
        ev = evaluation(X_scaled, res.labels, y_true=y_ser, execution_time=res.execution_time)
        assert ev["Clusters"] == 3
        assert ev["Silhouette"] > 0.5
        assert ev["ARI"] > 0.75
        assert ev["V-measure"] > 0.75

        # Without label column: ARI and V-measure omitted
        ev_nolab = evaluation(X_scaled, res.labels, y_true=None)
        assert "ARI" not in ev_nolab and "V-measure" not in ev_nolab


def test_evaluation_excludes_noise_from_inertia_and_silhouette():
    X = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0], [50.0, 50.0]])
    labels = np.array([0, 0, 1, 1, -1])
    y_true = np.array(["A", "A", "B", "B", "C"])

    ev = evaluation(X, labels, y_true=y_true)
    # Noise point [50, 50] must NOT inflate inertia
    assert ev["Inertia"] < 0.05
    assert ev["Noise (%)"] == pytest.approx(20.0)
    assert ev["Clusters"] == 2
    assert ev["ARI"] == pytest.approx(1.0)


def test_dendrogram_sampling_and_edge_cases():
    X, _ = make_blobs(n_samples=200, centers=3, n_features=3, random_state=42)
    Z, sampled, orig_n, used_n = compute_dendrogram_linkage(X, max_samples=100, random_state=42)
    assert sampled is True
    assert orig_n == 200 and used_n == 100
    assert Z.shape == (99, 4)

    with pytest.raises(ValueError):
        run_kmeans(X, k=500)
