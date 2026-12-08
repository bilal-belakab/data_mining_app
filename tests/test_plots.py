"""Unit tests for src/plots.py and edge cases (< 3 features, dendrogram, tree plots)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.algorithms.cart import run_cart
from src.algorithms.hierarchical import compute_dendrogram_linkage
from src.algorithms.kmeans import run_kmeans
from src.algorithms.knn import run_knn_sweep
from src.k_selection import compute_k_selection
from src.metrics import evaluation
from src.plots import (
    boxplots_figure,
    cart_cv_alpha_figure,
    cart_feature_importance_figure,
    cart_tree_figure,
    cluster_sizes_comparison_figure,
    cluster_sizes_figure,
    confusion_matrix_figure,
    dendrogram_figure,
    elbow_silhouette_figure,
    inertia_histogram_figure,
    k_distance_figure,
    knn_all_metrics_figure,
    knn_precision_figure,
    metrics_bar_comparison_figure,
    missing_values_figure,
    pca_scatter_figure,
)
from src.ui_components import build_clustering_metrics_table, build_markdown_run_report
from src.preprocessing import PreprocessingSummary


def test_pca_scatter_handles_1d_2d_and_3d_gracefully():
    rng = np.random.RandomState(42)
    labels = np.array([0, 0, 1, 1, -1, 0, 1, 1])

    # 1 feature
    X1 = rng.randn(8, 1)
    fig1, note1 = pca_scatter_figure(X1, labels, "K-Means", dim=3)
    assert note1 is not None and "1 feature" in note1
    assert len(fig1.data) >= 2

    # 2 features requesting 3D falls back to 2D cleanly
    X2 = rng.randn(8, 2)
    fig2, note2 = pca_scatter_figure(X2, labels, "DBSCAN", dim=3)
    assert note2 is not None and "2 features" in note2
    assert len(fig2.data) >= 2

    # 4 features with 3D works cleanly
    X4 = rng.randn(8, 4)
    fig4, note4 = pca_scatter_figure(X4, labels, "K-Means", centers=np.zeros((2, 4)), dim=3)
    assert note4 is None
    assert len(fig4.data) == 4  # 2 clusters + noise + centroids


def test_all_chart_builders_produce_figures():
    rng = np.random.RandomState(42)
    df = pd.DataFrame(
        {
            "a": rng.randn(60),
            "b": rng.randn(60) + 2.0,
            "c": [np.nan if i % 5 == 0 else float(i) for i in range(60)],
        }
    )
    assert len(boxplots_figure(df, ["a", "b"]).data) == 2
    assert len(missing_values_figure(df).data) == 1

    X = rng.randn(60, 3)
    k_res = compute_k_selection(X, k_min=1, k_max=5)
    assert len(elbow_silhouette_figure(k_res).data) == 2

    km = run_kmeans(X, k=3)
    ev = evaluation(X, km.labels)
    metrics_df = build_clustering_metrics_table({"K-Means": ev})
    assert len(inertia_histogram_figure(metrics_df, baseline_k1_inertia=180.0).data) == 1
    assert len(metrics_bar_comparison_figure(metrics_df, ["Silhouette"], "Sil").data) == 1
    assert len(cluster_sizes_figure(km.labels).data) == 1
    assert len(cluster_sizes_comparison_figure({"K-Means": km.labels}).data) >= 1
    assert len(k_distance_figure(np.sort(rng.rand(60)), 4, chosen_eps=0.5).data) == 1

    Z, sampled, orig_n, used_n = compute_dendrogram_linkage(X, max_samples=150)
    fig_dend = dendrogram_figure(Z, k=3, sampled=sampled, original_n=orig_n, used_n=used_n)
    plt.close(fig_dend)

    y_ser = pd.Series(["c0" if i < 30 else "c1" for i in range(60)])
    df_feat = pd.DataFrame(X, columns=["x1", "x2", "x3"])
    sweep = run_knn_sweep(df_feat, y_ser, k_min=1, k_max=5)
    assert len(knn_precision_figure(sweep.results_df, sweep.best_k_precision).data) == 2
    assert len(knn_all_metrics_figure(sweep.results_df).data) == 4
    assert len(confusion_matrix_figure(sweep.confusion_matrices[1], sweep.classes).data) == 1

    cart_res = run_cart(df_feat, y_ser, use_cv_pruning=True)
    fig_tree = cart_tree_figure(cart_res.model, cart_res.feature_names, cart_res.classes)
    plt.close(fig_tree)
    assert len(cart_cv_alpha_figure(cart_res.cv_path_df, cart_res.selected_cv_alpha or 0.0).data) == 1
    assert len(cart_feature_importance_figure(cart_res.feature_importances).data) == 1

    report = build_markdown_run_report(
        "synthetic.csv",
        PreprocessingSummary(60, 3, 60, 3),
        3,
        metrics_df,
        None,
    )
    assert "synthetic.csv" in report and "K-Means" in report
