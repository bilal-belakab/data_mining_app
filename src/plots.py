"""Figure builders for Data, K-Selection, Clustering, Comparison, and Classification tabs.

Uses Plotly for interactive charts and Matplotlib only for dendrogram and sklearn plot_tree.
Contains zero Streamlit calls.
"""

from __future__ import annotations

from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.cluster.hierarchy import dendrogram
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeClassifier, plot_tree

from src.k_selection import KSelectionResult

CLUSTER_PALETTE = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
]
NOISE_COLOR = "#94a3b8"


def boxplots_figure(df: pd.DataFrame, numeric_cols: list[str], standardize: bool = False) -> go.Figure:
    """Interactive Plotly boxplots for numeric columns (TP1 Cell 4)."""
    fig = go.Figure()
    cols = numeric_cols[:25]
    for idx, col in enumerate(cols):
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            continue
        vals = s
        if standardize:
            std = float(s.std(ddof=0))
            vals = (s - float(s.mean())) / std if std > 0 else (s - float(s.mean()))
        fig.add_trace(
            go.Box(
                y=vals,
                name=str(col),
                marker_color=CLUSTER_PALETTE[idx % len(CLUSTER_PALETTE)],
                boxpoints="outliers",
            )
        )
    title = "Numeric Feature Boxplots (Z-score Standardized)" if standardize else "Numeric Feature Boxplots"
    if len(numeric_cols) > 25:
        title += f" (first 25 of {len(numeric_cols)})"
    fig.update_layout(
        title=title,
        yaxis_title="Standardized Value" if standardize else "Value",
        showlegend=False,
        height=430,
        margin=dict(l=40, r=20, t=50, b=80),
    )
    return fig


def missing_values_figure(df: pd.DataFrame) -> go.Figure:
    """Bar chart of missing-value percentage per column."""
    miss_pct = (df.isna().mean() * 100).sort_values(ascending=True)
    miss_pct = miss_pct[miss_pct > 0]
    fig = go.Figure()
    if miss_pct.empty:
        fig.add_annotation(text="No missing values in the dataset.", showarrow=False, font=dict(size=14))
        fig.update_layout(title="Missing Values (%)", height=260)
        return fig

    fig.add_trace(
        go.Bar(
            x=miss_pct.values,
            y=miss_pct.index.astype(str),
            orientation="h",
            marker_color="#ef4444",
            text=[f"{v:.1f}%" for v in miss_pct.values],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Missing Values per Column (%)",
        xaxis_title="Missing (%)",
        xaxis=dict(range=[0, max(105.0, float(miss_pct.max()) * 1.15)]),
        height=max(280, min(600, 28 * len(miss_pct) + 100)),
        margin=dict(l=40, r=40, t=50, b=40),
    )
    return fig


def elbow_silhouette_figure(k_result: KSelectionResult, title: str = "Elbow Method & Silhouette Score") -> go.Figure:
    """Dual-axis Plotly chart for Inertia (Elbow) and Silhouette score (TP2/TP3)."""
    df_res = k_result.results_df
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Scatter(
            x=df_res["k"],
            y=df_res["inertia"],
            mode="lines+markers",
            name="Inertia (SSE)",
            line=dict(color="#2563eb", width=2.5),
            marker=dict(size=8),
        ),
        secondary_y=False,
    )

    sil_df = df_res.dropna(subset=["silhouette"])
    if not sil_df.empty:
        fig.add_trace(
            go.Scatter(
                x=sil_df["k"],
                y=sil_df["silhouette"],
                mode="lines+markers",
                name="Silhouette Score",
                line=dict(color="#16a34a", width=2.2, dash="dot"),
                marker=dict(size=8, symbol="square"),
            ),
            secondary_y=True,
        )

    if k_result.elbow_k is not None:
        fig.add_vline(
            x=k_result.elbow_k,
            line_dash="dash",
            line_color="#dc2626",
            annotation_text=f"Elbow K={k_result.elbow_k}",
            annotation_position="top left",
        )

    if k_result.silhouette_k is not None and k_result.silhouette_k != k_result.elbow_k:
        fig.add_vline(
            x=k_result.silhouette_k,
            line_dash="dot",
            line_color="#16a34a",
            annotation_text=f"Best Sil K={k_result.silhouette_k}",
            annotation_position="bottom right",
        )

    fig.update_layout(
        title=dict(text=title, y=0.96),
        xaxis=dict(title="Number of Clusters (K)", dtick=1),
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
        height=440,
        margin=dict(l=50, r=50, t=55, b=75),
    )
    fig.update_yaxes(title_text="Within-Cluster Inertia (SSE)", secondary_y=False, color="#2563eb")
    fig.update_yaxes(title_text="Silhouette Score", secondary_y=True, color="#16a34a")
    return fig


def pca_scatter_figure(
    X_scaled: np.ndarray,
    labels: np.ndarray,
    algorithm_name: str,
    centers: Optional[np.ndarray] = None,
    medoid_indices: Optional[np.ndarray] = None,
    dim: int = 2,
    random_state: int = 42,
) -> tuple[go.Figure, Optional[str]]:
    """Create interactive 2D or 3D PCA scatter plot with centroids/medoids and DBSCAN noise."""
    n_samples, n_features = X_scaled.shape
    note: Optional[str] = None
    requested_3d = dim == 3

    if n_features == 1:
        X_proj = np.column_stack([X_scaled[:, 0], np.zeros(n_samples)])
        axis_labels = ["Feature 1 (scaled)", "Constant (0)"]
        use_3d = False
        note = "Dataset has 1 feature; displayed as 2D scatter with y = 0."
    elif n_features == 2:
        pca = PCA(n_components=2, random_state=random_state)
        X_proj = pca.fit_transform(X_scaled)
        var = pca.explained_variance_ratio_ * 100
        axis_labels = [f"PC1 ({var[0]:.1f}%)", f"PC2 ({var[1]:.1f}%)"]
        use_3d = False
        if requested_3d:
            note = "Dataset has only 2 features; 3D PCA requires >= 3 features, showing 2D projection."
    else:
        n_comp = 3 if requested_3d else 2
        pca = PCA(n_components=n_comp, random_state=random_state)
        X_proj = pca.fit_transform(X_scaled)
        var = pca.explained_variance_ratio_ * 100
        axis_labels = [f"PC{i + 1} ({var[i]:.1f}%)" for i in range(n_comp)]
        use_3d = requested_3d

    # Prepare cluster centers / medoids in projected space
    center_proj: Optional[np.ndarray] = None
    center_label = "Centroids"
    if medoid_indices is not None and len(medoid_indices) > 0:
        center_proj = X_proj[np.asarray(medoid_indices, dtype=int)]
        center_label = "Medoids"
    elif centers is not None and len(centers) > 0:
        if n_features == 1:
            center_proj = np.column_stack([centers[:, 0], np.zeros(len(centers))])
        else:
            center_proj = pca.transform(centers)

    fig = go.Figure()
    labels_arr = np.asarray(labels)
    unique_labels = sorted(set(labels_arr.tolist()))

    for lbl in unique_labels:
        mask = labels_arr == lbl
        if lbl == -1:
            name = f"Noise (-1) [{int(mask.sum())}]"
            color = NOISE_COLOR
            symbol = "x"
            size = 7 if not use_3d else 4
            opacity = 0.85
        else:
            name = f"Cluster {lbl} [{int(mask.sum())}]"
            color = CLUSTER_PALETTE[int(lbl) % len(CLUSTER_PALETTE)]
            symbol = "circle"
            size = 6 if not use_3d else 4
            opacity = 0.78

        if use_3d:
            fig.add_trace(
                go.Scatter3d(
                    x=X_proj[mask, 0],
                    y=X_proj[mask, 1],
                    z=X_proj[mask, 2],
                    mode="markers",
                    name=name,
                    marker=dict(size=size, color=color, symbol=symbol, opacity=opacity),
                )
            )
        else:
            fig.add_trace(
                go.Scatter(
                    x=X_proj[mask, 0],
                    y=X_proj[mask, 1],
                    mode="markers",
                    name=name,
                    marker=dict(size=size, color=color, symbol=symbol, opacity=opacity),
                )
            )

    if center_proj is not None:
        if use_3d:
            fig.add_trace(
                go.Scatter3d(
                    x=center_proj[:, 0],
                    y=center_proj[:, 1],
                    z=center_proj[:, 2],
                    mode="markers",
                    name=center_label,
                    marker=dict(size=8, color="#dc2626", symbol="diamond", line=dict(color="white", width=1)),
                )
            )
        else:
            fig.add_trace(
                go.Scatter(
                    x=center_proj[:, 0],
                    y=center_proj[:, 1],
                    mode="markers",
                    name=center_label,
                    marker=dict(size=14, color="#dc2626", symbol="x", line=dict(color="white", width=1.5)),
                )
            )

    title = f"{algorithm_name} ({'3D' if use_3d else '2D'} PCA)"
    if use_3d:
        fig.update_layout(
            title=title,
            scene=dict(
                xaxis_title=axis_labels[0],
                yaxis_title=axis_labels[1],
                zaxis_title=axis_labels[2],
            ),
            height=520,
            margin=dict(l=10, r=10, t=50, b=10),
        )
    else:
        fig.update_layout(
            title=title,
            xaxis_title=axis_labels[0],
            yaxis_title=axis_labels[1],
            height=460,
            margin=dict(l=40, r=20, t=50, b=40),
        )
    return fig, note


def dendrogram_figure(
    Z: np.ndarray,
    k: Optional[int] = None,
    linkage_method: str = "ward",
    sampled: bool = False,
    original_n: int = 0,
    used_n: int = 0,
    show_cut_line: bool = True,
    title: Optional[str] = None,
    y_label: str = "Merge Distance",
) -> plt.Figure:
    """Matplotlib dendrogram (TP3 Cell 12) with optional cut line for K clusters.

    Defaults draw the AGNES title/axis; pass title / y_label to reuse it for another method (DIANA).
    """
    fig, ax = plt.subplots(figsize=(10, 4.8))
    dendrogram(
        Z,
        truncate_mode="lastp",
        p=25,
        leaf_rotation=45,
        leaf_font_size=9,
        show_contracted=True,
        ax=ax,
    )
    if title is None:
        title = f"AGNES Dendrogram ({linkage_method.title()} Linkage)"
    if sampled:
        title += f" — sampled {used_n} of {original_n} rows"
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Sample Groups / Cluster Sizes")
    ax.set_ylabel(y_label)

    if show_cut_line and k is not None and 1 < k <= Z.shape[0]:
        cut_h = 0.5 * (float(Z[-k, 2]) + float(Z[-(k - 1), 2]))
        ax.axhline(y=cut_h, color="#dc2626", linestyle="--", linewidth=1.6, label=f"Cut for K={k} (h={cut_h:.2f})")
        ax.legend(loc="upper right")

    fig.tight_layout()
    return fig


def k_distance_figure(
    dist_k: np.ndarray,
    min_pts_ref: int,
    chosen_eps: Optional[float] = None,
) -> go.Figure:
    """Plotly k-distance graph for DBSCAN EPS inspection (TP3 Cell 15)."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=np.arange(len(dist_k)),
            y=dist_k,
            mode="lines",
            name=f"{min_pts_ref}-NN distance",
            line=dict(color="#2563eb", width=2),
        )
    )
    if chosen_eps is not None:
        fig.add_hline(
            y=chosen_eps,
            line_dash="dash",
            line_color="#dc2626",
            annotation_text=f"EPS = {chosen_eps:.4g}",
            annotation_position="top left",
        )
    fig.update_layout(
        title=f"k-Distance Graph (MinPts = {min_pts_ref})",
        xaxis_title="Points sorted by distance",
        yaxis_title=f"Distance to {min_pts_ref}-th nearest neighbor",
        height=380,
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


def cluster_sizes_figure(labels: np.ndarray, title: str = "Cluster Sizes") -> go.Figure:
    """Bar chart / histogram of cluster sizes (marking -1 Noise distinctly)."""
    vals, counts = np.unique(labels, return_counts=True)
    order = np.argsort(vals)
    vals, counts = vals[order], counts[order]
    names = ["Noise (-1)" if int(v) == -1 else f"Cluster {int(v)}" for v in vals]
    colors = [NOISE_COLOR if int(v) == -1 else CLUSTER_PALETTE[int(v) % len(CLUSTER_PALETTE)] for v in vals]

    fig = go.Figure(
        data=[
            go.Bar(
                x=names,
                y=counts,
                marker_color=colors,
                text=counts,
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title=title,
        xaxis_title="Cluster",
        yaxis_title="Number of Samples",
        yaxis=dict(range=[0, max(1, int(counts.max())) * 1.15]),
        height=340,
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


def inertia_histogram_figure(metrics_df: pd.DataFrame, baseline_k1_inertia: Optional[float] = None) -> go.Figure:
    """Bar chart / histogram of Inertia (SSE) across clustering methods (TP3 Cell 24)."""
    df_plot = metrics_df.dropna(subset=["Inertia"])
    fig = go.Figure()
    colors = [CLUSTER_PALETTE[i % len(CLUSTER_PALETTE)] for i in range(len(df_plot))]
    fig.add_trace(
        go.Bar(
            x=df_plot.index.tolist(),
            y=df_plot["Inertia"],
            marker_color=colors,
            text=[f"{v:,.1f}" for v in df_plot["Inertia"]],
            textposition="outside",
        )
    )
    if baseline_k1_inertia is not None:
        fig.add_hline(
            y=baseline_k1_inertia,
            line_dash="dot",
            line_color="#dc2626",
            annotation_text=f"K=1 Baseline ({baseline_k1_inertia:,.1f})",
            annotation_position="top right",
        )
    max_y = float(df_plot["Inertia"].max()) if not df_plot.empty else 1.0
    if baseline_k1_inertia is not None:
        max_y = max(max_y, baseline_k1_inertia)
    fig.update_layout(
        title="Inertia (SSE) Comparison Across Clustering Methods (lower is tighter)",
        xaxis_title="Algorithm",
        yaxis_title="Inertia (SSE, noise excluded)",
        yaxis=dict(range=[0, max_y * 1.18]),
        height=420,
        margin=dict(l=50, r=20, t=55, b=40),
    )
    return fig


def metrics_bar_comparison_figure(metrics_df: pd.DataFrame, metric_cols: list[str], title: str) -> go.Figure:
    """Side-by-side subplots comparing Silhouette, ARI, V-measure, etc. (TP3 Cell 22)."""
    available = [m for m in metric_cols if m in metrics_df.columns]
    if not available:
        return go.Figure()

    fig = make_subplots(rows=1, cols=len(available), subplot_titles=available)
    algos = metrics_df.index.tolist()
    colors = [CLUSTER_PALETTE[i % len(CLUSTER_PALETTE)] for i in range(len(algos))]

    for col_idx, metric in enumerate(available, start=1):
        vals = metrics_df[metric].tolist()
        fig.add_trace(
            go.Bar(
                x=algos,
                y=vals,
                marker_color=colors,
                text=[f"{v:.3f}" if pd.notna(v) else "N/A" for v in vals],
                textposition="outside",
                showlegend=False,
            ),
            row=1,
            col=col_idx,
        )

    fig.update_layout(
        title=title,
        height=400,
        margin=dict(l=40, r=20, t=70, b=50),
    )
    return fig


def cluster_sizes_comparison_figure(all_labels: dict[str, np.ndarray]) -> go.Figure:
    """Grouped bar chart of cluster size distributions across algorithms."""
    rows = []
    for algo, labs in all_labels.items():
        vals, counts = np.unique(labs, return_counts=True)
        for v, c in zip(vals, counts):
            rows.append(
                {
                    "Algorithm": algo,
                    "Cluster": "Noise (-1)" if int(v) == -1 else f"Cluster {int(v)}",
                    "Count": int(c),
                }
            )
    df_sizes = pd.DataFrame(rows)
    fig = px.bar(
        df_sizes,
        x="Algorithm",
        y="Count",
        color="Cluster",
        barmode="group",
        title="Cluster Size Distribution per Algorithm",
    )
    fig.update_layout(height=380, margin=dict(l=40, r=20, t=55, b=40))
    return fig


def knn_precision_figure(results_df: pd.DataFrame, best_k_precision: int) -> go.Figure:
    """Precision vs k plot highlighting the best k (TP5 Cell 17)."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=results_df.index,
            y=results_df["Precision"],
            mode="lines+markers",
            name="Precision",
            line=dict(color="#2563eb", width=2.5),
            marker=dict(size=8),
        )
    )
    best_prec = float(results_df.loc[best_k_precision, "Precision"])
    fig.add_trace(
        go.Scatter(
            x=[best_k_precision],
            y=[best_prec],
            mode="markers",
            name=f"Best k = {best_k_precision} ({best_prec:.3f})",
            marker=dict(size=16, color="rgba(0,0,0,0)", line=dict(color="#dc2626", width=3)),
        )
    )
    fig.update_layout(
        title="KNN Precision as a Function of k",
        xaxis=dict(title="k (number of neighbors)", dtick=1),
        yaxis_title="Precision",
        height=390,
        margin=dict(l=40, r=20, t=55, b=40),
    )
    return fig


def knn_all_metrics_figure(results_df: pd.DataFrame) -> go.Figure:
    """All KNN metrics (Accuracy, Precision, Recall, F-measure) vs k (TP5 Cell 18)."""
    fig = go.Figure()
    for col, color in [
        ("Accuracy", "#2563eb"),
        ("Precision", "#16a34a"),
        ("Recall", "#f59e0b"),
        ("F-measure", "#dc2626"),
    ]:
        if col in results_df.columns:
            fig.add_trace(
                go.Scatter(
                    x=results_df.index,
                    y=results_df[col],
                    mode="lines+markers",
                    name=col,
                    line=dict(color=color, width=2.2),
                )
            )
    fig.update_layout(
        title="KNN Evaluation Metrics vs. k",
        xaxis=dict(title="k (number of neighbors)", dtick=1),
        yaxis_title="Score",
        yaxis=dict(range=[0, 1.05]),
        height=400,
        margin=dict(l=40, r=20, t=55, b=40),
    )
    return fig


def confusion_matrix_figure(
    cm: np.ndarray,
    classes: list[Any],
    title: str = "Confusion Matrix",
    color_scale: str = "Blues",
) -> go.Figure:
    """Plotly annotated confusion matrix heatmap."""
    labels_str = [str(c) for c in classes]
    fig = px.imshow(
        cm,
        x=labels_str,
        y=labels_str,
        text_auto="d",
        color_continuous_scale=color_scale,
        labels=dict(x="Predicted Class", y="True Class", color="Count"),
        title=title,
    )
    fig.update_layout(height=380, margin=dict(l=40, r=20, t=55, b=40))
    return fig


def cart_tree_figure(
    model: DecisionTreeClassifier,
    feature_names: list[str],
    class_names: list[Any],
) -> plt.Figure:
    """Matplotlib plot_tree visualization for CART (TP7 Cell 10)."""
    depth = max(1, int(model.get_depth()))
    n_leaves = max(1, int(model.get_n_leaves()))
    width = min(22.0, max(9.0, n_leaves * 1.4))
    height = min(14.0, max(5.0, depth * 1.5 + 1.5))

    fig, ax = plt.subplots(figsize=(width, height))
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=[str(c) for c in class_names],
        filled=True,
        rounded=True,
        fontsize=9,
        ax=ax,
    )
    ax.set_title("CART Decision Tree", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


def cart_cv_alpha_figure(cv_df: pd.DataFrame, selected_alpha: float) -> go.Figure:
    """Plotly CV accuracy vs ccp_alpha pruning curve (TP7 Cell 10)."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=cv_df["ccp_alpha"],
            y=cv_df["cv_mean"],
            error_y=dict(type="data", array=cv_df["cv_std"], visible=True),
            mode="lines+markers",
            name="5-fold CV Accuracy",
            line=dict(color="#0d9488", width=2.2),
        )
    )
    fig.add_vline(
        x=selected_alpha,
        line_dash="dash",
        line_color="#dc2626",
        annotation_text=f"Selected alpha = {selected_alpha:.5f}",
    )
    fig.update_layout(
        title="CART Cost-Complexity Pruning (5-Fold CV Accuracy vs. ccp_alpha)",
        xaxis_title="ccp_alpha",
        yaxis_title="Mean CV Accuracy",
        height=380,
        margin=dict(l=40, r=20, t=55, b=40),
    )
    return fig


def cart_feature_importance_figure(imp_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of CART feature importances."""
    df_top = imp_df.head(20).iloc[::-1]
    fig = go.Figure(
        data=[
            go.Bar(
                x=df_top["Importance"],
                y=df_top["Feature"],
                orientation="h",
                marker_color="#6366f1",
                text=[f"{v:.3f}" for v in df_top["Importance"]],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title="CART Feature Importances",
        xaxis_title="Importance (Gini / Entropy reduction)",
        xaxis=dict(range=[0, max(0.1, float(df_top["Importance"].max()) * 1.18)]),
        height=max(280, min(550, 26 * len(df_top) + 100)),
        margin=dict(l=40, r=40, t=50, b=40),
    )
    return fig


def classification_comparison_figure(
    comp_df: pd.DataFrame,
    title: str = "Performance Comparison: KNN vs CART",
) -> go.Figure:
    """Grouped bar chart comparing Accuracy, Precision, Recall, and F-measure across classifiers."""
    metric_cols = [c for c in ["Accuracy", "Precision", "Recall", "F-measure"] if c in comp_df.columns]
    if not metric_cols or comp_df.empty:
        return go.Figure()

    palette = ["#38bdf8", "#2a9d8f", "#a78bfa", "#f4a261"]
    fig = go.Figure()
    for idx, model_name in enumerate(comp_df.index.tolist()):
        vals = [float(comp_df.loc[model_name, m]) for m in metric_cols]
        fig.add_trace(
            go.Bar(
                name=str(model_name),
                x=metric_cols,
                y=vals,
                marker_color=palette[idx % len(palette)],
                text=[f"{v:.3f}" for v in vals],
                textposition="outside",
            )
        )

    fig.update_layout(
        title=title,
        barmode="group",
        yaxis=dict(title="Score", range=[0, 1.08]),
        xaxis_title="Metric",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=420,
        margin=dict(l=40, r=20, t=75, b=50),
    )
    return fig
