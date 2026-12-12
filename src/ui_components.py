"""Reusable Streamlit UI helpers for summaries, metrics tables, and formatted exports."""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd
import streamlit as st

from src.preprocessing import PreprocessingSummary


def render_preprocessing_summary(summary: PreprocessingSummary) -> None:
    """Display a structured before/after preprocessing summary box."""
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows (before -> after)", f"{summary.rows_after}", delta=f"{summary.rows_after - summary.rows_before}")
    c2.metric("Features (before -> after)", f"{summary.cols_after}", delta=f"{summary.cols_after - summary.cols_before}")
    c3.metric("Duplicates dropped", f"{summary.duplicates_dropped}")
    c4.metric("Rows dropped (missing)", f"{summary.rows_dropped_missing}")

    details: list[str] = [f"**Scaling:** `{summary.scaling_applied}`"]
    if summary.ignored_categorical_cols:
        details.append(
            f"**Ignored categoricals ({len(summary.ignored_categorical_cols)}):** "
            + ", ".join(f"`{c}`" for c in summary.ignored_categorical_cols)
        )
    if summary.onehot_source_cols:
        details.append(
            f"**One-hot encoded ({len(summary.onehot_source_cols)} cols -> {summary.onehot_created_cols} binary cols):** "
            + ", ".join(f"`{c}`" for c in summary.onehot_source_cols)
        )
    if summary.ordinal_encoded_cols:
        details.append(
            f"**Ordinal encoded ({len(summary.ordinal_encoded_cols)}):** "
            + ", ".join(f"`{c}`" for c in summary.ordinal_encoded_cols)
        )
    if summary.dropped_missing_cols:
        details.append(
            f"**Dropped (> missing threshold):** " + ", ".join(f"`{c}`" for c in summary.dropped_missing_cols)
        )
    if summary.dropped_near_constant_cols:
        details.append(
            f"**Dropped (near-constant, {len(summary.dropped_near_constant_cols)}):** "
            + ", ".join(f"`{c}`" for c in summary.dropped_near_constant_cols)
        )
    if summary.custom_missing_replaced:
        items = [f"`{c}` ({n} values)" for c, n in summary.custom_missing_replaced.items()]
        details.append("**Custom values treated as missing:** " + ", ".join(items))
    if summary.outlier_affected_cells:
        items = [f"`{c}` ({n} cells)" for c, n in summary.outlier_affected_cells.items()]
        details.append("**Outlier treatment applied:** " + ", ".join(items))
    if summary.imputed_numeric_cols:
        items = [f"`{c}` ({n})" for c, n in summary.imputed_numeric_cols.items()]
        details.append("**Numeric imputed:** " + ", ".join(items))
    if summary.imputed_categorical_cols:
        items = [f"`{c}` ({n})" for c, n in summary.imputed_categorical_cols.items()]
        details.append("**Categorical imputed:** " + ", ".join(items))
    if summary.log1p_applied_cols:
        details.append("**log1p transformed:** " + ", ".join(f"`{c}`" for c in summary.log1p_applied_cols))
    for note in summary.notes:
        details.append(f"**Note:** {note}")

    st.info("\n\n".join(details))


def build_clustering_metrics_table(
    evaluations: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Format clustering evaluation dicts into a clean comparison DataFrame."""
    rows = []
    for algo, ev in evaluations.items():
        row: dict[str, Any] = {
            "Algorithm": algo,
            "Clusters": ev["Clusters"],
            "Inertia": ev["Inertia"],
            "Silhouette": ev["Silhouette"],
            "Davies-Bouldin": ev["Davies-Bouldin"],
            "Calinski-Harabasz": ev["Calinski-Harabasz"],
            "Noise (%)": ev["Noise (%)"],
            "Time (s)": ev["Execution time (s)"],
            "Cluster sizes": str(ev["Cluster sizes"]),
        }
        if "ARI" in ev:
            row["ARI"] = ev["ARI"]
            row["V-measure"] = ev["V-measure"]
        rows.append(row)

    df = pd.DataFrame(rows).set_index("Algorithm")
    ordered_cols = [
        c
        for c in [
            "Clusters",
            "Inertia",
            "Silhouette",
            "ARI",
            "V-measure",
            "Davies-Bouldin",
            "Calinski-Harabasz",
            "Noise (%)",
            "Time (s)",
            "Cluster sizes",
        ]
        if c in df.columns
    ]
    return df[ordered_cols]


def generate_comparison_summary_text(
    metrics_df: pd.DataFrame,
    has_label: bool,
    k: int,
) -> str:
    """Generate a concise textual summary of the clustering comparison."""
    if metrics_df.empty:
        return "Run at least one clustering algorithm to see a comparison summary."

    lines = [f"**Comparison Summary (Target K = {k}):**"]

    valid_sil = metrics_df["Silhouette"].dropna()
    if not valid_sil.empty:
        best_sil_algo = str(valid_sil.idxmax())
        lines.append(f"- **Highest Silhouette:** `{best_sil_algo}` (`{valid_sil.max():.4f}`).")

    valid_in = metrics_df["Inertia"].dropna()
    if not valid_in.empty:
        best_in_algo = str(valid_in.idxmin())
        lines.append(f"- **Lowest Inertia (SSE):** `{best_in_algo}` (`{valid_in.min():,.2f}`).")

    if has_label and "ARI" in metrics_df.columns:
        valid_ari = metrics_df["ARI"].dropna()
        if not valid_ari.empty:
            best_ari_algo = str(valid_ari.idxmax())
            lines.append(f"- **Best ARI vs. True Label:** `{best_ari_algo}` (`{valid_ari.max():.4f}`).")
        valid_vm = metrics_df["V-measure"].dropna()
        if not valid_vm.empty:
            best_vm_algo = str(valid_vm.idxmax())
            lines.append(f"- **Best V-measure vs. True Label:** `{best_vm_algo}` (`{valid_vm.max():.4f}`).")

    if "DBSCAN" in metrics_df.index:
        noise = float(metrics_df.loc["DBSCAN", "Noise (%)"])
        lines.append(f"- **DBSCAN Noise:** `{noise:.2f}%` of points labeled as outliers (`-1`).")

    valid_time = metrics_df["Time (s)"].dropna()
    if not valid_time.empty:
        fastest_algo = str(valid_time.idxmin())
        lines.append(f"- **Fastest Execution:** `{fastest_algo}` (`{valid_time.min():.4f}s`).")
    return "\n".join(lines)


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Convert a DataFrame to a GitHub-flavored Markdown table without external dependencies."""
    df_reset = df.reset_index()
    headers = [str(c) for c in df_reset.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df_reset.iterrows():
        vals = [str(row[c]).replace("|", "\\|") for c in df_reset.columns]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def build_markdown_run_report(
    dataset_name: str,
    summary: PreprocessingSummary,
    k: int | str,
    clustering_df: Optional[pd.DataFrame],
    params_df: Optional[pd.DataFrame],
    knn_best_row: Optional[dict[str, Any]] = None,
    cart_summary: Optional[dict[str, Any]] = None,
) -> str:
    """Create a downloadable Markdown report of the full analysis run."""
    parts = [
        f"# Data Mining Analysis Report — `{dataset_name}`",
        "",
        "## 1. Preprocessing Summary",
        f"- Rows: `{summary.rows_before}` -> `{summary.rows_after}` (duplicates dropped: `{summary.duplicates_dropped}`, missing-row drops: `{summary.rows_dropped_missing}`)",
        f"- Features: `{summary.cols_before}` -> `{summary.cols_after}`",
        f"- Scaling: `{summary.scaling_applied}`",
    ]
    if summary.ignored_categorical_cols:
        parts.append(f"- Ignored categorical columns: {', '.join(summary.ignored_categorical_cols)}")
    if summary.onehot_source_cols:
        parts.append(f"- One-hot encoded columns: {', '.join(summary.onehot_source_cols)} -> {summary.onehot_created_cols} columns")
    if summary.dropped_missing_cols:
        parts.append(f"- Dropped (> missing threshold): {', '.join(summary.dropped_missing_cols)}")
    if summary.dropped_near_constant_cols:
        parts.append(f"- Dropped (near-constant): {', '.join(summary.dropped_near_constant_cols)}")
    if summary.log1p_applied_cols:
        parts.append(f"- log1p applied: {', '.join(summary.log1p_applied_cols)}")

    parts.append("")
    parts.append(f"## 2. Clustering Comparison (K = {k})")
    if clustering_df is not None and not clustering_df.empty:
        parts.append(_df_to_markdown(clustering_df.round(4)))
    else:
        parts.append("_No clustering runs recorded._")

    if params_df is not None and not params_df.empty:
        parts.append("")
        parts.append("### Parameters Used")
        parts.append(_df_to_markdown(params_df))

    if knn_best_row or cart_summary:
        parts.append("")
        parts.append("## 3. Supervised Classification")
        if knn_best_row:
            parts.append(f"- **KNN (best k by CV F-measure; scores on the test set):** {knn_best_row}")
        if cart_summary:
            parts.append(f"- **CART:** {cart_summary}")

    return "\n".join(parts)
