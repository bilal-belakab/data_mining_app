"""Data Mining App (Streamlit)."""

from __future__ import annotations
import hashlib
import io
import json
from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import classification_report

from src.algorithms.cart import CARTResult, run_cart
from src.algorithms.dbscan import compute_k_distance, run_dbscan, search_dbscan_params
from src.algorithms.hierarchical import compute_dendrogram_linkage, run_agnes, run_diana
from src.algorithms.kmeans import ClusteringResult, run_kmeans
from src.algorithms.kmedoids import run_kmedoids
from src.algorithms.knn import KNNSweepResult, explain_knn_prediction, run_knn_sweep
from src.data_loader import (
    DEFAULT_MISSING_TOKENS,
    LoadedDataset,
    build_column_overview,
    compute_five_number_summary,
    infer_column_types,
    load_uploaded_file,
    suggest_id_columns,
)
from src.k_selection import compute_k_selection, compute_preprocessing_sensitivity
from src.metrics import evaluation
from src.plots import (
    boxplots_figure,
    cart_cv_alpha_figure,
    cart_feature_importance_figure,
    cart_tree_figure,
    classification_comparison_figure,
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
from src.preprocessing import (
    PreprocessedData,
    PreprocessingConfig,
    run_preprocessing,
    suggest_skewed_columns,
)
from src.ui_components import (
    build_clustering_metrics_table,
    build_markdown_run_report,
    generate_comparison_summary_text,
    render_preprocessing_summary,
)

ALL_ALGORITHMS = ["K-Means", "K-Medoids", "AGNES", "DIANA", "DBSCAN"]

st.set_page_config(
    page_title="Clustering Comparison App",
    page_icon="📊",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Cached Pure Computations
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def cached_load_dataset(
    raw_bytes: bytes,
    file_name: str,
    separator: str,
    has_header: bool,
    decimal: str,
    missing_tokens: tuple[str, ...],
) -> LoadedDataset:
    return load_uploaded_file(
        raw_bytes=raw_bytes,
        file_name=file_name,
        separator=separator,
        has_header=has_header,
        decimal=decimal,
        missing_tokens=missing_tokens,
    )


@st.cache_data(show_spinner=False)
def cached_preprocess(
    df: pd.DataFrame,
    feature_cols: tuple[str, ...],
    column_types_items: tuple[tuple[str, str], ...],
    label_col: Optional[str],
    config: PreprocessingConfig,
) -> PreprocessedData:
    return run_preprocessing(
        df=df,
        feature_cols=list(feature_cols),
        column_types=dict(column_types_items),
        label_col=label_col,
        config=config,
    )


@st.cache_data(show_spinner=False)
def cached_k_selection(
    X_scaled: np.ndarray,
    k_min: int,
    k_max: int,
    random_state: int,
    n_init: int,
):
    return compute_k_selection(
        X_scaled=X_scaled,
        k_min=k_min,
        k_max=k_max,
        random_state=random_state,
        n_init=n_init,
    )


@st.cache_data(show_spinner=False)
def cached_sensitivity(
    df: pd.DataFrame,
    feature_cols: tuple[str, ...],
    column_types_items: tuple[tuple[str, str], ...],
    label_col: Optional[str],
    base_config: PreprocessingConfig,
    k_min: int,
    k_max: int,
    random_state: int,
):
    return compute_preprocessing_sensitivity(
        df_raw=df,
        feature_cols=list(feature_cols),
        column_types=dict(column_types_items),
        label_col=label_col,
        base_config=base_config,
        k_min=k_min,
        k_max=k_max,
        random_state=random_state,
    )


@st.cache_data(show_spinner=False)
def cached_dbscan_search(
    X_scaled: np.ndarray,
    target_k: int,
    max_noise_pct: float,
    min_pts_max: int,
    random_state: int,
):
    return search_dbscan_params(
        X_scaled=X_scaled,
        target_k=target_k,
        max_noise_pct=max_noise_pct,
        min_pts_max=min_pts_max,
        random_state=random_state,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_missing_tokens(raw_text: str) -> tuple[str, ...]:
    tokens = [part.strip() for part in raw_text.split(",")]
    # Preserve explicit empty token if user includes trailing/double comma or ""
    parsed: list[str] = []
    for tok in tokens:
        if tok in ('""', "''"):
            parsed.append("")
        else:
            parsed.append(tok)
    if "" not in parsed:
        parsed.append("")
    return tuple(dict.fromkeys(parsed))


def _parse_custom_values(raw_text: str) -> tuple[Any, ...]:
    vals = [v.strip() for v in raw_text.split(",") if v.strip() != ""]
    return tuple(vals)


def _compute_pipeline_signature(
    file_name: str,
    file_size: int,
    feature_cols: list[str],
    column_types: dict[str, str],
    label_col: Optional[str],
    config: PreprocessingConfig,
) -> str:
    payload = {
        "file": file_name,
        "size": file_size,
        "features": feature_cols,
        "types": column_types,
        "label": label_col,
        "config": repr(config),
        "dataset": st.session_state.get("last_dataset_key"),
    }
    return hashlib.md5(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "global_k": 3,
        "clustering_results": {},
        "clustering_evaluations": {},
        "dbscan_search": None,
        "knn_result": None,
        "cart_result": None,
        "export_figures_plotly": {},
        "export_figures_mpl": {},
        "last_pipeline_sig": None,
        "last_dataset_key": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _clear_downstream_results() -> None:
    st.session_state["clustering_results"] = {}
    st.session_state["clustering_evaluations"] = {}
    st.session_state["dbscan_search"] = None
    st.session_state["knn_result"] = None
    st.session_state["cart_result"] = None
    st.session_state["export_figures_plotly"] = {}
    st.session_state["export_figures_mpl"] = {}
    st.session_state.pop("db_manual_eps_slider", None)
    st.session_state.pop("db_manual_mp_slider", None)


def _exclude_features(cols: tuple[str, ...]) -> None:
    """Callback: remove the given columns from the selected feature list."""
    st.session_state["selected_features"] = [
        c for c in st.session_state.get("selected_features", []) if c not in cols
    ]


def _apply_global_k(new_k: int, max_k: int) -> None:
    """Update both global_k and the sidebar global_k_input widget state safely."""
    clamped = max(2, min(int(max_k), int(new_k)))
    st.session_state["global_k"] = clamped
    st.session_state["global_k_input"] = clamped


def _choose_best_k(k_res) -> tuple[Optional[int], Optional[str]]:
    """Pick the best K between automatic Elbow K and Best Silhouette K."""
    elbow_k = k_res.elbow_k
    sil_k = k_res.silhouette_k
    if sil_k is not None and k_res.best_silhouette_score is not None:
        if elbow_k is None or elbow_k < 2:
            return int(sil_k), "silhouette"
        df_res = k_res.results_df
        elbow_rows = df_res.loc[df_res["k"] == elbow_k, "silhouette"].dropna()
        if elbow_rows.empty or float(k_res.best_silhouette_score) > float(elbow_rows.iloc[0]):
            return int(sil_k), "silhouette"
        return int(elbow_k), "elbow"
    if elbow_k is not None:
        return int(elbow_k), "elbow"
    return None, None


def _k_label(results: dict[str, ClusteringResult], k_global: int) -> str:
    """The K shown in summaries must match the K actually used by each run."""
    used = {res.params["k"] for res in results.values() if "k" in res.params}
    if used - {k_global}:
        return "set per algorithm, see parameters"
    return str(k_global)


def _render_single_clustering_block(
    algo_name: str,
    result: ClusteringResult,
    eval_dict: dict[str, Any],
    X_scaled: np.ndarray,
    pca_dim: int,
    random_state: int,
    raw_df_subset: Optional[pd.DataFrame] = None,
) -> None:
    """Display metrics, 2D/3D PCA scatter, and cluster size chart for one algorithm."""
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Clusters", str(eval_dict["Clusters"]))
    c2.metric("Inertia (SSE)", f"{eval_dict['Inertia']:,.2f}" if np.isfinite(eval_dict["Inertia"]) else "N/A")
    c3.metric("Silhouette", f"{eval_dict['Silhouette']:.4f}" if np.isfinite(eval_dict["Silhouette"]) else "N/A")
    if "ARI" in eval_dict:
        c4.metric("ARI", f"{eval_dict['ARI']:.4f}" if np.isfinite(eval_dict["ARI"]) else "N/A")
    else:
        c4.metric("Noise (%)", f"{eval_dict['Noise (%)']:.2f}%")
    c5.metric("Time (s)", f"{eval_dict['Execution time (s)']:.4f}")

    if "V-measure" in eval_dict:
        v1, v2, v3 = st.columns(3)
        v1.metric("V-measure", f"{eval_dict['V-measure']:.4f}" if np.isfinite(eval_dict["V-measure"]) else "N/A")
        v2.metric("Noise (%)", f"{eval_dict['Noise (%)']:.2f}%")
        v3.metric(
            "Davies-Bouldin",
            f"{eval_dict['Davies-Bouldin']:.4f}" if np.isfinite(eval_dict["Davies-Bouldin"]) else "N/A",
        )

    if eval_dict.get("Note"):
        st.caption(f"Note: {eval_dict['Note']}")
    if not np.isfinite(eval_dict["Silhouette"]):
        st.warning(
            f"{algo_name} produced fewer than 2 non-noise clusters ({eval_dict['Clusters']}); "
            "Silhouette, Davies-Bouldin, and Calinski-Harabasz are undefined."
        )

    col_left, col_right = st.columns([3, 2])
    with col_left:
        fig_pca, dim_note = pca_scatter_figure(
            X_scaled=X_scaled,
            labels=result.labels,
            algorithm_name=algo_name,
            centers=result.centers,
            medoid_indices=result.medoid_indices,
            dim=pca_dim,
            random_state=random_state,
        )
        st.plotly_chart(fig_pca, width="stretch", key=f"pca_{algo_name}_{pca_dim}")
        st.session_state["export_figures_plotly"][f"{algo_name}_PCA"] = fig_pca
        if dim_note:
            st.caption(dim_note)
    with col_right:
        fig_sizes = cluster_sizes_figure(result.labels, title=f"{algo_name} — Cluster Sizes")
        st.plotly_chart(fig_sizes, width="stretch", key=f"sizes_{algo_name}")

    if algo_name == "K-Medoids" and result.medoid_indices is not None and raw_df_subset is not None:
        with st.expander("View Real Medoid Samples (cleaned feature values)"):
            st.dataframe(raw_df_subset.iloc[result.medoid_indices], width="stretch")


@st.cache_resource(show_spinner=False)
def _can_export_plotly_png() -> bool:
    """Return True if Plotly static PNG export (Kaleido) is available and working."""
    try:
        import plotly.graph_objects as go

        go.Figure().to_image(format="png", width=100, height=100)
        return True
    except Exception:
        return False


def _fig_to_png_bytes_mpl(fig: plt.Figure) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# App Start
# ---------------------------------------------------------------------------

_init_session_state()

st.title("Data Mining Lab")
st.caption(
    "Dataset-agnostic visual and quantitative comparison of 5 clustering methods "
    "(K-Means, K-Medoids, AGNES, DIANA, DBSCAN) plus KNN and CART classifiers."
)

# ---------------------------------------------------------------------------
# Sidebar: Upload, Columns, Preprocessing, Global Parameters
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("1. Upload Dataset")
    uploaded_file = st.file_uploader(
        "Upload a dataset (.csv, .arff, .xlsx)",
        type=["csv", "arff", "xlsx", "xls", "txt", "data"],
        help="Upload any tabular dataset. No built-in datasets or hard-coded column rules are used.",
    )

    # Parsing options are shown only when they mean something for the uploaded file type.
    #   CSV / TXT / DATA : separator, header row, decimal separator, missing tokens
    #   XLSX / XLS       : header row, missing tokens (Excel stores numbers natively)
    #   ARFF             : missing tokens only (header and types are declared inside the file)
    file_ext = uploaded_file.name.lower().rsplit(".", 1)[-1] if uploaded_file is not None else ""
    is_csv_like = file_ext in {"csv", "txt", "data"}
    is_excel = file_ext in {"xlsx", "xls"}
    is_arff = file_ext == "arff"

    # Defaults used whenever an option is not shown (identical to the widgets' defaults).
    effective_sep = "auto"
    has_header = True
    decimal_sep = "."
    missing_tokens_str = "?, , NA, N/A, null"

    if uploaded_file is not None:
        with st.expander("File Parsing Options", expanded=False):
            if is_arff:
                st.caption("ARFF files declare their own structure, so only missing-value tokens apply.")
            elif is_excel:
                st.caption("Excel files store numbers natively (the first sheet is read).")

            if is_csv_like:
                sep_choice = st.selectbox(
                    "CSV separator",
                    options=["auto", ",", ";", "\\t", "|"],
                    index=0,
                    help="Auto-detect delimiter or pick one manually if columns fail to split.",
                )
                effective_sep = "\t" if sep_choice == "\\t" else sep_choice

            if is_csv_like or is_excel:
                has_header = st.checkbox("File has header row", value=True, help="Uncheck if row 1 is data.")

            if is_csv_like:
                decimal_sep = st.selectbox("Decimal separator", options=[".", ","], index=0)

            missing_tokens_str = st.text_input(
                "Missing value tokens (comma-separated)",
                value="?, , NA, N/A, null",
                help="Tokens converted to NaN after decoding byte strings.",
            )
    missing_tokens = _parse_missing_tokens(missing_tokens_str)

if uploaded_file is None:
    st.session_state["last_dataset_key"] = None
    st.info(
        "Upload a `.csv`, `.arff`, or `.xlsx` dataset in the sidebar to begin.\n\n"
        "All preprocessing steps, clustering comparisons, and supervised classifiers adapt dynamically to your data."
    )
    st.stop()

raw_bytes = uploaded_file.getvalue()
try:
    loaded = cached_load_dataset(
        raw_bytes=raw_bytes,
        file_name=uploaded_file.name,
        separator=effective_sep,
        has_header=has_header,
        decimal=decimal_sep,
        missing_tokens=missing_tokens,
    )
except ValueError as err:
    st.error(f"Could not load file: {err}")
    st.stop()

for warn in loaded.warnings:
    st.sidebar.warning(warn)

df_raw = loaded.df
dataset_key = f"{uploaded_file.name}:{hashlib.sha256(raw_bytes).hexdigest()}:{effective_sep}:{has_header}:{decimal_sep}:{missing_tokens_str}"

if st.session_state["last_dataset_key"] != dataset_key:
    st.session_state["last_dataset_key"] = dataset_key
    inferred_types = infer_column_types(df_raw)
    # ID-like columns are only *suggested* (never excluded silently): the user decides.
    suggested_ids = set(suggest_id_columns(df_raw))
    st.session_state["column_types"] = inferred_types
    st.session_state["suggested_ids"] = sorted(suggested_ids)
    st.session_state["label_col"] = "(None — Unsupervised only)"
    st.session_state["selected_features"] = [
        c for c in df_raw.columns if inferred_types.get(c) != "ignore"
    ]
    _clear_downstream_results()

# Continue Sidebar: Feature / Label / Column Types
with st.sidebar:
    st.header("2. Columns & Roles")
    label_options = ["(None — Unsupervised only)"] + list(df_raw.columns)
    if st.session_state.get("label_col") not in label_options:
        st.session_state["label_col"] = label_options[0]

    chosen_label_opt = st.selectbox(
        "Target / label column (optional)",
        options=label_options,
        key="label_col",
        help="Never used to fit clustering algorithms. Used for ARI, V-measure, the Supervised Tab, and duplicate detection.",
    )
    label_col: Optional[str] = None if chosen_label_opt == "(None — Unsupervised only)" else chosen_label_opt

    candidate_features = [c for c in df_raw.columns if c != label_col]
    col_types: dict[str, str] = st.session_state["column_types"]

    with st.expander("Override Column Types (numeric / categorical / ignore)", expanded=False):
        for col in candidate_features:
            curr_t = col_types.get(col, "categorical")
            new_t = st.selectbox(
                f"{col}",
                options=["numeric", "categorical", "ignore"],
                index=["numeric", "categorical", "ignore"].index(curr_t),
                key=f"type_override_{dataset_key}_{col}",
            )
            col_types[col] = new_t

    btn_col1, btn_col2 = st.columns(2)
    if btn_col1.button("Select all numeric", width="stretch"):
        st.session_state["selected_features"] = [
            c for c in candidate_features if col_types.get(c) == "numeric"
        ]
    if btn_col2.button("Select all non-ignored", width="stretch"):
        st.session_state["selected_features"] = [
            c for c in candidate_features if col_types.get(c) != "ignore"
        ]

    feature_options = [c for c in candidate_features if col_types.get(c) != "ignore"]
    st.session_state["selected_features"] = [
        c for c in st.session_state.get("selected_features", feature_options) if c in feature_options
    ]
    flagged_ids = [
        c for c in st.session_state.get("suggested_ids", [])
        if c in st.session_state["selected_features"]
    ]
    if flagged_ids:
        st.caption(
            "These columns look like row identifiers: "
            f"{', '.join(f'`{c}`' for c in flagged_ids)}. "
            "If they are, exclude them from the features."
        )
        st.button(
            "Exclude them",
            key="exclude_id_cols",
            width="stretch",
            on_click=_exclude_features,
            args=(tuple(flagged_ids),),
        )
    selected_features = st.multiselect(
        "Feature columns",
        options=feature_options,
        key="selected_features",
        help="Only selected, non-ignored features enter preprocessing.",
    )

    st.header("3. Generic Preprocessing")
    drop_duplicates = st.checkbox(
        "Drop duplicate rows",
        value=True,
        help="Remove exact duplicate rows before imputation and scaling.",
    )
    missing_col_pct = st.slider(
        "Drop columns with > X% missing",
        min_value=0,
        max_value=100,
        value=50,
        step=5,
        help="Columns exceeding this missing-value percentage are removed.",
    )
    num_imputation = st.selectbox(
        "Numeric imputation",
        options=["median", "mean", "drop_rows"],
        index=0,
        help="How missing numeric values are handled (median is robust to outliers).",
    )
    cat_imputation = st.selectbox(
        "Categorical imputation",
        options=["most_frequent", "drop_rows"],
        index=0,
        help="Fill missing categorical values with the mode or drop rows.",
    )
    drop_near_constant = st.checkbox(
        "Drop near-constant columns",
        value=True,
        help="Drop features dominated by a single repeated value.",
    )
    near_const_pct = st.slider(
        "Near-constant threshold (%)",
        min_value=80,
        max_value=100,
        value=98,
        step=1,
        disabled=not drop_near_constant,
        help="Drop columns where >= X% of rows share the same value.",
    )
    outlier_method = st.selectbox(
        "Outlier handling (numeric)",
        options=["none", "clip_iqr", "flag_std_nan"],
        index=0,
        help="Generic outlier treatment: none (default), clip to IQR fences, or set > N std to NaN.",
    )
    outlier_std_n = 3.0
    if outlier_method == "flag_std_nan":
        outlier_std_n = st.slider(
            "Outlier threshold (N std devs)",
            min_value=1.5,
            max_value=6.0,
            value=3.0,
            step=0.5,
        )

    selected_numeric_cols = [c for c in selected_features if col_types.get(c) == "numeric"]
    skew_suggestions = suggest_skewed_columns(df_raw, selected_numeric_cols, skew_threshold=2.0)
    if skew_suggestions:
        sugg_str = ", ".join(f"{c} (skew={sk})" for c, sk in skew_suggestions[:5])
        st.caption(f"Skewed non-negative suggestions (|skew| > 2): {sugg_str}")

    log1p_cols = st.multiselect(
        "Optional log1p transform",
        options=selected_numeric_cols,
        default=[],
        help="Apply log(1 + x) only to columns you explicitly choose (requires x > -1).",
    )

    with st.expander("Treat specific values as missing (manual)", expanded=False):
        custom_missing_cols = st.multiselect(
            "Columns where a value means missing",
            options=selected_features,
            default=[],
            help="E.g., choose columns where 0 represents an unrecorded measurement.",
        )
        custom_missing_vals_str = st.text_input(
            "Value(s) to replace with NaN (comma-separated)",
            value="0",
            help="Applied only to the columns chosen above.",
        )
        parsed_custom_vals = _parse_custom_values(custom_missing_vals_str)
        treat_val_missing = tuple(
            (c, parsed_custom_vals) for c in custom_missing_cols if parsed_custom_vals
        )

    cat_handling_label = st.selectbox(
        "Categorical columns",
        options=["Ignore (numeric features only)", "One-hot encode", "Ordinal-encode"],
        index=0,
        help="Default ignores categoricals. One-hot uses drop_first=True.",
    )
    cat_handling_map = {
        "Ignore (numeric features only)": "ignore",
        "One-hot encode": "onehot",
        "Ordinal-encode": "ordinal",
    }
    cat_handling = cat_handling_map[cat_handling_label]

    scaling_label = st.selectbox(
        "Feature scaling",
        options=["StandardScaler (Z-score)", "MinMaxScaler [0, 1]", "None"],
        index=0,
        help="StandardScaler is recommended for clustering distances.",
    )
    scaling_map = {
        "StandardScaler (Z-score)": "standard",
        "MinMaxScaler [0, 1]": "minmax",
        "None": "none",
    }
    scaling = scaling_map[scaling_label]

    st.header("4. Global Clustering Settings")
    max_global_k = max(2, min(30, len(df_raw) - 1))
    if "pending_global_k" in st.session_state:
        _apply_global_k(st.session_state.pop("pending_global_k"), max_global_k)
    st.session_state["global_k"] = max(2, min(max_global_k, int(st.session_state["global_k"])))
    if "global_k_input" not in st.session_state:
        st.session_state["global_k_input"] = int(st.session_state["global_k"])
    else:
        st.session_state["global_k_input"] = max(2, min(max_global_k, int(st.session_state["global_k_input"])))
    global_k = st.number_input(
        "Number of clusters (K)",
        min_value=2,
        max_value=max_global_k,
        step=1,
        disabled=max_global_k <= 2,
        key="global_k_input",
        help="Shared K used across K-Means, K-Medoids, AGNES, DIANA, and DBSCAN target search.",
    )
    st.session_state["global_k"] = int(global_k)

    random_state = st.number_input(
        "Random seed (random_state)",
        min_value=0,
        max_value=99999,
        value=42,
        step=1,
    )
    selected_algos = st.multiselect(
        "Algorithms to run / compare",
        options=ALL_ALGORITHMS,
        default=ALL_ALGORITHMS,
    )

prep_config = PreprocessingConfig(
    drop_duplicates=drop_duplicates,
    missing_col_threshold=missing_col_pct / 100.0,
    numeric_imputation=num_imputation,
    categorical_imputation=cat_imputation,
    drop_near_constant=drop_near_constant,
    near_constant_threshold=near_const_pct / 100.0,
    outlier_method=outlier_method,
    outlier_std_n=outlier_std_n,
    log1p_cols=tuple(log1p_cols),
    treat_value_as_missing=treat_val_missing,
    categorical_handling=cat_handling,
    scaling=scaling,
)

# Clear stale clustering/supervised results if dataset or preprocessing changed
pipeline_sig = _compute_pipeline_signature(
    uploaded_file.name,
    len(raw_bytes),
    selected_features,
    col_types,
    label_col,
    prep_config,
)
if st.session_state["last_pipeline_sig"] != pipeline_sig:
    st.session_state["last_pipeline_sig"] = pipeline_sig
    _clear_downstream_results()

# Execute preprocessing cleanly
prep_error: Optional[str] = None
prep_data: Optional[PreprocessedData] = None
try:
    prep_data = cached_preprocess(
        df=df_raw,
        feature_cols=tuple(selected_features),
        column_types_items=tuple(sorted(col_types.items())),
        label_col=label_col,
        config=prep_config,
    )
except ValueError as err:
    prep_error = str(err)

# ---------------------------------------------------------------------------
# Main 4-Tab Interface
# ---------------------------------------------------------------------------

tab_data, tab_clustering, tab_classification, tab_export = st.tabs(
    [
        "1. Data",
        "2. Clustering",
        "3. Classification",
        "4. Export",
    ]
)

# ===========================================================================
# TAB 1: DATA
# ===========================================================================
with tab_data:
    st.subheader(f"Dataset Overview — `{uploaded_file.name}`")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Raw Rows", f"{df_raw.shape[0]}")
    m2.metric("Raw Columns", f"{df_raw.shape[1]}")
    m3.metric("Duplicate Rows", f"{int(df_raw.duplicated().sum())}")
    m4.metric("Total Missing Cells", f"{int(df_raw.isna().sum().sum())}")

    if loaded.detected_separator:
        st.caption(f"Parsed as `{loaded.file_type.upper()}` (separator: `{repr(loaded.detected_separator)}`).")
    else:
        st.caption(f"Parsed as `{loaded.file_type.upper()}`.")

    with st.expander("Raw Data Preview (first 50 rows)", expanded=True):
        st.dataframe(df_raw.head(50), width="stretch")

    col_ov_left, col_ov_right = st.columns([3, 2])
    with col_ov_left:
        st.markdown("#### Columns, Types & Missing Values")
        ignored_cols = [c for c, t in col_types.items() if t == "ignore" or c not in selected_features]
        overview_df = build_column_overview(
            df_raw,
            column_types=col_types,
            label_col=label_col,
            ignored_cols=ignored_cols,
        )
        st.dataframe(overview_df, width="stretch", hide_index=True)

    with col_ov_right:
        st.markdown("#### Missing Value Distribution")
        fig_miss = missing_values_figure(df_raw)
        st.plotly_chart(fig_miss, width="stretch")

    st.markdown("#### Five-Number Summary & Outliers (Raw Numeric Columns)")
    raw_num_cols = [c for c in df_raw.columns if col_types.get(c) == "numeric" and c != label_col]
    if raw_num_cols:
        stats_df = compute_five_number_summary(df_raw, raw_num_cols)
        st.dataframe(stats_df.round(4), width="stretch")
        std_box = st.checkbox("Standardize boxplots (Z-score) for multi-scale readability", value=False)
        fig_box = boxplots_figure(df_raw, raw_num_cols, standardize=std_box)
        st.plotly_chart(fig_box, width="stretch")
    else:
        st.info("No numeric columns detected/selected for summary statistics and boxplots.")

    st.divider()
    st.markdown("#### Preprocessing Summary (Before / After)")
    if prep_error:
        st.error(f"Preprocessing Error: {prep_error}")
    elif prep_data is not None:
        render_preprocessing_summary(prep_data.summary)
        with st.expander("Preprocessed Feature Matrix Preview (scaled)", expanded=False):
            st.dataframe(
                pd.DataFrame(prep_data.X_scaled, columns=prep_data.feature_names).head(30).round(4),
                width="stretch",
            )

# Stop downstream tabs cleanly if preprocessing failed
if prep_data is None:
    for tab in (tab_clustering, tab_classification, tab_export):
        with tab:
            st.error(f"Cannot proceed until preprocessing succeeds: {prep_error}")
    st.stop()

X_scaled = prep_data.X_scaled
X_df = prep_data.X_df
y_true = prep_data.y
X_sup = prep_data.X_supervised
y_sup = prep_data.y_supervised
n_samples, n_features = X_scaled.shape
k_curr = min(int(st.session_state["global_k"]), max(2, n_samples - 1))
if st.session_state.get("last_synced_k_curr") != k_curr:
    st.session_state["last_synced_k_curr"] = k_curr
    for _k_key in ("km_k", "md_k", "ag_k", "dn_k"):
        st.session_state[_k_key] = max(1, min(n_samples, k_curr))
    st.session_state["db_tk"] = max(1, min(20, k_curr))
    st.session_state["clustering_results"] = {}
    st.session_state["clustering_evaluations"] = {}
    st.session_state["dbscan_search"] = None

# Streamlit drops a widget's state while the widget is not rendered (e.g. the algorithm was
# unticked in the sidebar). Restore the K defaults, otherwise the box reappears as min_value=1.
for _k_key in ("km_k", "md_k", "ag_k", "dn_k"):
    if _k_key not in st.session_state:
        st.session_state[_k_key] = max(1, min(n_samples, k_curr))
if "db_tk" not in st.session_state:
    st.session_state["db_tk"] = max(1, min(20, k_curr))

# ===========================================================================
# TAB 2: CLUSTERING (CHOOSE K | ALGORITHMS | COMPARISON)
# ===========================================================================
with tab_clustering:
    sub_k, sub_cluster_algos, sub_cluster_compare = st.tabs(
        ["Choose K", "Algorithms", "Comparison"]
    )

    # ===========================================================================
    # --- CHOOSE K SUB-TAB ---
    with sub_k:
        st.subheader("Determining Optimal K (Elbow + Silhouette)")
        kc1, kc2, kc3 = st.columns(3)
        max_k_allowed = max(2, min(25, n_samples - 1))
        k_min = int(kc1.number_input("Min K", min_value=1, max_value=min(5, max_k_allowed), value=1, step=1))
        k_max = int(
            kc2.number_input(
                "Max K",
                min_value=max(2, k_min),
                max_value=max_k_allowed,
                value=max(k_min, min(10, max_k_allowed)),
                step=1,
                disabled=max_k_allowed <= 2,
            )
        )
        k_n_init = int(kc3.number_input("K-Means n_init", min_value=1, max_value=50, value=10, step=1))

        try:
            k_res = cached_k_selection(
                X_scaled=X_scaled,
                k_min=k_min,
                k_max=k_max,
                random_state=int(random_state),
                n_init=k_n_init,
            )
            for note in k_res.notes:
                st.caption(f"Note: {note}")

            recommended_k, recommended_source = _choose_best_k(k_res)
            if recommended_k is not None and st.session_state.get("auto_k_dataset_key") != dataset_key:
                st.session_state["auto_k_dataset_key"] = dataset_key
                st.session_state["pending_global_k"] = recommended_k
                st.rerun()

            m1, m2, m3 = st.columns(3)
            m1.metric("Automatic Elbow K", str(k_res.elbow_k) if k_res.elbow_k else "N/A")
            m2.metric(
                "Best Silhouette K",
                str(k_res.silhouette_k) if k_res.silhouette_k else "N/A",
                delta=f"score = {k_res.best_silhouette_score:.4f}" if k_res.best_silhouette_score is not None else None,
            )
            m3.metric("Current Global K", str(st.session_state["global_k"]))

            b1, b2, _ = st.columns([2, 2, 1])
            if k_res.elbow_k:
                b1.button(
                    f"Use Elbow K = {k_res.elbow_k} for all algorithms",
                    type="primary" if recommended_source == "elbow" else "secondary",
                    on_click=_apply_global_k,
                    args=(int(k_res.elbow_k), max_global_k),
                )
            if k_res.silhouette_k:
                b2.button(
                    f"Use Silhouette K = {k_res.silhouette_k} for all algorithms",
                    type="primary" if recommended_source == "silhouette" else "secondary",
                    on_click=_apply_global_k,
                    args=(int(k_res.silhouette_k), max_global_k),
                )

            fig_elbow = elbow_silhouette_figure(k_res)
            st.plotly_chart(fig_elbow, width="stretch")
            st.session_state["export_figures_plotly"]["Elbow_Silhouette"] = fig_elbow

            with st.expander("Elbow & Silhouette Table"):
                st.dataframe(k_res.results_df.round(4), width="stretch", hide_index=True)

        except ValueError as err:
            st.error(f"K selection failed: {err}")

        st.divider()
        st.markdown("#### Preprocessing Sensitivity Helper (Numeric-only vs. Numeric + One-hot)")
        st.caption(
            "Check how categorical encoding changes the suggested K by comparing Elbow & Silhouette curves side by side."
        )
        if st.button("Run Preprocessing Sensitivity Comparison"):
            sens = cached_sensitivity(
                df=df_raw,
                feature_cols=tuple(selected_features),
                column_types_items=tuple(sorted(col_types.items())),
                label_col=label_col,
                base_config=prep_config,
                k_min=k_min,
                k_max=k_max,
                random_state=int(random_state),
            )
            sc1, sc2 = st.columns(2)
            for col_ui, (mode_name, out) in zip((sc1, sc2), sens.items()):
                with col_ui:
                    st.markdown(f"**{mode_name}**")
                    if isinstance(out, str):
                        st.warning(out)
                    else:
                        st.caption(f"Elbow K = `{out.elbow_k}` | Best Silhouette K = `{out.silhouette_k}`")
                        st.plotly_chart(
                            elbow_silhouette_figure(out, title=f"{mode_name}: Elbow & Silhouette"),
                            width="stretch",
                            key=f"sens_{mode_name}",
                        )

    # TAB 3: CLUSTERING (5 UNSUPERVISED ALGORITHMS)
    # ===========================================================================
    # --- ALGORITHMS SUB-TAB ---
    with sub_cluster_algos:
        st.subheader(f"Unsupervised Clustering (Target K = {k_curr})")


        top_c1, top_c2, top_c3 = st.columns([2, 1, 2])
        pca_dim_label = top_c1.radio("Scatter projection", options=["2D PCA", "3D PCA"], horizontal=True)
        pca_dim = 3 if pca_dim_label == "3D PCA" else 2

        # Run All button
        if top_c2.button("Run All Selected", type="primary", width="stretch"):
            if not selected_algos:
                st.warning("Select at least one algorithm in the sidebar.")
            else:
                with st.spinner("Running selected clustering algorithms..."):
                    for algo in selected_algos:
                        try:
                            if algo == "K-Means":
                                res = run_kmeans(X_scaled, k=k_curr, n_init=10, random_state=int(random_state))
                            elif algo == "K-Medoids":
                                res = run_kmedoids(
                                    X_scaled, k=k_curr, method="pam", init="k-medoids++", random_state=int(random_state)
                                )
                            elif algo == "AGNES":
                                res = run_agnes(X_scaled, k=k_curr, linkage_method="ward")
                            elif algo == "DIANA":
                                res = run_diana(X_scaled, k=k_curr)
                            elif algo == "DBSCAN":
                                db_search = cached_dbscan_search(
                                    X_scaled,
                                    target_k=k_curr,
                                    max_noise_pct=10.0,
                                    min_pts_max=20,
                                    random_state=int(random_state),
                                )
                                st.session_state["dbscan_search"] = db_search
                                if db_search.best_eps is not None and db_search.best_min_pts is not None:
                                    st.session_state["db_manual_eps_slider"] = float(db_search.best_eps)
                                    st.session_state["db_manual_mp_slider"] = int(db_search.best_min_pts)
                                    res = run_dbscan(X_scaled, eps=db_search.best_eps, min_samples=db_search.best_min_pts)
                                else:
                                    dist_k, mp_ref = compute_k_distance(X_scaled)
                                    fallback_eps = float(np.quantile(dist_k[dist_k > 0], 0.90)) if np.any(dist_k > 0) else 0.5
                                    st.session_state["db_manual_eps_slider"] = float(fallback_eps)
                                    st.session_state["db_manual_mp_slider"] = int(mp_ref)
                                    res = run_dbscan(X_scaled, eps=fallback_eps, min_samples=mp_ref)
                            else:
                                continue
                            st.session_state["clustering_results"][algo] = res
                            st.session_state["clustering_evaluations"][algo] = evaluation(
                                X_scaled, res.labels, y_true=y_true, execution_time=res.execution_time, random_state=int(random_state)
                            )
                        except Exception as exc:
                            st.error(f"{algo} failed: {exc}")

        if not selected_algos:
            st.warning("No clustering algorithms selected in the sidebar.")

        # --- 1. K-Means ---
        if "K-Means" in selected_algos:
            with st.expander("1. K-Means", expanded=True):
                km1, km2, km3 = st.columns(3)
                km_k = int(km1.number_input("K (K-Means)", min_value=1, max_value=n_samples, key="km_k"))
                km_n_init = int(km2.number_input("n_init", min_value=1, max_value=50, value=10, key="km_n_init"))
                km_seed = int(km3.number_input("random_state", min_value=0, max_value=99999, value=int(random_state), key="km_seed"))
                if st.button("Run K-Means"):
                    try:
                        res = run_kmeans(X_scaled, k=km_k, n_init=km_n_init, random_state=km_seed)
                        st.session_state["clustering_results"]["K-Means"] = res
                        st.session_state["clustering_evaluations"]["K-Means"] = evaluation(
                            X_scaled, res.labels, y_true=y_true, execution_time=res.execution_time, random_state=int(random_state)
                        )
                    except ValueError as err:
                        st.error(str(err))

                if "K-Means" in st.session_state["clustering_results"]:
                    _render_single_clustering_block(
                        "K-Means",
                        st.session_state["clustering_results"]["K-Means"],
                        st.session_state["clustering_evaluations"]["K-Means"],
                        X_scaled,
                        pca_dim,
                        int(random_state),
                    )

        # --- 2. K-Medoids ---
        if "K-Medoids" in selected_algos:
            with st.expander("2. K-Medoids", expanded=True):
                md1, md2, md3 = st.columns(3)
                md_k = int(md1.number_input("K (K-Medoids)", min_value=1, max_value=n_samples, key="md_k"))
                md_init = md2.selectbox("init", options=["k-medoids++", "random"], index=0, key="md_init")
                md_seed = int(md3.number_input("random_state (K-Medoids)", min_value=0, max_value=99999, value=int(random_state), key="md_seed"))
                if st.button("Run K-Medoids"):
                    try:
                        with st.spinner("Running K-Medoids (PAM)..."):
                            res = run_kmedoids(X_scaled, k=md_k, method="pam", init=md_init, random_state=md_seed)
                        st.session_state["clustering_results"]["K-Medoids"] = res
                        st.session_state["clustering_evaluations"]["K-Medoids"] = evaluation(
                            X_scaled, res.labels, y_true=y_true, execution_time=res.execution_time, random_state=int(random_state)
                        )
                    except ValueError as err:
                        st.error(str(err))

                if "K-Medoids" in st.session_state["clustering_results"]:
                    res_md = st.session_state["clustering_results"]["K-Medoids"]
                    st.caption(f"Backend: `{res_md.params.get('backend', 'pam')}`")
                    _render_single_clustering_block(
                        "K-Medoids",
                        res_md,
                        st.session_state["clustering_evaluations"]["K-Medoids"],
                        X_scaled,
                        pca_dim,
                        int(random_state),
                        raw_df_subset=X_df,
                    )

        # --- 3. AGNES ---
        if "AGNES" in selected_algos:
            with st.expander("3. AGNES (Agglomerative Hierarchical)", expanded=True):
                ag1, ag2, ag3 = st.columns(3)
                ag_k = int(ag1.number_input("K (AGNES)", min_value=1, max_value=n_samples, key="ag_k"))
                ag_linkage = ag2.selectbox("Linkage", options=["ward", "complete", "average", "single"], index=0, key="ag_link")
                show_cut = ag3.checkbox("Show cut line for K on dendrogram", value=True, key="ag_cut")
                if st.button("Run AGNES"):
                    try:
                        res = run_agnes(X_scaled, k=ag_k, linkage_method=ag_linkage)
                        st.session_state["clustering_results"]["AGNES"] = res
                        st.session_state["clustering_evaluations"]["AGNES"] = evaluation(
                            X_scaled, res.labels, y_true=y_true, execution_time=res.execution_time, random_state=int(random_state)
                        )
                    except ValueError as err:
                        st.error(str(err))

                if "AGNES" in st.session_state["clustering_results"]:
                    res_ag = st.session_state["clustering_results"]["AGNES"]
                    _render_single_clustering_block(
                        "AGNES",
                        res_ag,
                        st.session_state["clustering_evaluations"]["AGNES"],
                        X_scaled,
                        pca_dim,
                        int(random_state),
                    )
                    used_linkage = res_ag.params.get("linkage", ag_linkage)
                    used_ag_k = int(res_ag.params.get("k", ag_k))
                    try:
                        Z, sampled, orig_n, used_n = compute_dendrogram_linkage(
                            X_scaled, linkage_method=used_linkage, max_samples=150, random_state=int(random_state)
                        )
                        fig_dend = dendrogram_figure(
                            Z,
                            k=used_ag_k,
                            linkage_method=used_linkage,
                            sampled=sampled,
                            original_n=orig_n,
                            used_n=used_n,
                            show_cut_line=show_cut,
                        )
                        st.pyplot(fig_dend)
                        st.session_state["export_figures_mpl"]["AGNES_Dendrogram"] = _fig_to_png_bytes_mpl(fig_dend)
                        plt.close(fig_dend)
                        if sampled:
                            st.caption(f"Dendrogram sampled to {used_n} of {orig_n} rows for readability.")
                    except ValueError as err:
                        st.warning(f"Dendrogram unavailable: {err}")

        # --- 4. DIANA ---
        if "DIANA" in selected_algos:
            with st.expander("4. DIANA (Divisive Hierarchical)", expanded=True):
                dn1, dn2 = st.columns(2)
                dn_k = int(dn1.number_input("K (DIANA)", min_value=1, max_value=n_samples, key="dn_k"))
                show_cut_dn = dn2.checkbox("Show cut line for K on dendrogram", value=True, key="dn_cut")
                if st.button("Run DIANA"):
                    try:
                        res = run_diana(X_scaled, k=dn_k)
                        st.session_state["clustering_results"]["DIANA"] = res
                        st.session_state["clustering_evaluations"]["DIANA"] = evaluation(
                            X_scaled, res.labels, y_true=y_true, execution_time=res.execution_time, random_state=int(random_state)
                        )
                    except ValueError as err:
                        st.error(str(err))

                if "DIANA" in st.session_state["clustering_results"]:
                    res_dn = st.session_state["clustering_results"]["DIANA"]
                    _render_single_clustering_block(
                        "DIANA",
                        res_dn,
                        st.session_state["clustering_evaluations"]["DIANA"],
                        X_scaled,
                        pca_dim,
                        int(random_state),
                    )
                    Z_dn = res_dn.extra.get("linkage")
                    if Z_dn is not None and len(Z_dn) > 0:
                        fig_dn = dendrogram_figure(
                            Z_dn,
                            k=int(res_dn.params.get("k", dn_k)),
                            show_cut_line=show_cut_dn,
                            title="DIANA Dendrogram (divisive, height = cluster diameter)",
                            y_label="Split Diameter",
                        )
                        st.pyplot(fig_dn)
                        st.session_state["export_figures_mpl"]["DIANA_Dendrogram"] = _fig_to_png_bytes_mpl(fig_dn)
                        plt.close(fig_dn)

        # --- 5. DBSCAN ---
        if "DBSCAN" in selected_algos:
            with st.expander("5. DBSCAN", expanded=True):
                if n_samples < 2:
                    st.warning("At least 2 samples are required for DBSCAN.")
                else:
                    dist_k, min_pts_ref = compute_k_distance(X_scaled)
                    pos_dists = dist_k[dist_k > 0]
                    default_eps = float(np.round(np.quantile(pos_dists, 0.90), 3)) if len(pos_dists) > 0 else 0.5
                    max_dist = float(np.max(dist_k)) if len(dist_k) > 0 else 5.0

                    st.markdown("##### Automatic Adaptive Search for K Clusters")
                    ds1, ds2, ds3 = st.columns(3)
                    db_target_k = int(ds1.number_input("Target K for search", min_value=1, max_value=20, key="db_tk"))
                    db_max_noise = float(ds2.slider("Max noise (%)", min_value=1.0, max_value=50.0, value=10.0, step=1.0, key="db_noise"))
                    db_mp_upper = max(50, min_pts_ref + 10)
                    db_max_mp = int(
                        ds3.number_input(
                            "Max MinPts in grid",
                            min_value=5,
                            max_value=db_mp_upper,
                            value=min(db_mp_upper, max(20, min_pts_ref + 5)),
                            key="db_mpmax",
                        )
                    )

                    if st.button("Search Best (EPS, MinPts) for Target K"):
                        try:
                            with st.spinner("Searching adaptive (EPS, MinPts) grid..."):
                                search_res = cached_dbscan_search(
                                    X_scaled,
                                    target_k=db_target_k,
                                    max_noise_pct=db_max_noise,
                                    min_pts_max=db_max_mp,
                                    random_state=int(random_state),
                                )
                            st.session_state["dbscan_search"] = search_res
                            if search_res.best_eps is not None and search_res.best_min_pts is not None:
                                st.session_state["db_manual_eps_slider"] = float(search_res.best_eps)
                                st.session_state["db_manual_mp_slider"] = int(search_res.best_min_pts)
                                res = run_dbscan(X_scaled, eps=search_res.best_eps, min_samples=search_res.best_min_pts)
                                st.session_state["clustering_results"]["DBSCAN"] = res
                                st.session_state["clustering_evaluations"]["DBSCAN"] = evaluation(
                                    X_scaled, res.labels, y_true=y_true, execution_time=res.execution_time, random_state=int(random_state)
                                )
                        except ValueError as err:
                            st.error(str(err))

                    search_state = st.session_state.get("dbscan_search")
                    if search_state is not None:
                        st.info(search_state.message)
                        if not search_state.candidates_df.empty:
                            with st.expander("Candidate (EPS, MinPts) Pairs", expanded=False):
                                st.dataframe(search_state.candidates_df.head(25).round(4), width="stretch", hide_index=True)

                    st.markdown("##### Manual Controls & k-Distance Graph")
                    dm1, dm2 = st.columns(2)
                    eps_min = 0.001
                    eps_max = max(0.5, round(max_dist * 1.2, 2))
                    mp_max = max(2, min(60, n_samples - 1))
                    st.session_state["db_manual_eps_slider"] = min(
                        max(eps_min, float(st.session_state.get("db_manual_eps_slider", default_eps))), eps_max
                    )
                    st.session_state["db_manual_mp_slider"] = min(
                        max(2, int(st.session_state.get("db_manual_mp_slider", min_pts_ref))), mp_max
                    )
                    eps_val = float(
                        dm1.slider(
                            "EPS (neighborhood radius)",
                            min_value=eps_min,
                            max_value=eps_max,
                            step=max(0.001, round(max_dist / 100.0, 4)),
                            format="%.4f",
                            key="db_manual_eps_slider",
                        )
                    )
                    if mp_max > 2:
                        mp_val = int(
                            dm2.slider(
                                "MinPts (min_samples)",
                                min_value=2,
                                max_value=mp_max,
                                step=1,
                                key="db_manual_mp_slider",
                            )
                        )
                    else:
                        mp_val = int(
                            dm2.number_input(
                                "MinPts (min_samples)",
                                min_value=2,
                                max_value=2,
                                step=1,
                                disabled=True,
                                key="db_manual_mp_slider",
                            )
                        )

                    if st.button("Run DBSCAN with Manual Parameters"):
                        try:
                            res = run_dbscan(X_scaled, eps=eps_val, min_samples=mp_val)
                            st.session_state["clustering_results"]["DBSCAN"] = res
                            st.session_state["clustering_evaluations"]["DBSCAN"] = evaluation(
                                X_scaled, res.labels, y_true=y_true, execution_time=res.execution_time, random_state=int(random_state)
                            )
                        except ValueError as err:
                            st.error(str(err))

                    if "DBSCAN" in st.session_state["clustering_results"]:
                        res_db = st.session_state["clustering_results"]["DBSCAN"]
                        ev_db = st.session_state["clustering_evaluations"]["DBSCAN"]
                        if ev_db["Clusters"] == 0:
                            st.warning("DBSCAN classified every point as noise (-1). Increase EPS or lower MinPts.")
                        _render_single_clustering_block(
                            "DBSCAN",
                            res_db,
                            ev_db,
                            X_scaled,
                            pca_dim,
                            int(random_state),
                        )
                        fig_kdist = k_distance_figure(
                            dist_k,
                            min_pts_ref=min_pts_ref,
                            chosen_eps=float(res_db.params.get("eps", eps_val)),
                        )
                        st.plotly_chart(fig_kdist, width="stretch")
                        st.session_state["export_figures_plotly"]["DBSCAN_k_distance"] = fig_kdist

    # TAB 4: COMPARISON
    # ===========================================================================
    # --- COMPARISON SUB-TAB ---
    with sub_cluster_compare:
        st.subheader("Clustering Methods Comparison")
        results_map: dict[str, ClusteringResult] = {
            k_alg: v for k_alg, v in st.session_state["clustering_results"].items() if k_alg in selected_algos
        }
        eval_map: dict[str, dict[str, Any]] = {
            k_alg: v for k_alg, v in st.session_state["clustering_evaluations"].items() if k_alg in selected_algos
        }

        if not results_map:
            st.info("No clustering results yet. Run one or more algorithms in the **Clustering** tab (or click **Run All Selected**).")
        else:
            comp_dim_choice = st.radio("Comparison scatter projection", options=["2D PCA", "3D PCA"], horizontal=True, key="comp_dim")
            comp_dim = 3 if comp_dim_choice == "3D PCA" else 2

            st.markdown("#### Side-by-Side Cluster Projections")
            algo_items = list(results_map.items())
            for i in range(0, len(algo_items), 2):
                cols = st.columns(2)
                for j, col_ui in enumerate(cols):
                    if i + j < len(algo_items):
                        algo_name, res = algo_items[i + j]
                        with col_ui:
                            fig_c, _ = pca_scatter_figure(
                                X_scaled,
                                res.labels,
                                algorithm_name=algo_name,
                                centers=res.centers,
                                medoid_indices=res.medoid_indices,
                                dim=comp_dim,
                                random_state=int(random_state),
                            )
                            st.plotly_chart(fig_c, width="stretch", key=f"comp_pca_{algo_name}_{comp_dim}")

            st.markdown("#### Quantitative Metrics Table")
            metrics_df = build_clustering_metrics_table(eval_map)
            st.dataframe(metrics_df.round(4), width="stretch")

            st.markdown("#### Parameters Used per Algorithm")
            params_rows = [{"Algorithm": name, **{k: str(v) for k, v in res.params.items()}} for name, res in results_map.items()]
            params_df = pd.DataFrame(params_rows).set_index("Algorithm")
            st.dataframe(params_df, width="stretch")

            # Inertia Histogram (with K=1 baseline from TP2)
            baseline_inertia = float(((X_scaled - X_scaled.mean(axis=0)) ** 2).sum())
            show_baseline = st.checkbox("Show K=1 baseline inertia line (TP2)", value=True)
            fig_inertia = inertia_histogram_figure(
                metrics_df,
                baseline_k1_inertia=baseline_inertia if show_baseline else None,
            )
            st.plotly_chart(fig_inertia, width="stretch")
            st.session_state["export_figures_plotly"]["Comparison_Inertia"] = fig_inertia

            # Bar charts for Silhouette, ARI, V-measure, Timing
            bar_cols = ["Silhouette"] + (["ARI", "V-measure"] if y_true is not None else []) + ["Time (s)"]
            fig_bars = metrics_bar_comparison_figure(metrics_df, bar_cols, title="Evaluation Metrics & Execution Time")
            st.plotly_chart(fig_bars, width="stretch")
            st.session_state["export_figures_plotly"]["Comparison_Metrics"] = fig_bars

            fig_sizes_comp = cluster_sizes_comparison_figure({a: r.labels for a, r in results_map.items()})
            st.plotly_chart(fig_sizes_comp, width="stretch")
            st.session_state["export_figures_plotly"]["Comparison_Cluster_Sizes"] = fig_sizes_comp

            st.markdown("#### Automated Summary")
            st.success(generate_comparison_summary_text(metrics_df, has_label=y_true is not None, k=_k_label(results_map, k_curr)))

# ===========================================================================
# TAB 3: CLASSIFICATION (KNN | CART | COMPARISON)
# ===========================================================================
with tab_classification:
    st.subheader("Supervised Classification (KNN & CART)")
    if label_col is None or y_true is None:
        st.warning(
            "Supervised classification is disabled because no target/label column is selected.\n\n"
            "Select a label column under **2. Columns & Roles** in the sidebar to enable KNN and CART."
        )
    else:
        valid_classes = sorted(y_sup.dropna().astype(str).unique().tolist())
        if len(valid_classes) < 2:
            st.error("The selected label column has fewer than 2 distinct classes.")
        else:
            is_binary = len(valid_classes) == 2
            st.caption(
                "Imputation, outlier handling, encoding, column filtering and scaling are learned from the training split only."
            )
            pos_class: Optional[str] = None
            if is_binary:
                pos_class = st.selectbox(
                    "Positive class (for binary Precision / Recall / F-measure)",
                    options=valid_classes,
                    index=min(1, len(valid_classes) - 1),
                )
            if st.session_state.get("last_pos_class") != pos_class:
                st.session_state["last_pos_class"] = pos_class
                st.session_state["knn_result"] = None
                st.session_state["cart_result"] = None
            if not is_binary:
                st.info(
                    f"Multiclass problem detected ({len(valid_classes)} classes: {', '.join(valid_classes)}). "
                    "Precision, Recall, and F-measure use **macro averaging (`average='macro'`)**."
                )

            sub_knn, sub_cart, sub_clf_compare = st.tabs(["KNN", "CART", "Comparison"])

            # --- KNN SUB-TAB ---
            with sub_knn:
                kc1, kc2, kc3, kc4, kc5 = st.columns(5)
                knn_test_size = float(kc1.slider("Test split", 0.10, 0.40, 0.20, 0.05, key="knn_ts"))
                knn_seed = int(kc2.number_input("Seed", 0, 99999, int(random_state), key="knn_seed"))
                knn_k_min = int(kc3.number_input("k min", 1, 15, 1, key="knn_kmin"))
                if "knn_kmax" in st.session_state and int(st.session_state["knn_kmax"]) < knn_k_min:
                    st.session_state["knn_kmax"] = knn_k_min
                knn_k_max = int(kc4.number_input("k max", max(2, knn_k_min), 30, max(knn_k_min, 10), key="knn_kmax"))
                knn_scaler = kc5.selectbox("Scaler (fit on train only)", ["minmax", "standard", "none"], index=0, key="knn_sc")

                if st.button("Run KNN Sweep", type="primary"):
                    try:
                        sweep = run_knn_sweep(
                            X_df=X_sup,
                            y=y_sup,
                            config=prep_config,
                            k_min=knn_k_min,
                            k_max=knn_k_max,
                            test_size=knn_test_size,
                            random_state=knn_seed,
                            scaler_type=knn_scaler,
                            positive_class=pos_class,
                        )
                        st.session_state["knn_result"] = sweep
                    except ValueError as err:
                        st.error(f"KNN error: {err}")

                sweep_res: Optional[KNNSweepResult] = st.session_state.get("knn_result")
                if sweep_res is not None:
                    best_k_p = sweep_res.best_k_precision
                    best_k_a = sweep_res.best_k_accuracy
                    best_k_f = sweep_res.best_k_f1
                    default_k = best_k_f  # balanced criterion; precision alone favours k that rarely predicts "positive"

                    km1, km2, km3, km4 = st.columns(4)
                    km1.metric("Best k (Precision)", f"k = {best_k_p}", delta=f"{sweep_res.results_df.loc[best_k_p, 'Precision']:.3f}")
                    km2.metric("Best k (Accuracy)", f"k = {best_k_a}", delta=f"{sweep_res.results_df.loc[best_k_a, 'Accuracy']:.3f}")
                    km3.metric("Best k (F-measure)", f"k = {best_k_f}", delta=f"{sweep_res.results_df.loc[best_k_f, 'F-measure']:.3f}")
                    km4.metric("Hand-written == sklearn", "Yes" if sweep_res.handwritten_matches_sklearn else "Differs on ties")

                    st.caption(
                        "Best k is chosen by 5-fold cross-validation on the training set; the scores above are on the test set. "
                        "The confusion matrix and the explanation below default to the k with the best CV F-measure: "
                        "Precision alone can be maximised by a k that rarely predicts the positive class "
                        "(this happens with even k, where ties go to the first class alphabetically)."
                    )

                    p1, p2 = st.columns(2)
                    with p1:
                        fig_kp = knn_precision_figure(sweep_res.results_df, best_k_p)
                        st.plotly_chart(fig_kp, width="stretch")
                        st.session_state["export_figures_plotly"]["KNN_Precision_vs_k"] = fig_kp
                    with p2:
                        fig_ka = knn_all_metrics_figure(sweep_res.results_df)
                        st.plotly_chart(fig_ka, width="stretch")
                        st.session_state["export_figures_plotly"]["KNN_All_Metrics"] = fig_ka

                    st.markdown(f"#### Metrics Table (`{sweep_res.averaging}`)")
                    styled_knn = sweep_res.results_df.round(4).style.highlight_max(
                        subset=["CV Precision"],
                        props="background-color: #dcfce7; color: #0f172a; font-weight: 600;",
                    )
                    st.dataframe(styled_knn, width="stretch")

                    chosen_k_cm = st.selectbox(
                        "Inspect confusion matrix for k =",
                        options=list(sweep_res.results_df.index),
                        index=list(sweep_res.results_df.index).index(default_k),
                    )
                    cm_col1, cm_col2 = st.columns([1, 1])
                    with cm_col1:
                        fig_cm_knn = confusion_matrix_figure(
                            sweep_res.confusion_matrices[chosen_k_cm],
                            classes=sweep_res.classes,
                            title=f"KNN Confusion Matrix (k = {chosen_k_cm})",
                        )
                        st.plotly_chart(fig_cm_knn, width="stretch")
                    with cm_col2:
                        if chosen_k_cm in sweep_res.per_class_tables:
                            st.markdown(f"**Per-class counts (k = {chosen_k_cm})**")
                            st.dataframe(sweep_res.per_class_tables[chosen_k_cm], width="stretch", hide_index=True)

                    st.divider()
                    st.markdown("#### Explain a Prediction (Hand-Written `knn_predict`)")
                    ex1, ex2 = st.columns(2)
                    sample_pos = int(
                        ex1.number_input(
                            "Test sample index (0 to N_test - 1)",
                            min_value=0,
                            max_value=max(0, len(sweep_res.y_test) - 1),
                            value=0,
                            step=1,
                        )
                    )
                    explain_k = int(
                        ex2.selectbox(
                            "k for explanation",
                            options=list(sweep_res.results_df.index),
                            index=list(sweep_res.results_df.index).index(default_k),
                            key="explain_k",
                        )
                    )
                    exp = explain_knn_prediction(sweep_res, test_pos=sample_pos, k=explain_k)
                    e1, e2, e3 = st.columns(3)
                    e1.metric("True Class", str(exp["true_class"]))
                    e2.metric("Predicted Class (vote)", str(exp["predicted_class"]))
                    e3.metric("Neighbor Vote Tally", ", ".join(f"{cls}: {cnt}" for cls, cnt in exp["vote_counts"].items()))
                    st.dataframe(exp["neighbors_df"], width="stretch")

            # --- CART SUB-TAB ---
            with sub_cart:
                ct1, ct2, ct3, ct4 = st.columns(4)
                cart_criterion = ct1.selectbox("Criterion", ["gini", "entropy"], index=0)
                use_max_depth = ct2.checkbox("Limit max_depth", value=False)
                cart_max_depth = (
                    int(ct2.slider("max_depth", 1, 20, 4))
                    if use_max_depth
                    else None
                )
                cart_min_split = int(ct3.number_input("min_samples_split", 2, 50, 2))
                cart_min_leaf = int(ct4.number_input("min_samples_leaf", 1, 50, 1))

                cp1, cp2, cp3, cp4 = st.columns(4)
                cart_use_cv = cp1.checkbox("Auto-tune ccp_alpha (5-fold CV)", value=False)
                cart_alpha = float(
                    cp2.number_input("ccp_alpha (manual)", 0.0, 0.5, 0.0, step=0.005, format="%.4f", disabled=cart_use_cv)
                )
                cart_compare_unpruned = cp3.checkbox("Compare vs. unpruned tree", value=True)
                cart_test_size = float(cp4.slider("Test split (CART)", 0.10, 0.40, 0.20, 0.05, key="cart_ts"))

                if st.button("Train & Evaluate CART", type="primary"):
                    try:
                        cart_res = run_cart(
                            X_df=X_sup,
                            y=y_sup,
                            config=prep_config,
                            criterion=cart_criterion,
                            max_depth=cart_max_depth,
                            min_samples_split=cart_min_split,
                            min_samples_leaf=cart_min_leaf,
                            ccp_alpha=cart_alpha,
                            use_cv_pruning=cart_use_cv,
                            compare_unpruned=cart_compare_unpruned,
                            test_size=cart_test_size,
                            random_state=int(random_state),
                            positive_class=pos_class,
                        )
                        st.session_state["cart_result"] = cart_res
                    except ValueError as err:
                        st.error(f"CART error: {err}")

                cart_res: Optional[CARTResult] = st.session_state.get("cart_result")
                if cart_res is not None:
                    cm_r1, cm_r2, cm_r3, cm_r4, cm_r5, cm_r6 = st.columns(6)
                    cm_r1.metric("Depth", str(cart_res.depth))
                    cm_r2.metric("Leaves", str(cart_res.n_leaves))
                    cm_r3.metric("Nodes", str(cart_res.n_nodes))
                    cm_r4.metric("Accuracy", f"{cart_res.metrics['Accuracy']:.4f}")
                    cm_r5.metric("Precision", f"{cart_res.metrics['Precision']:.4f}")
                    cm_r6.metric("F-measure", f"{cart_res.metrics['F-measure']:.4f}")

                    if cart_res.selected_cv_alpha is not None:
                        st.info(f"5-fold CV selected `ccp_alpha = {cart_res.selected_cv_alpha:.5f}`.")

                    if cart_res.unpruned_comparison is not None:
                        st.markdown("#### Configured vs. Unpruned CART")
                        st.dataframe(cart_res.unpruned_comparison.round(4), width="stretch")

                    if cart_res.cv_path_df is not None:
                        fig_cv = cart_cv_alpha_figure(cart_res.cv_path_df, cart_res.selected_cv_alpha or 0.0)
                        st.plotly_chart(fig_cv, width="stretch")

                    fig_tree = cart_tree_figure(cart_res.model, cart_res.feature_names, list(cart_res.model.classes_))
                    st.pyplot(fig_tree)
                    st.session_state["export_figures_mpl"]["CART_Tree"] = _fig_to_png_bytes_mpl(fig_tree)
                    plt.close(fig_tree)

                    c_left, c_right = st.columns(2)
                    with c_left:
                        fig_cm_cart = confusion_matrix_figure(
                            cart_res.metrics["confusion_matrix"],
                            classes=cart_res.classes,
                            title=f"CART Confusion Matrix ({cart_res.metrics['averaging']})",
                        )
                        st.plotly_chart(fig_cm_cart, width="stretch")
                        st.session_state["export_figures_plotly"]["CART_Confusion_Matrix"] = fig_cm_cart
                    with c_right:
                        fig_imp = cart_feature_importance_figure(cart_res.feature_importances)
                        st.plotly_chart(fig_imp, width="stretch")
                        st.session_state["export_figures_plotly"]["CART_Feature_Importances"] = fig_imp

                    with st.expander("Text Decision Rules (export_text)"):
                        st.code(cart_res.tree_rules, language="text")

            # --- CLASSIFICATION COMPARISON SUB-TAB ---
            with sub_clf_compare:
                knn_cmp: Optional[KNNSweepResult] = st.session_state.get("knn_result")
                cart_cmp: Optional[CARTResult] = st.session_state.get("cart_result")

                if knn_cmp is None or cart_cmp is None:
                    missing_models = []
                    if knn_cmp is None:
                        missing_models.append("**KNN**")
                    if cart_cmp is None:
                        missing_models.append("**CART**")
                    st.info(
                        f"Run {' and '.join(missing_models)} in the previous sub-tab(s) to compare KNN and CART."
                    )
                else:
                    cmp_k = int(
                        st.selectbox(
                            "Select KNN k for comparison",
                            options=list(knn_cmp.results_df.index),
                            index=list(knn_cmp.results_df.index).index(knn_cmp.best_k_f1),
                            key="clf_cmp_k",
                        )
                    )
                    if (
                        abs(knn_cmp.test_size - cart_cmp.test_size) > 1e-9
                        or knn_cmp.random_state != cart_cmp.random_state
                    ):
                        st.warning(
                            f"KNN used `test_size={knn_cmp.test_size:.2f}, seed={knn_cmp.random_state}` while "
                            f"CART used `test_size={cart_cmp.test_size:.2f}, seed={cart_cmp.random_state}`. "
                            "For a strictly fair comparison, use the same test split and seed in both tabs."
                        )
                    else:
                        st.caption(
                            f"Both models evaluated on the same stratified test split "
                            f"(`test_size={cart_cmp.test_size:.2f}`, `seed={cart_cmp.random_state}`, "
                            f"`N_test={len(knn_cmp.y_test)}`, averaging: `{cart_cmp.metrics['averaging']}`)."
                        )

                    # 1. Classification Reports (TP7 Cell 8)
                    st.markdown("#### Classification Reports (Test Set)")
                    rep_col1, rep_col2 = st.columns(2)
                    with rep_col1:
                        st.markdown(f"**KNN (k = {cmp_k})**")
                        knn_rep = classification_report(
                            knn_cmp.y_test,
                            knn_cmp.predictions[cmp_k],
                            labels=[str(c) for c in knn_cmp.classes],
                            target_names=[str(c) for c in knn_cmp.classes],
                            zero_division=0,
                        )
                        st.code(knn_rep, language="text")
                    with rep_col2:
                        st.markdown("**CART**")
                        if cart_cmp.y_test is not None and cart_cmp.y_pred is not None:
                            cart_rep = classification_report(
                                cart_cmp.y_test,
                                cart_cmp.y_pred,
                                labels=[str(c) for c in cart_cmp.classes],
                                target_names=[str(c) for c in cart_cmp.classes],
                                zero_division=0,
                            )
                            st.code(cart_rep, language="text")
                        else:
                            st.caption("Re-run CART to display per-class classification report.")

                    # 2. Side-by-Side Confusion Matrices (TP7 Cell 8)
                    st.markdown("#### Side-by-Side Confusion Matrices")
                    cm_c1, cm_c2 = st.columns(2)
                    with cm_c1:
                        fig_cmp_knn_cm = confusion_matrix_figure(
                            knn_cmp.confusion_matrices[cmp_k],
                            classes=knn_cmp.classes,
                            title=f"Confusion Matrix - KNN (k = {cmp_k})",
                            color_scale="Blues",
                        )
                        st.plotly_chart(fig_cmp_knn_cm, width="stretch", key="cmp_cm_knn")
                    with cm_c2:
                        fig_cmp_cart_cm = confusion_matrix_figure(
                            cart_cmp.metrics["confusion_matrix"],
                            classes=cart_cmp.classes,
                            title="Confusion Matrix - CART",
                            color_scale="Greens",
                        )
                        st.plotly_chart(fig_cmp_cart_cm, width="stretch", key="cmp_cm_cart")

                    # 3. Performance Comparison Table (TP7 Cell 9)
                    st.markdown("#### Performance Comparison Table (Test Set)")
                    knn_row = knn_cmp.results_df.loc[cmp_k]
                    clf_comp_df = pd.DataFrame(
                        {
                            f"KNN (k = {cmp_k})": {
                                "Accuracy": float(knn_row["Accuracy"]),
                                "Precision": float(knn_row["Precision"]),
                                "Recall": float(knn_row["Recall"]),
                                "F-measure": float(knn_row["F-measure"]),
                            },
                            "CART": {
                                "Accuracy": float(cart_cmp.metrics["Accuracy"]),
                                "Precision": float(cart_cmp.metrics["Precision"]),
                                "Recall": float(cart_cmp.metrics["Recall"]),
                                "F-measure": float(cart_cmp.metrics["F-measure"]),
                            },
                        }
                    ).T
                    st.dataframe(
                        clf_comp_df.round(4).style.highlight_max(
                            props="background-color: #dcfce7; color: #0f172a; font-weight: 600;"
                        ),
                        width="stretch",
                    )

                    # 4. Grouped Bar Chart (TP7 Cell 9)
                    fig_clf_comp = classification_comparison_figure(
                        clf_comp_df,
                        title=f"Performance Comparison: KNN (k = {cmp_k}) vs CART",
                    )
                    st.plotly_chart(fig_clf_comp, width="stretch", key="cmp_clf_bars")
                    st.session_state["export_figures_plotly"]["Classification_KNN_vs_CART"] = fig_clf_comp

# ===========================================================================
# TAB 4: EXPORT
# ===========================================================================
with tab_export:
    st.subheader("Export Results, Figures & Run Report")

    exp_eval_map = {
        k_alg: v for k_alg, v in st.session_state["clustering_evaluations"].items() if k_alg in selected_algos
    }
    exp_res_map = {
        k_alg: v for k_alg, v in st.session_state["clustering_results"].items() if k_alg in selected_algos
    }

    clustering_df_exp: Optional[pd.DataFrame] = (
        build_clustering_metrics_table(exp_eval_map) if exp_eval_map else None
    )
    params_df_exp: Optional[pd.DataFrame] = (
        pd.DataFrame([{"Algorithm": name, **{k: str(v) for k, v in res.params.items()}} for name, res in exp_res_map.items()]).set_index("Algorithm")
        if exp_res_map
        else None
    )

    st.markdown("#### 1. Tables (CSV)")
    dc1, dc2, dc3 = st.columns(3)
    if clustering_df_exp is not None:
        dc1.download_button(
            "Download Clustering Metrics (.csv)",
            data=clustering_df_exp.to_csv().encode("utf-8"),
            file_name="clustering_metrics.csv",
            mime="text/csv",
        )
    if params_df_exp is not None:
        dc2.download_button(
            "Download Clustering Parameters (.csv)",
            data=params_df_exp.to_csv().encode("utf-8"),
            file_name="clustering_parameters.csv",
            mime="text/csv",
        )
    knn_exp: Optional[KNNSweepResult] = st.session_state.get("knn_result")
    if knn_exp is not None:
        dc3.download_button(
            "Download KNN Metrics (.csv)",
            data=knn_exp.results_df.to_csv().encode("utf-8"),
            file_name="knn_metrics.csv",
            mime="text/csv",
        )
    if clustering_df_exp is None and knn_exp is None:
        st.caption("Run clustering or KNN to enable CSV metric exports.")

    st.markdown("#### 2. Markdown Summary Report")
    knn_best_dict = None
    if knn_exp is not None:
        bk = knn_exp.best_k_f1
        knn_best_dict = {"best_k_cv_f_measure": bk, **{c: round(float(knn_exp.results_df.loc[bk, c]), 4) for c in knn_exp.results_df.columns}}
    cart_exp: Optional[CARTResult] = st.session_state.get("cart_result")
    cart_summary_dict = None
    if cart_exp is not None:
        cart_summary_dict = {
            "depth": cart_exp.depth,
            "leaves": cart_exp.n_leaves,
            "nodes": cart_exp.n_nodes,
            "Accuracy": round(cart_exp.metrics["Accuracy"], 4),
            "Precision": round(cart_exp.metrics["Precision"], 4),
            "Recall": round(cart_exp.metrics["Recall"], 4),
            "F-measure": round(cart_exp.metrics["F-measure"], 4),
        }

    md_report = build_markdown_run_report(
        dataset_name=uploaded_file.name,
        summary=prep_data.summary,
        k=_k_label(exp_res_map, k_curr),
        clustering_df=clustering_df_exp,
        params_df=params_df_exp,
        knn_best_row=knn_best_dict,
        cart_summary=cart_summary_dict,
    )
    st.download_button(
        "Download Markdown Summary Report (.md)",
        data=md_report.encode("utf-8"),
        file_name="analysis_report.md",
        mime="text/markdown",
    )

    st.markdown("#### 3. Figures (HTML / PNG)")
    mpl_figs: dict[str, bytes] = st.session_state.get("export_figures_mpl", {})
    plotly_figs: dict[str, Any] = st.session_state.get("export_figures_plotly", {})

    if not mpl_figs and not plotly_figs:
        st.caption("Visit the Clustering or Classification tabs to generate figures for export.")
    else:
        for name, png_bytes in mpl_figs.items():
            st.download_button(
                f"Download {name} (.png)",
                data=png_bytes,
                file_name=f"{name}.png",
                mime="image/png",
                key=f"dl_mpl_{name}",
            )

        can_png = _can_export_plotly_png()
        if not can_png:
            st.caption("Plotly `.png` export is disabled because `kaleido` is not available in this environment; `.html` export remains available.")

        for name, pfig in plotly_figs.items():
            c_html, c_png = st.columns(2)
            html_bytes = pfig.to_html(include_plotlyjs="cdn").encode("utf-8")
            c_html.download_button(
                f"Download {name} (.html)",
                data=html_bytes,
                file_name=f"{name}.html",
                mime="text/html",
                key=f"dl_html_{name}",
            )
            if can_png:
                c_png.download_button(
                    f"Download {name} (.png)",
                    data=lambda fig=pfig: fig.to_image(format="png", width=1100, height=620),
                    file_name=f"{name}.png",
                    mime="image/png",
                    key=f"dl_png_{name}",
                )
            else:
                c_png.button(
                    f"Download {name} (.png)",
                    disabled=True,
                    key=f"dl_png_disabled_{name}",
                    help="Requires kaleido >= 1.0.0",
                )
