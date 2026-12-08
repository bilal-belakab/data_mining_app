# Reuse Map — Notebooks to `DM_app` Modules

This document maps each module in `DM_app/` to the exact cells in the original practical-work notebooks (`TPs/`) from which its logic, parameters, and metrics were derived.

All dataset-specific rules present in the notebooks (e.g., `age > 120`, hardcoded `TSH` log-transform, zeros in `plas`/`mass`, hardcoded class names like `tested_positive`) were intentionally stripped.

---

## 1. Data Loading & Exploration (`src/data_loader.py`)

- **`TPs/tp1/tp1.ipynb` — Cell 4 (`charger_arff`, `afficher_infos`)**:
  - Loading `.arff` files via `scipy.io.arff.loadarff`.
  - Decoding byte-string object columns to UTF-8 strings and replacing `"?"` with `np.nan`.
  - Computing per-column summary metadata (dtypes, unique value counts, missing counts and percentages).
- **`TPs/tp1/tp1.ipynb` — Cells 7, 37, 76**:
  - Duplicate row counting (`df.duplicated().sum()`).
  - CSV loading options (`header=None` support, `na_values`).
- **`TPs/tp2/tp2.ipynb` — Cells 5, 7, 9**:
  - Stripping whitespace when decoding ARFF string columns (`.str.decode("utf-8").str.strip()`).
  - Dataset shape, dtypes, `describe()`, missing-value table, duplicate count.
- **`TPs/tp3/tp3.ipynb` — Cell 4**:
  - ARFF loading and decoding pattern.
- **Generic extensions added for any dataset**:
  - CSV separator auto-detection (`csv.Sniffer` / `sep=None`) + manual override, decimal separator option, `.xlsx` support (`openpyxl`), configurable missing-value tokens (`?`, `""`, `NA`, `N/A`, `null`), and generic ID-like column suggestion (`nunique(dropna=True) == len(df)` or monotonic integer row IDs).

---

## 2. Descriptive Statistics & Preprocessing (`src/preprocessing.py`)

- **`TPs/tp1/tp1.ipynb` — Cell 4 (`calculs`, `remplacer_manquantes`, `normaliser`) & Cells 11, 21**:
  - Five-number summary (`min`, `Q1`, `median`, `Q3`, `max`), `mean`, `mode`, and outlier count via `[Q1 - 1.5*IQR, Q3 + 1.5*IQR]`.
  - `MinMaxScaler` and `StandardScaler` normalization.
- **`TPs/tp2/tp2.ipynb` — Cells 11, 13**:
  - Generic cleaning steps: drop duplicate rows, drop columns with missing rate `> threshold` (default `50%`), median imputation for numeric columns and mode imputation for categorical columns, optional one-hot encoding (`pd.get_dummies(..., drop_first=True, dtype=float)`), optional `np.log1p` transform, drop near-constant columns (`value_counts(normalize=True).iloc[0] >= threshold`, default `98%`), and `StandardScaler`.
- **`TPs/tp3/tp3.ipynb` — Cells 6, 7**:
  - Numeric-only feature selection option (`Ignore` categoricals by default), median imputation, and `StandardScaler`.
- **Generic extensions added**:
  - Explicit categorical handling toggle (`Ignore (numeric features only)` default / `One-hot encode` / `Ordinal-encode`), configurable outlier treatment (`None` / `Clip to IQR fences` / `Flag > N std as NaN`), skewness suggestion (`|skew| > 2`) for user-selected `log1p`, and manual per-column "treat value as missing" control.

---

## 3. Choosing K (`src/k_selection.py`)

- **`TPs/tp2/tp2.ipynb` — Cell 15**:
  - Sweep `k = 1..k_max` using `KMeans(n_clusters=k, random_state=42, n_init=10)`.
  - Compute inertia (`model.inertia_`) for `k >= 1` and `silhouette_score` for `k >= 2`.
  - Automatic elbow detection: z-score both `x` (`k_values`) and `y` (`inertias`), compute perpendicular distance of each point to the line joining `(x_n[0], y_n[0])` and `(x_n[-1], y_n[-1])`, and pick `argmax(dist)`.
- **`TPs/tp3/tp3.ipynb` — Cell 9**:
  - Combined Elbow + Silhouette comparison table and selection logic.
- **Extension added**:
  - Preprocessing sensitivity helper running Elbow + Silhouette side-by-side for `Numeric-only` vs. `Numeric + One-hot`.

---

## 4. Unsupervised Clustering Algorithms (`src/algorithms/`)

- **`src/algorithms/kmeans.py`** — **`TPs/tp2/tp2.ipynb` (Cells 17, 25) & `TPs/tp3/tp3.ipynb` (Cell 20)**:
  - `KMeans(n_clusters=k, n_init=..., random_state=...)` returning cluster labels, `cluster_centers_`, `inertia_`, `n_iter_`, and wall-clock execution time.
- **`src/algorithms/kmedoids.py`** — **`TPs/tp3/tp3.ipynb` (Cells 2, 20) & `TPs/tp2/tp2.ipynb` (Cells 20, 21)**:
  - Primary interface matching `KMedoids(n_clusters=k, method='pam', init='k-medoids++', random_state=...)` from TP3, with automatic fallback to `kmedoids` (FasterPAM) or a pure-NumPy PAM (`k-medoids++` initialization + PAM build/swap, alongside TP2's `inertia_medoids` formula) if `sklearn_extra` is incompatible with the installed Python/NumPy/scikit-learn version.
- **`src/algorithms/hierarchical.py`** — **`TPs/tp3/tp3.ipynb` (Cells 11, 12)**:
  - **AGNES**: `AgglomerativeClustering(n_clusters=k, linkage=...)` (default `'ward'`).
  - **DIANA**: `BisectingKMeans(n_clusters=k, random_state=...)` as in TP3 Cell 11.
  - **Dendrogram linkage**: `scipy.cluster.hierarchy.linkage(X_sample, method=...)` on a representative random sample (≤ 150 points for readability).
- **`src/algorithms/dbscan.py`** — **`TPs/tp3/tp3.ipynb` (Cells 15, 16, 17, 18)**:
  - **k-distance graph**: `NearestNeighbors(n_neighbors=min_pts_ref)` with `min_pts_ref = X.shape[1] + 1`, sorted distances to the `min_pts_ref`-th neighbor.
  - **Automatic `(EPS, MinPts)` grid search**: Iterates over `MinPts` (from `min_pts_ref` or `3` up to `20`) and adaptive `EPS` values derived from the k-distance distribution (plus fallback coverage), retains pairs yielding exactly `K` non-noise clusters, filters by `MinPts >= dim + 1` and `Noise (%) < max_noise_pct` (default `10%`), and picks the pair maximizing `silhouette_score` on non-noise points.
  - Noise points (`label == -1`) tracked and reported explicitly.

---

## 5. Evaluation Metrics (`src/metrics.py`)

- **`TPs/tp3/tp3.ipynb` — Cell 21 (`evaluation`)**:
  - Noise mask `valid = labels != -1`.
  - Manual SSE / Inertia computed over non-noise clusters: `sum((pts - pts.mean(axis=0)) ** 2)`.
  - `silhouette_score(features[valid], labels[valid])` (noise excluded).
  - `adjusted_rand_score(y_true, labels)` and `v_measure_score(y_true, labels)` (noise `-1` counted as its own group; computed only when a label column is provided).
  - Extended safely for edge cases (`< 2` non-noise clusters or empty non-noise set → `NaN` with warning), plus optional `davies_bouldin_score`, `calinski_harabasz_score`, cluster sizes, noise %, and execution time.
- **`TPs/tp5/tp5.ipynb` — Cell 15 & `TPs/tp7/tp7.ipynb` — Cells 12, 13**:
  - Binary (`TP, TN, FP, FN`, Accuracy, Precision, Recall, F-measure with selectable positive class) and multiclass (`average="macro"` Precision, Recall, F1-score, per-class metrics, confusion matrix).

---

## 6. Supervised Classifiers (`src/algorithms/knn.py`, `src/algorithms/cart.py`)

- **`src/algorithms/knn.py`** — **`TPs/tp5/tp5.ipynb` (Cells 7, 9, 11, 12, 15)**:
  - Stratified train/test split (`train_test_split(..., stratify=y, test_size=..., random_state=...)`).
  - Scaler (`MinMaxScaler` by default, or `StandardScaler`) fitted strictly on `X_train`.
  - Sweep `k = 1..k_max` with `KNeighborsClassifier(n_neighbors=k)`.
  - Hand-written `knn_predict` (Euclidean distance + tie-breaking) generalized for binary and multiclass, plus single-test-sample explanation widget returning the `k` nearest neighbors table (distance, label, selected feature values) and vote breakdown.
- **`src/algorithms/cart.py`** — **`TPs/tp7/tp7.ipynb` (Cells 5, 10, 12, 13)**:
  - `DecisionTreeClassifier(criterion=..., max_depth=..., min_samples_split=..., min_samples_leaf=..., ccp_alpha=..., random_state=...)`.
  - Optional 5-fold Stratified CV cost-complexity pruning path (`cost_complexity_pruning_path`) and unpruned vs. pruned comparison (depth, leaf count, node count, test metrics).
  - Text rules (`sklearn.tree.export_text`), feature importances, confusion matrix, and `plot_tree` figure.

---

## 7. Visualizations (`src/plots.py`)

- **`TPs/tp1/tp1.ipynb` — Cell 4**: Numeric boxplots (`boxplots`).
- **`TPs/tp2/tp2.ipynb` — Cells 15, 17, 21, 27**: Elbow + Silhouette plots, PCA 2D scatter with centroids/medoids, inertia distribution.
- **`TPs/tp3/tp3.ipynb` — Cells 9, 12, 13, 15, 18, 22, 24**: Dual-axis Elbow + Silhouette chart, truncated Ward dendrogram (`truncate_mode='lastp'`), PCA scatter plots (including black `x` markers for DBSCAN noise), k-distance plot, Silhouette/ARI/V-measure bar charts, and 5-method Inertia histogram/bar chart.
- **`TPs/tp5/tp5.ipynb` — Cells 17, 18, 19**: Precision vs. `k`, all metrics vs. `k`, confusion matrix heatmaps.
- **`TPs/tp7/tp7.ipynb` — Cells 10, 12**: `plot_tree` diagram, CV `ccp_alpha` curve, confusion matrix heatmap.
- Upgraded to **Plotly** for interactive 2D/3D PCA scatter plots (handling `< 3` features gracefully), dual-axis Elbow/Silhouette, k-distance, comparison bars/histograms, and confusion matrices; **Matplotlib** retained for `dendrogram` and `plot_tree`.
