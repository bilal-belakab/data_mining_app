# Clustering & Classification Comparison App

Dataset-agnostic **Streamlit** application developed for the **FD1 (Data Mining)** module (4th-year Software Engineering, USTHB). It visually and quantitatively compares **5 unsupervised clustering algorithms** (**K-Means**, **K-Medoids**, **AGNES**, **DIANA**, **DBSCAN**) and **2 supervised classifiers** (**KNN**, **CART**).

## Features

- **Any Dataset (Upload-Only):** Supports `.csv` (auto-detected or manual separator, header toggle, decimal separator), `.arff` (with byte-string decoding and configurable missing-value tokens), and `.xlsx`.
- **Generic Preprocessing Only:** Zero hard-coded datasets, columns, or class names. Includes duplicate removal, column missingness threshold, median/mean/mode/row-drop imputation, near-constant column filtering, optional generic outlier handling (`IQR` clipping / `N` std flagging), optional `log1p` with skewness suggestions, manual "treat value as missing" controls, explicit categorical handling (`Ignore` default / `One-hot` / `Ordinal`), and `StandardScaler` / `MinMaxScaler` / `None`.
- **K Selection:** Elbow + Silhouette sweep with automatic elbow detection (TP2 z-score + line-distance method) and a **Preprocessing Sensitivity** side-by-side helper (`Numeric only` vs. `Numeric + One-hot`).
- **5 Clustering Algorithms:** K-Means, K-Medoids (PAM / `k-medoids++`), AGNES (Ward / Complete / Average / Single + truncated dendrogram), DIANA, and DBSCAN (k-distance graph + adaptive `(EPS, MinPts)` grid search + manual sliders).
- **Supervised Tab (KNN & CART):** Stratified train/test split, train-only scaling for KNN, `k = 1..max` sweep, hand-written `knn_predict` neighbor explanation widget, and CART (`gini` / `entropy`, pruning parameters, 5-fold CV `ccp_alpha` tuning, unpruned comparison, tree plot, text rules, and feature importances).
- **Exports:** Download metrics tables (`.csv`), figures (`.html` / `.png`), and a Markdown summary report (`.md`).

## Installation & Running

```bash
cd DM_app
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Running Unit Tests

```bash
cd DM_app
pytest
```

## Reuse Documentation

See [docs/reuse_map.md](docs/reuse_map.md) for the exact mapping between each module in `src/` and the original TP1, TP2, TP3, TP5, and TP7 notebook cells.
