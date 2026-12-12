# Data Mining Lab

A Streamlit web application for exploring tabular datasets, running and comparing clustering and classification algorithms, and exporting results.

## Features

- **1. Data**: Upload `.csv`, `.txt`, `.data`, `.xlsx`, `.xls`, or `.arff` datasets with configurable parsing options, column role/type inference, missing-value and outlier overview, and preprocessing (imputation, scaling, optional transforms).
- **2. Clustering**:
  - **Choose K**: Elbow and Silhouette analysis for selecting the number of clusters.
  - **Algorithms**: K-Means, K-Medoids, AGNES, DIANA, and DBSCAN.
  - **Comparison**: Side-by-side metrics, PCA scatter plots, and cluster size comparisons.
- **3. Classification**:
  - **KNN**: K-value sweep, evaluation metrics, and prediction explanation.
  - **CART**: Decision tree training, cost-complexity pruning (CV alpha), tree visualization, and feature importance.
  - **Comparison**: Side-by-side classification metrics and confusion matrices.
- **4. Export**: Download generated Markdown run reports, tables, and plots.

## Setup & Run

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure

```text
app.py                  # Main Streamlit application
requirements.txt        # Python dependencies
src/
  data_loader.py        # File loading, parsing, and dataset overview
  preprocessing.py      # Feature preprocessing pipeline
  k_selection.py        # Optimal K selection and sensitivity analysis
  metrics.py            # Clustering evaluation metrics
  plots.py              # Matplotlib / Plotly visualizations
  ui_components.py      # Tables, summaries, and Markdown report generation
  algorithms/
    kmeans.py
    kmedoids.py
    hierarchical.py     # AGNES and DIANA
    dbscan.py
    knn.py
    cart.py
```
