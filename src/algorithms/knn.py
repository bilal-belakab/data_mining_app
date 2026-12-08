"""K-Nearest Neighbors classifier, sweep over k, and hand-written knn_predict explanation.

Derived from TPs/tp5/tp5.ipynb (Cells 7, 9, 11, 12, 15).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.metrics import compute_classification_metrics


@dataclass
class KNNSweepResult:
    """Results of running KNN over k = k_min..k_max with train-only scaling."""

    results_df: pd.DataFrame
    confusion_matrices: dict[int, np.ndarray]
    predictions: dict[int, np.ndarray]
    per_class_tables: dict[int, pd.DataFrame]
    classes: list[Any]
    averaging: str
    best_k_precision: int
    best_k_accuracy: int
    best_k_f1: int
    handwritten_matches_sklearn: bool
    X_train_raw: pd.DataFrame
    X_test_raw: pd.DataFrame
    X_train_scaled: np.ndarray
    X_test_scaled: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    test_indices: np.ndarray


def knn_predict(
    x: np.ndarray,
    k: int,
    X_ref: np.ndarray,
    y_ref: np.ndarray,
) -> Any:
    """Hand-written Euclidean KNN predictor (generalized from TP5 Cell 11).

    On a tie, np.unique returns sorted labels so np.argmax picks the first class in sorted order,
    matching scikit-learn KNeighborsClassifier.
    """
    dist = np.sqrt(((X_ref - x) ** 2).sum(axis=1))
    nearest = np.argsort(dist, kind="stable")[:k]
    vals, counts = np.unique(y_ref[nearest], return_counts=True)
    return vals[int(np.argmax(counts))]


def prepare_supervised_split(
    X_df: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, list[Any]]:
    """Create a stratified train/test split after dropping rows with missing target labels."""
    if y is None:
        raise ValueError("No label column selected. Choose a target/label column in the sidebar.")

    valid_mask = y.notna().to_numpy()
    X_clean = X_df.loc[valid_mask].reset_index(drop=True)
    y_clean = y.loc[valid_mask].astype(str).reset_index(drop=True)

    if len(y_clean) < 10:
        raise ValueError("At least 10 labeled samples are required for supervised train/test evaluation.")

    class_counts = y_clean.value_counts()
    if len(class_counts) < 2:
        raise ValueError("At least 2 distinct classes are required for classification.")

    min_count = int(class_counts.min())
    if min_count < 2:
        rare = class_counts[class_counts < 2].index.tolist()
        raise ValueError(
            f"Stratified split requires at least 2 samples per class. Class(es) with < 2 samples: {rare}."
        )

    n_test = int(np.ceil(len(y_clean) * test_size))
    if n_test < len(class_counts):
        raise ValueError(
            f"Test set size ({n_test} rows) is smaller than the number of classes ({len(class_counts)}). "
            "Increase test_size."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X_clean,
        y_clean,
        test_size=float(test_size),
        random_state=int(random_state),
        stratify=y_clean,
    )
    classes = sorted(y_clean.unique().tolist())
    return X_train, X_test, y_train.to_numpy(), y_test.to_numpy(), classes


def run_knn_sweep(
    X_df: pd.DataFrame,
    y: pd.Series,
    k_min: int = 1,
    k_max: int = 10,
    test_size: float = 0.20,
    random_state: int = 42,
    scaler_type: str = "minmax",
    positive_class: Optional[Any] = None,
) -> KNNSweepResult:
    """Run stratified split, train-only scaling, and evaluate KNN for k = k_min..k_max."""
    X_train, X_test, y_train, y_test, classes = prepare_supervised_split(
        X_df, y, test_size=test_size, random_state=random_state
    )

    if scaler_type == "minmax":
        scaler = MinMaxScaler().fit(X_train.to_numpy(dtype=float))
        Xtr = scaler.transform(X_train.to_numpy(dtype=float))
        Xte = scaler.transform(X_test.to_numpy(dtype=float))
    elif scaler_type == "standard":
        scaler = StandardScaler().fit(X_train.to_numpy(dtype=float))
        Xtr = scaler.transform(X_train.to_numpy(dtype=float))
        Xte = scaler.transform(X_test.to_numpy(dtype=float))
    else:
        Xtr = X_train.to_numpy(dtype=float)
        Xte = X_test.to_numpy(dtype=float)

    eff_k_min = max(1, int(k_min))
    eff_k_max = min(int(k_max), len(Xtr))
    if eff_k_max < eff_k_min:
        raise ValueError(f"k_max ({k_max}) must be >= k_min ({k_min}) and <= training set size ({len(Xtr)}).")

    is_binary = len(classes) == 2
    rows: list[dict[str, Any]] = []
    cms: dict[int, np.ndarray] = {}
    preds: dict[int, np.ndarray] = {}
    per_class_tables: dict[int, pd.DataFrame] = {}
    averaging = ""
    handwritten_ok = True

    for k in range(eff_k_min, eff_k_max + 1):
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(Xtr, y_train)
        y_pred = model.predict(Xte)
        preds[k] = y_pred

        # Verify hand-written knn_predict against sklearn
        hw_preds = np.array([knn_predict(x, k, Xtr, y_train) for x in Xte])
        if not np.array_equal(hw_preds, y_pred):
            handwritten_ok = False

        m = compute_classification_metrics(y_test, y_pred, classes=classes, positive_class=positive_class)
        averaging = m["averaging"]
        cms[k] = m["confusion_matrix"]
        if "per_class_counts" in m:
            per_class_tables[k] = m["per_class_counts"]

        row: dict[str, Any] = {"k": k}
        if is_binary:
            row.update({"TP": m["TP"], "TN": m["TN"], "FP": m["FP"], "FN": m["FN"]})
        row.update(
            {
                "Accuracy": m["Accuracy"],
                "Precision": m["Precision"],
                "Recall": m["Recall"],
                "F-measure": m["F-measure"],
            }
        )
        rows.append(row)

    results_df = pd.DataFrame(rows).set_index("k")
    best_k_prec = int(results_df["Precision"].idxmax())
    best_k_acc = int(results_df["Accuracy"].idxmax())
    best_k_f1 = int(results_df["F-measure"].idxmax())

    return KNNSweepResult(
        results_df=results_df,
        confusion_matrices=cms,
        predictions=preds,
        per_class_tables=per_class_tables,
        classes=classes,
        averaging=averaging,
        best_k_precision=best_k_prec,
        best_k_accuracy=best_k_acc,
        best_k_f1=best_k_f1,
        handwritten_matches_sklearn=handwritten_ok,
        X_train_raw=X_train,
        X_test_raw=X_test,
        X_train_scaled=Xtr,
        X_test_scaled=Xte,
        y_train=y_train,
        y_test=y_test,
        test_indices=X_test.index.to_numpy(),
    )


def explain_knn_prediction(
    sweep: KNNSweepResult,
    test_pos: int,
    k: int,
    display_feature_cols: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Explain a single test sample prediction using hand-written knn_predict (TP5 Cell 12)."""
    if test_pos < 0 or test_pos >= len(sweep.X_test_scaled):
        raise ValueError(f"Test sample index {test_pos} out of range [0, {len(sweep.X_test_scaled) - 1}].")

    x = sweep.X_test_scaled[test_pos]
    dist = np.sqrt(((sweep.X_train_scaled - x) ** 2).sum(axis=1))
    order = np.argsort(dist, kind="stable")[:k]

    cols = display_feature_cols if display_feature_cols else list(sweep.X_train_raw.columns[:4])
    table_data: dict[str, Any] = {
        "Distance": np.round(dist[order], 4),
        "Class": sweep.y_train[order],
    }
    for col in cols:
        if col in sweep.X_train_raw.columns:
            table_data[col] = sweep.X_train_raw[col].iloc[order].values

    neighbors_df = pd.DataFrame(table_data, index=range(1, k + 1))
    neighbors_df.index.name = "Rank"

    vals, counts = np.unique(sweep.y_train[order], return_counts=True)
    vote_counts = {str(v): int(c) for v, c in zip(vals, counts)}
    pred_hw = knn_predict(x, k, sweep.X_train_scaled, sweep.y_train)

    return {
        "sample_row_id": int(sweep.test_indices[test_pos]),
        "true_class": sweep.y_test[test_pos],
        "predicted_class": pred_hw,
        "neighbors_df": neighbors_df,
        "vote_counts": vote_counts,
        "sample_features": sweep.X_test_raw.iloc[test_pos][cols].to_dict(),
    }
