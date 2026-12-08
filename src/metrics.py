"""Clustering and classification evaluation metrics.

Clustering evaluation() derived directly from TPs/tp3/tp3.ipynb (Cell 21).
Classification metrics derived from TPs/tp5/tp5.ipynb (Cell 15) and TPs/tp7/tp7.ipynb (Cells 12, 13).
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
    v_measure_score,
)


def compute_cluster_sizes(labels: np.ndarray) -> dict[int, int]:
    """Return cluster label -> count sorted descending by size (TP3 tailles)."""
    vals, counts = np.unique(labels, return_counts=True)
    return {int(v): int(c) for v, c in sorted(zip(vals, counts), key=lambda t: -t[1])}


def evaluation(
    features: np.ndarray,
    labels: np.ndarray,
    y_true: Optional[pd.Series | np.ndarray] = None,
    execution_time: Optional[float] = None,
    silhouette_sample_limit: int = 5000,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compute TP3 clustering metrics: Inertia (SSE), Silhouette, ARI, V-measure, and optional extras.

    Rules preserved from TP3 Cell 21:
    - Noise points (label == -1) are excluded from Inertia, Silhouette, Davies-Bouldin, and Calinski-Harabasz.
    - Noise points (label == -1) are kept as their own group when computing ARI and V-measure.
    - ARI and V-measure are omitted (None) if y_true is not provided.
    """
    labels_arr = np.asarray(labels)
    valid = labels_arr != -1
    n_total = len(labels_arr)
    noise_count = int((~valid).sum())
    noise_pct = float(100.0 * noise_count / n_total) if n_total > 0 else 0.0

    valid_labels = labels_arr[valid]
    unique_valid = np.unique(valid_labels)
    n_clusters = int(len(unique_valid))

    # Manual SSE / Inertia excluding noise (-1)
    inertia = 0.0
    if n_clusters > 0:
        for c in unique_valid:
            pts = features[labels_arr == c]
            inertia += float(np.sum((pts - pts.mean(axis=0)) ** 2))
    else:
        inertia = float("nan")

    # Internal indices require >= 2 valid clusters and strictly fewer clusters than valid samples
    can_score_internal = n_clusters >= 2 and int(valid.sum()) > n_clusters
    note = ""
    if can_score_internal:
        feats_valid = features[valid]
        sample_size = silhouette_sample_limit if len(feats_valid) > silhouette_sample_limit else None
        if sample_size is not None:
            note = f"Silhouette sampled on {sample_size} non-noise points"
        sil = float(
            silhouette_score(
                feats_valid,
                valid_labels,
                sample_size=sample_size,
                random_state=random_state if sample_size is not None else None,
            )
        )
        db = float(davies_bouldin_score(feats_valid, valid_labels))
        ch = float(calinski_harabasz_score(feats_valid, valid_labels))
    else:
        sil = float("nan")
        db = float("nan")
        ch = float("nan")

    ari: Optional[float] = None
    v_meas: Optional[float] = None
    if y_true is not None:
        y_ser = pd.Series(y_true).reset_index(drop=True)
        mask_y = y_ser.notna().to_numpy()
        if mask_y.sum() >= 2:
            y_clean = y_ser.iloc[mask_y].astype(str).to_numpy()
            lab_clean = labels_arr[mask_y]
            ari = float(adjusted_rand_score(y_clean, lab_clean))
            v_meas = float(v_measure_score(y_clean, lab_clean))
        else:
            ari = float("nan")
            v_meas = float("nan")

    result: dict[str, Any] = {
        "Inertia": inertia,
        "Silhouette": sil,
        "Davies-Bouldin": db,
        "Calinski-Harabasz": ch,
        "Clusters": n_clusters,
        "Noise (%)": noise_pct,
        "Noise count": noise_count,
        "Cluster sizes": compute_cluster_sizes(labels_arr),
        "Execution time (s)": execution_time if execution_time is not None else float("nan"),
        "Note": note,
    }
    if y_true is not None:
        result["ARI"] = ari
        result["V-measure"] = v_meas
    return result


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    classes: list[Any],
    positive_class: Optional[Any] = None,
) -> dict[str, Any]:
    """Compute Accuracy, Precision, Recall, F-measure, and confusion matrix for binary or multiclass."""
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    cm = confusion_matrix(y_t, y_p, labels=classes)
    acc = float(accuracy_score(y_t, y_p))

    is_binary = len(classes) == 2
    if is_binary:
        pos = positive_class if positive_class in classes else classes[1]
        prec = float(precision_score(y_t, y_p, pos_label=pos, zero_division=0))
        rec = float(recall_score(y_t, y_p, pos_label=pos, zero_division=0))
        f1 = float(f1_score(y_t, y_p, pos_label=pos, zero_division=0))
        pos_idx = classes.index(pos)
        neg_idx = 1 - pos_idx
        tp = int(cm[pos_idx, pos_idx])
        fn = int(cm[pos_idx, neg_idx])
        fp = int(cm[neg_idx, pos_idx])
        tn = int(cm[neg_idx, neg_idx])
        return {
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F-measure": f1,
            "TP": tp,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "confusion_matrix": cm,
            "averaging": f"binary (positive={pos})",
        }

    prec = float(precision_score(y_t, y_p, average="macro", zero_division=0))
    rec = float(recall_score(y_t, y_p, average="macro", zero_division=0))
    f1 = float(f1_score(y_t, y_p, average="macro", zero_division=0))
    per_class_rows = []
    for idx, cls in enumerate(classes):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        tn = int(cm.sum() - tp - fp - fn)
        per_class_rows.append({"Class": cls, "TP": tp, "TN": tn, "FP": fp, "FN": fn})

    return {
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F-measure": f1,
        "per_class_counts": pd.DataFrame(per_class_rows),
        "confusion_matrix": cm,
        "averaging": "macro",
    }
