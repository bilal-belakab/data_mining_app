"""Unit tests for KNN (including knn_predict == sklearn) and CART."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.neighbors import KNeighborsClassifier

from src.algorithms.cart import run_cart
from src.algorithms.knn import explain_knn_prediction, knn_predict, run_knn_sweep


def test_knn_predict_matches_sklearn_binary_and_multiclass():
    # Binary synthetic
    Xb, yb = make_classification(
        n_samples=120, n_features=5, n_informative=4, n_redundant=0, n_classes=2, random_state=42
    )
    df_b = pd.DataFrame(Xb, columns=[f"f{i}" for i in range(5)])
    y_ser_b = pd.Series(np.where(yb == 1, "pos", "neg"))

    sweep_b = run_knn_sweep(df_b, y_ser_b, k_min=1, k_max=10, positive_class="pos", random_state=42)
    assert sweep_b.handwritten_matches_sklearn is True
    assert len(sweep_b.results_df) == 10

    exp = explain_knn_prediction(sweep_b, test_pos=0, k=5)
    assert len(exp["neighbors_df"]) == 5

    # Multiclass synthetic
    Xm, ym = make_classification(
        n_samples=150, n_features=6, n_informative=5, n_redundant=0, n_classes=3, random_state=42
    )
    df_m = pd.DataFrame(Xm, columns=[f"f{i}" for i in range(6)])
    y_ser_m = pd.Series([f"c_{v}" for v in ym])

    sweep_m = run_knn_sweep(df_m, y_ser_m, k_min=1, k_max=8, random_state=42)
    assert sweep_m.averaging == "macro"
    assert sweep_m.handwritten_matches_sklearn is True

    # Direct check against sklearn KNeighborsClassifier
    for k in range(1, 9):
        sk = KNeighborsClassifier(n_neighbors=k).fit(sweep_m.X_train_scaled, sweep_m.y_train)
        sk_preds = sk.predict(sweep_m.X_test_scaled)
        hw_preds = np.array([knn_predict(x, k, sweep_m.X_train_scaled, sweep_m.y_train) for x in sweep_m.X_test_scaled])
        assert np.array_equal(hw_preds, sk_preds)


def test_cart_with_pruning_and_cv():
    X, y = make_classification(
        n_samples=150, n_features=5, n_informative=4, n_redundant=0, n_classes=3, random_state=42
    )
    df = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(5)])
    y_ser = pd.Series([f"cls_{v}" for v in y])

    res = run_cart(
        X_df=df,
        y=y_ser,
        criterion="gini",
        use_cv_pruning=True,
        compare_unpruned=True,
        random_state=42,
    )
    assert res.depth >= 1
    assert res.n_leaves >= 2
    assert res.unpruned_comparison is not None
    assert res.cv_path_df is not None
    assert "feat_" in res.tree_rules
