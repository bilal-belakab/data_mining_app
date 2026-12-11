"""CART Decision Tree classifier wrapper with pruning, CV alpha path, rules, and importances.

Derived from TPs/tp7/tp7.ipynb (Cells 5, 10, 12, 13).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

from src.algorithms.knn import cv_folds, prepare_supervised_split
from src.metrics import compute_classification_metrics
from src.preprocessing import PreprocessingConfig, TrainOnlyPreprocessor


@dataclass
class CARTResult:
    """Outputs of a CART DecisionTreeClassifier run (plus optional unpruned comparison)."""

    model: DecisionTreeClassifier
    feature_names: list[str]
    classes: list[Any]
    metrics: dict[str, Any]
    tree_rules: str
    feature_importances: pd.DataFrame
    depth: int
    n_leaves: int
    n_nodes: int
    unpruned_comparison: Optional[pd.DataFrame] = None
    cv_path_df: Optional[pd.DataFrame] = None
    selected_cv_alpha: Optional[float] = None
    y_test: Optional[np.ndarray] = None
    y_pred: Optional[np.ndarray] = None
    test_size: float = 0.20
    random_state: int = 42


def suggest_best_ccp_alpha(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    criterion: str = "gini",
    max_depth: Optional[int] = None,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    random_state: int = 42,
    n_splits: int = 5,
    config: Optional[PreprocessingConfig] = None,
) -> tuple[Optional[float], Optional[pd.DataFrame]]:
    """Use 5-fold Stratified CV on training data to select optimal ccp_alpha (TP7 Cell 10)."""
    config = config or PreprocessingConfig(drop_near_constant=False)
    if int(np.unique(y_train, return_counts=True)[1].min()) < 2:
        return None, None

    folds = []
    for tr, va in cv_folds(y_train, random_state, n_splits):
        prep = TrainOnlyPreprocessor(config).fit(X_train.iloc[tr])
        folds.append(prep.transform(X_train.iloc[tr], y_train[tr]) + prep.transform(X_train.iloc[va], y_train[va]))
    X_train, y_train = TrainOnlyPreprocessor(config).fit(X_train).transform(X_train, y_train)

    tree_kwargs = dict(
        criterion=criterion,
        max_depth=max_depth,
        min_samples_split=int(min_samples_split),
        min_samples_leaf=int(min_samples_leaf),
        random_state=random_state,
    )
    full_tree = DecisionTreeClassifier(**tree_kwargs)
    full_tree.fit(X_train, y_train)
    path = full_tree.cost_complexity_pruning_path(X_train, y_train)
    candidate_alphas = path.ccp_alphas[:-1] if len(path.ccp_alphas) > 1 else path.ccp_alphas
    if len(candidate_alphas) == 0:
        return None, None

    # Cap candidates to keep UI responsive on large trees
    if len(candidate_alphas) > 30:
        idx = np.unique(np.linspace(0, len(candidate_alphas) - 1, 30, dtype=int))
        candidate_alphas = candidate_alphas[idx]

    rows = []
    for alpha in candidate_alphas:
        t = DecisionTreeClassifier(ccp_alpha=float(alpha), **tree_kwargs)
        scores = np.array([t.fit(a, ya).score(b, yb) for a, ya, b, yb in folds])
        t.fit(X_train, y_train)
        rows.append(
            {
                "ccp_alpha": float(alpha),
                "leaves": int(t.get_n_leaves()),
                "cv_mean": float(scores.mean()),
                "cv_std": float(scores.std()),
            }
        )
    cv_df = pd.DataFrame(rows)
    best_cv = float(cv_df["cv_mean"].max())
    best_alpha = float(cv_df.loc[cv_df["cv_mean"] == best_cv, "ccp_alpha"].max())
    return best_alpha, cv_df


def run_cart(
    X_df: pd.DataFrame,
    y: pd.Series,
    criterion: str = "gini",
    max_depth: Optional[int] = None,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    ccp_alpha: float = 0.0,
    use_cv_pruning: bool = False,
    compare_unpruned: bool = True,
    test_size: float = 0.20,
    random_state: int = 42,
    positive_class: Optional[Any] = None,
    config: Optional[PreprocessingConfig] = None,
) -> CARTResult:
    """Train and evaluate CART DecisionTreeClassifier with optional pruning comparison."""
    X_train, X_test, y_train, y_test, classes = prepare_supervised_split(
        X_df, y, test_size=test_size, random_state=random_state
    )

    cv_df: Optional[pd.DataFrame] = None
    selected_alpha: Optional[float] = None
    effective_alpha = float(ccp_alpha)
    if use_cv_pruning:
        selected_alpha, cv_df = suggest_best_ccp_alpha(
            X_train,
            y_train,
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            config=config,
        )
        if selected_alpha is not None:
            effective_alpha = selected_alpha

    prep = TrainOnlyPreprocessor(config or PreprocessingConfig(drop_near_constant=False)).fit(X_train)
    X_train, y_train = prep.transform(X_train, y_train)
    X_test, y_test = prep.transform(X_test, y_test)

    model = DecisionTreeClassifier(
        criterion=criterion,
        max_depth=max_depth,
        min_samples_split=int(min_samples_split),
        min_samples_leaf=int(min_samples_leaf),
        ccp_alpha=effective_alpha,
        random_state=int(random_state),
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = compute_classification_metrics(y_test, y_pred, classes=classes, positive_class=positive_class)

    feature_names = list(X_train.columns)
    rules = export_text(model, feature_names=feature_names)
    imp_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": model.feature_importances_})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    comp_df: Optional[pd.DataFrame] = None
    if compare_unpruned:
        unpruned = DecisionTreeClassifier(criterion=criterion, random_state=int(random_state))
        unpruned.fit(X_train, y_train)
        y_pred_unp = unpruned.predict(X_test)
        m_unp = compute_classification_metrics(
            y_test, y_pred_unp, classes=classes, positive_class=positive_class
        )
        comp_df = pd.DataFrame(
            {
                "Unpruned CART": {
                    "Depth": int(unpruned.get_depth()),
                    "Leaves": int(unpruned.get_n_leaves()),
                    "Nodes": int(unpruned.tree_.node_count),
                    "Accuracy": m_unp["Accuracy"],
                    "Precision": m_unp["Precision"],
                    "Recall": m_unp["Recall"],
                    "F-measure": m_unp["F-measure"],
                },
                "Configured CART": {
                    "Depth": int(model.get_depth()),
                    "Leaves": int(model.get_n_leaves()),
                    "Nodes": int(model.tree_.node_count),
                    "Accuracy": metrics["Accuracy"],
                    "Precision": metrics["Precision"],
                    "Recall": metrics["Recall"],
                    "F-measure": metrics["F-measure"],
                },
            }
        ).T

    return CARTResult(
        model=model,
        feature_names=feature_names,
        classes=classes,
        metrics=metrics,
        tree_rules=rules,
        feature_importances=imp_df,
        depth=int(model.get_depth()),
        n_leaves=int(model.get_n_leaves()),
        n_nodes=int(model.tree_.node_count),
        unpruned_comparison=comp_df,
        cv_path_df=cv_df,
        selected_cv_alpha=selected_alpha,
        y_test=y_test,
        y_pred=y_pred,
        test_size=float(test_size),
        random_state=int(random_state),
    )
