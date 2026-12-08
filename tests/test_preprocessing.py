"""Unit tests for src/preprocessing.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import PreprocessingConfig, run_preprocessing, suggest_skewed_columns


def _make_synthetic_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "f1": [1.0, 2.0, 2.0, 3.0, 4.0, 100.0, np.nan],
            "f2": [0.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "const_col": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "mostly_missing": [np.nan, np.nan, np.nan, np.nan, np.nan, 1.0, np.nan],
            "cat": ["A", "B", "B", "A", "C", "A", np.nan],
            "label": ["yes", "no", "no", "yes", "yes", "no", "yes"],
        }
    )


def test_default_ignore_categoricals_and_drop_thresholds():
    df = _make_synthetic_df()
    cfg = PreprocessingConfig(
        drop_duplicates=True,
        missing_col_threshold=0.50,
        numeric_imputation="median",
        drop_near_constant=True,
        near_constant_threshold=0.98,
        categorical_handling="ignore",
        scaling="standard",
    )
    res = run_preprocessing(
        df=df,
        feature_cols=["f1", "f2", "const_col", "mostly_missing", "cat"],
        column_types={
            "f1": "numeric",
            "f2": "numeric",
            "const_col": "numeric",
            "mostly_missing": "numeric",
            "cat": "categorical",
        },
        label_col="label",
        config=cfg,
    )
    assert res.summary.duplicates_dropped == 1
    assert "mostly_missing" in res.summary.dropped_missing_cols
    assert "const_col" in res.summary.dropped_near_constant_cols
    assert "cat" in res.summary.ignored_categorical_cols
    assert res.feature_names == ["f1", "f2"]
    assert res.X_scaled.shape == (6, 2)
    assert len(res.y) == 6
    assert np.allclose(res.X_scaled.mean(axis=0), 0.0, atol=1e-7)


def test_onehot_and_ordinal_encoding():
    df = _make_synthetic_df()
    cfg_oh = PreprocessingConfig(categorical_handling="onehot", drop_near_constant=False, scaling="minmax")
    res_oh = run_preprocessing(
        df,
        feature_cols=["f1", "f2", "cat"],
        column_types={"f1": "numeric", "f2": "numeric", "cat": "categorical"},
        label_col="label",
        config=cfg_oh,
    )
    assert res_oh.summary.onehot_created_cols == 2  # 3 categories with drop_first=True -> 2 cols
    assert res_oh.X_scaled.min() >= 0.0 - 1e-9
    assert res_oh.X_scaled.max() <= 1.0 + 1e-9

    cfg_ord = PreprocessingConfig(categorical_handling="ordinal", drop_near_constant=False, scaling="none")
    res_ord = run_preprocessing(
        df,
        feature_cols=["f1", "f2", "cat"],
        column_types={"f1": "numeric", "f2": "numeric", "cat": "categorical"},
        label_col=None,
        config=cfg_ord,
    )
    assert "cat" in res_ord.summary.ordinal_encoded_cols
    assert res_ord.y is None


def test_outliers_custom_missing_and_log1p():
    df = pd.DataFrame(
        {
            "val": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 500.0],
        }
    )
    skewed = suggest_skewed_columns(df, ["val"], skew_threshold=1.5)
    assert len(skewed) == 1 and skewed[0][0] == "val"

    cfg = PreprocessingConfig(
        drop_duplicates=False,
        outlier_method="clip_iqr",
        treat_value_as_missing=(("val", (0,)),),
        numeric_imputation="mean",
        log1p_cols=("val",),
        scaling="none",
    )
    res = run_preprocessing(df, ["val"], {"val": "numeric"}, None, cfg)
    assert res.summary.custom_missing_replaced["val"] == 1
    assert res.summary.imputed_numeric_cols["val"] == 1
    assert "val" in res.summary.log1p_applied_cols
    assert res.X_df["val"].max() < np.log1p(500.0)


def test_log1p_negative_raises():
    df = pd.DataFrame({"x": [-5.0, 1.0, 2.0, 3.0]})
    cfg = PreprocessingConfig(log1p_cols=("x",), scaling="none")
    with pytest.raises(ValueError, match="log1p"):
        run_preprocessing(df, ["x"], {"x": "numeric"}, None, cfg)
