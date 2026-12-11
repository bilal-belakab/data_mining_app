"""Generic, dataset-agnostic preprocessing pipeline.

Derived from TPs/tp1/tp1.ipynb (Cells 4, 11, 21), TPs/tp2/tp2.ipynb (Cells 11, 13),
and TPs/tp3/tp3.ipynb (Cells 6, 7). Contains zero dataset-specific rules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder, StandardScaler


@dataclass(frozen=True)
class PreprocessingConfig:
    """User-configurable generic preprocessing options."""

    drop_duplicates: bool = True
    missing_col_threshold: float = 0.50
    numeric_imputation: str = "median"  # "median" | "mean" | "drop_rows"
    categorical_imputation: str = "most_frequent"  # "most_frequent" | "drop_rows"
    drop_near_constant: bool = True
    near_constant_threshold: float = 0.98
    outlier_method: str = "none"  # "none" | "clip_iqr" | "flag_std_nan"
    outlier_std_n: float = 3.0
    log1p_cols: tuple[str, ...] = ()
    treat_value_as_missing: tuple[tuple[str, tuple[Any, ...]], ...] = ()
    categorical_handling: str = "ignore"  # "ignore" | "onehot" | "ordinal"
    scaling: str = "standard"  # "standard" | "minmax" | "none"


@dataclass
class PreprocessingSummary:
    """Before/after audit log of every generic preprocessing action."""

    rows_before: int
    cols_before: int
    rows_after: int
    cols_after: int
    duplicates_dropped: int = 0
    rows_dropped_missing: int = 0
    dropped_missing_cols: list[str] = field(default_factory=list)
    dropped_near_constant_cols: list[str] = field(default_factory=list)
    ignored_categorical_cols: list[str] = field(default_factory=list)
    onehot_source_cols: list[str] = field(default_factory=list)
    onehot_created_cols: int = 0
    ordinal_encoded_cols: list[str] = field(default_factory=list)
    imputed_numeric_cols: dict[str, int] = field(default_factory=dict)
    imputed_categorical_cols: dict[str, int] = field(default_factory=dict)
    outlier_affected_cells: dict[str, int] = field(default_factory=dict)
    log1p_applied_cols: list[str] = field(default_factory=list)
    custom_missing_replaced: dict[str, int] = field(default_factory=dict)
    scaling_applied: str = "standard"
    notes: list[str] = field(default_factory=list)


@dataclass
class PreprocessedData:
    """Outputs of the generic preprocessing pipeline."""

    X_df: pd.DataFrame
    X_scaled: np.ndarray
    feature_names: list[str]
    y: Optional[pd.Series]
    kept_index: pd.Index
    summary: PreprocessingSummary
    scaler: Optional[Any] = None
    # Row-level cleaning only (nothing learned from the data): input for KNN / CART
    X_supervised: Optional[pd.DataFrame] = None
    y_supervised: Optional[pd.Series] = None


class TrainOnlyPreprocessor:
    """Data-dependent preprocessing steps, learned from training rows only (no test leakage)."""

    def __init__(self, config: PreprocessingConfig) -> None:
        self.config = config

    def _apply_outliers(self, X: pd.DataFrame) -> pd.DataFrame:
        for col, (low, high) in self.bounds_.items():
            values = X[col].astype(float)
            if self.config.outlier_method == "clip_iqr":
                X[col] = values.clip(lower=low, upper=high)
            else:
                X[col] = values.mask((values < low) | (values > high))
        return X

    def _encode(self, X: pd.DataFrame) -> pd.DataFrame:
        parts = [X[self.num_cols_].astype(float)]
        for col in self.cat_cols_:
            values = X[col].astype(object)
            categories = self.categories_[col]
            if self.config.categorical_handling == "onehot":
                # Drop the first category; categories unseen in training become all zeros
                for cat in categories[1:]:
                    parts.append((values == cat).astype(float).rename(f"{col}_{cat}"))
            else:
                codes = {cat: float(i) for i, cat in enumerate(categories)}
                parts.append(values.map(codes).fillna(-1.0).astype(float).rename(col))
        return pd.concat(parts, axis=1)

    def fit(self, X: pd.DataFrame) -> "TrainOnlyPreprocessor":
        cfg = self.config
        missing = X.isna().mean()
        cols = [c for c in X.columns if missing[c] <= cfg.missing_col_threshold and X[c].notna().any()]
        self.num_cols_ = [c for c in cols if pd.api.types.is_numeric_dtype(X[c])]
        self.cat_cols_ = [c for c in cols if c not in self.num_cols_]

        self.bounds_: dict[str, tuple[float, float]] = {}
        if cfg.outlier_method != "none":
            for col in self.num_cols_:
                valid = X[col].dropna().astype(float)
                if cfg.outlier_method == "clip_iqr":
                    q1, q3 = float(valid.quantile(0.25)), float(valid.quantile(0.75))
                    self.bounds_[col] = (q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))
                elif float(valid.std(ddof=0)) > 0:
                    mean, std = float(valid.mean()), float(valid.std(ddof=0))
                    self.bounds_[col] = (mean - cfg.outlier_std_n * std, mean + cfg.outlier_std_n * std)

        train = self._apply_outliers(X[cols].copy())
        train = train[self._rows_to_keep(train)]
        if train.empty:
            raise ValueError("No training rows remain after dropping rows with missing values.")

        self.fill_: dict[str, Any] = {}
        for col in self.num_cols_:
            stat = train[col].mean() if cfg.numeric_imputation == "mean" else train[col].median()
            self.fill_[col] = float(stat) if pd.notna(stat) else 0.0
        self.categories_: dict[str, list[Any]] = {}
        kept_cat_cols: list[str] = []
        for col in self.cat_cols_:
            mode_vals = train[col].dropna().mode()
            if mode_vals.empty:
                continue
            self.fill_[col] = mode_vals.iloc[0]
            self.categories_[col] = sorted(train[col].dropna().unique().tolist())
            kept_cat_cols.append(col)
        self.cat_cols_ = kept_cat_cols

        encoded = self._encode(self._impute_and_log(train))
        self.columns_ = list(encoded.columns)
        if cfg.drop_near_constant:
            self.columns_ = [
                c for c in self.columns_
                if float(encoded[c].value_counts(normalize=True).iloc[0]) < cfg.near_constant_threshold
            ]
        if not self.columns_:
            raise ValueError("No usable feature columns remain in the training data.")
        return self

    def _rows_to_keep(self, X: pd.DataFrame) -> np.ndarray:
        keep = np.ones(len(X), dtype=bool)
        if self.config.numeric_imputation == "drop_rows" and self.num_cols_:
            keep &= X[self.num_cols_].notna().all(axis=1).to_numpy()
        if self.config.categorical_imputation == "drop_rows" and self.cat_cols_:
            keep &= X[self.cat_cols_].notna().all(axis=1).to_numpy()
        return keep

    def _impute_and_log(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col, value in self.fill_.items():
            X[col] = X[col].fillna(value)
        for col in self.config.log1p_cols:
            if col in self.num_cols_:
                if float(X[col].min()) <= -1.0:
                    raise ValueError(f"Cannot apply log1p to column '{col}' (values <= -1).")
                X[col] = np.log1p(X[col])
        return X

    def transform(self, X: pd.DataFrame, y: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
        """Apply the learned steps; returns features and the matching labels."""
        out = self._apply_outliers(X[self.num_cols_ + self.cat_cols_].copy())
        keep = self._rows_to_keep(out)
        out = out[keep]
        if out.empty:
            raise ValueError("No rows remain after dropping rows with missing values.")
        encoded = self._encode(self._impute_and_log(out))
        return encoded[self.columns_], np.asarray(y)[keep]


def suggest_skewed_columns(
    df: pd.DataFrame,
    numeric_cols: list[str],
    skew_threshold: float = 2.0,
) -> list[tuple[str, float]]:
    """Suggest numeric columns with |skewness| > skew_threshold (never applied silently)."""
    suggestions: list[tuple[str, float]] = []
    for col in numeric_cols:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(s) >= 3 and s.nunique() > 2:
            sk = float(s.skew())
            if abs(sk) > skew_threshold and float(s.min()) >= 0.0:
                suggestions.append((col, round(sk, 3)))
    suggestions.sort(key=lambda item: abs(item[1]), reverse=True)
    return suggestions


def _apply_custom_missing_values(
    X: pd.DataFrame,
    treat_value_as_missing: tuple[tuple[str, tuple[Any, ...]], ...],
    numeric_cols: list[str],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Replace user-specified sentinel values with NaN in selected columns."""
    counts: dict[str, int] = {}
    if not treat_value_as_missing:
        return X, counts

    num_set = set(numeric_cols)
    for col, vals in treat_value_as_missing:
        if col not in X.columns or not vals:
            continue
        parsed_vals: list[Any] = []
        for v in vals:
            if col in num_set:
                try:
                    parsed_vals.append(float(v))
                except (TypeError, ValueError):
                    parsed_vals.append(v)
            else:
                parsed_vals.append(str(v))
        mask = X[col].isin(parsed_vals)
        n_replaced = int(mask.sum())
        if n_replaced > 0:
            X.loc[mask, col] = np.nan
            counts[col] = n_replaced
    return X, counts


def run_preprocessing(
    df: pd.DataFrame,
    feature_cols: list[str],
    column_types: dict[str, str],
    label_col: Optional[str],
    config: PreprocessingConfig,
) -> PreprocessedData:
    """Execute the generic preprocessing pipeline without touching or leaking the label column."""
    if not feature_cols:
        raise ValueError("No feature columns selected. Select at least one feature in the sidebar.")

    active_num_cols = [c for c in feature_cols if c in df.columns and column_types.get(c) == "numeric"]
    active_cat_cols = [c for c in feature_cols if c in df.columns and column_types.get(c) == "categorical"]
    ordered_features = [c for c in feature_cols if c in active_num_cols or c in active_cat_cols]

    if not ordered_features:
        raise ValueError("All selected columns are marked as 'ignore' or missing from the dataset.")

    summary = PreprocessingSummary(
        rows_before=len(df),
        cols_before=len(ordered_features),
        rows_after=len(df),
        cols_after=len(ordered_features),
        scaling_applied=config.scaling,
    )

    X = df[ordered_features].copy()
    y_series = df[label_col].copy() if (label_col and label_col in df.columns) else None

    # 1. Coerce types cleanly according to user overrides
    for col in active_num_cols:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    for col in active_cat_cols:
        mask_na = X[col].isna()
        X[col] = X[col].astype(str).where(~mask_na, np.nan)

    # 2. User-defined "treat value as missing" (manual control only)
    X, custom_missing_counts = _apply_custom_missing_values(
        X, config.treat_value_as_missing, active_num_cols
    )
    summary.custom_missing_replaced = custom_missing_counts

    # 3. Handle categorical ignoring early if requested, or keep for duplicate detection?
    # Note: if categorical columns are ignored, we drop them before duplicate removal only if
    # categorical_handling == "ignore" would otherwise keep duplicate numeric rows. However,
    # keeping exact row alignment with df when drop_duplicates runs on selected features is consistent
    # with TP2 (drop duplicates on active table) and avoids silently merging distinct samples.
    # Let's drop duplicates on the active feature (+ label if present, or features) — actually
    # never use label to alter clustering features, so drop duplicates on active features (or X).
    if config.drop_duplicates:
        before_dup = len(X)
        # Rows with equal features but different labels are NOT duplicates
        table = X if y_series is None else pd.concat([X, y_series.rename("__label__")], axis=1)
        X = X.loc[~table.duplicated()]
        summary.duplicates_dropped = before_dup - len(X)
        if y_series is not None:
            y_series = y_series.loc[X.index]

    # 4. Categorical handling: Ignore (default) keeps numeric columns only
    if config.categorical_handling == "ignore":
        if active_cat_cols:
            summary.ignored_categorical_cols = list(active_cat_cols)
            X = X.drop(columns=active_cat_cols)
            active_cat_cols = []
    if X.shape[1] == 0:
        raise ValueError(
            "No numeric features remain because categorical columns are set to 'Ignore'. "
            "Select numeric columns or switch categorical handling to One-hot / Ordinal encode."
        )

    X_supervised = X.reset_index(drop=True)
    y_supervised = None if y_series is None else y_series.reset_index(drop=True)

    # 5. Drop columns exceeding missing-value threshold
    missing_rates = X.isna().mean()
    cols_to_drop_missing = [c for c in X.columns if missing_rates[c] > config.missing_col_threshold]
    if cols_to_drop_missing:
        summary.dropped_missing_cols = cols_to_drop_missing
        X = X.drop(columns=cols_to_drop_missing)
        active_num_cols = [c for c in active_num_cols if c not in cols_to_drop_missing]
        active_cat_cols = [c for c in active_cat_cols if c not in cols_to_drop_missing]

    if X.shape[1] == 0:
        raise ValueError(
            f"All feature columns exceeded the {config.missing_col_threshold * 100:.0f}% missing-value threshold."
        )

    # 6. Generic outlier handling on numeric columns (before imputation if flagging as NaN)
    if config.outlier_method != "none" and active_num_cols:
        for col in active_num_cols:
            s = X[col]
            valid = s.dropna()
            if valid.empty:
                continue
            if config.outlier_method == "clip_iqr":
                q1 = float(valid.quantile(0.25))
                q3 = float(valid.quantile(0.75))
                iqr = q3 - q1
                low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                n_out = int(((valid < low) | (valid > high)).sum())
                if n_out > 0:
                    X[col] = s.clip(lower=low, upper=high)
                    summary.outlier_affected_cells[col] = n_out
            elif config.outlier_method == "flag_std_nan":
                mean = float(valid.mean())
                std = float(valid.std(ddof=0))
                if std > 0:
                    mask_out = (s - mean).abs() > (config.outlier_std_n * std)
                    n_out = int(mask_out.sum())
                    if n_out > 0:
                        X.loc[mask_out, col] = np.nan
                        summary.outlier_affected_cells[col] = n_out

    # 7. Missing-value imputation or row dropping
    rows_before_missing_drop = len(X)
    if config.numeric_imputation == "drop_rows" and active_num_cols:
        X = X.dropna(subset=active_num_cols)
    if config.categorical_imputation == "drop_rows" and active_cat_cols:
        X = X.dropna(subset=active_cat_cols)

    summary.rows_dropped_missing = rows_before_missing_drop - len(X)
    if y_series is not None:
        y_series = y_series.loc[X.index]

    if len(X) == 0:
        raise ValueError("Zero rows remain after dropping rows with missing values.")

    # Impute remaining missing values
    empty_cols: list[str] = []
    for col in active_num_cols:
        n_miss = int(X[col].isna().sum())
        if n_miss > 0:
            if X[col].dropna().empty:
                empty_cols.append(col)
                continue
            fill_val = float(X[col].median()) if config.numeric_imputation == "median" else float(X[col].mean())
            X[col] = X[col].fillna(fill_val)
            summary.imputed_numeric_cols[col] = n_miss

    for col in active_cat_cols:
        n_miss = int(X[col].isna().sum())
        if n_miss > 0:
            mode_vals = X[col].dropna().mode()
            if mode_vals.empty:
                empty_cols.append(col)
                continue
            X[col] = X[col].fillna(mode_vals.iloc[0])
            summary.imputed_categorical_cols[col] = n_miss

    if empty_cols:
        X = X.drop(columns=empty_cols)
        active_num_cols = [c for c in active_num_cols if c not in empty_cols]
        active_cat_cols = [c for c in active_cat_cols if c not in empty_cols]
        summary.dropped_missing_cols.extend(empty_cols)

    if X.shape[1] == 0:
        raise ValueError("No non-empty feature columns remain after imputation.")

    # 8. Optional log1p transform on user-selected numeric columns
    for col in config.log1p_cols:
        if col in active_num_cols and col in X.columns:
            min_val = float(X[col].min())
            if min_val <= -1.0:
                raise ValueError(
                    f"Cannot apply log1p to column '{col}' because it contains values <= -1 (min = {min_val:.3g})."
                )
            if min_val < 0.0:
                summary.notes.append(
                    f"Column '{col}' has negative values (min = {min_val:.3g}); log1p was still applied since min > -1."
                )
            X[col] = np.log1p(X[col])
            summary.log1p_applied_cols.append(col)

    # 9. Categorical encoding
    if active_cat_cols:
        if config.categorical_handling == "onehot":
            cols_before_enc = X.shape[1]
            summary.onehot_source_cols = list(active_cat_cols)
            X = pd.get_dummies(X, columns=active_cat_cols, drop_first=True, dtype=float)
            summary.onehot_created_cols = X.shape[1] - (cols_before_enc - len(active_cat_cols))
        elif config.categorical_handling == "ordinal":
            summary.ordinal_encoded_cols = list(active_cat_cols)
            enc = OrdinalEncoder(dtype=float)
            X[active_cat_cols] = enc.fit_transform(X[active_cat_cols].astype(str))

    if X.shape[1] == 0:
        raise ValueError(
            "Zero feature columns remain after encoding (e.g., single-category columns dropped by drop_first=True)."
        )

    # 10. Drop near-constant columns (generic information filter from TP2)
    if config.drop_near_constant:
        near_const = []
        for col in X.columns:
            top_freq = float(X[col].value_counts(normalize=True, dropna=False).iloc[0])
            if top_freq >= config.near_constant_threshold:
                near_const.append(col)
        if near_const:
            summary.dropped_near_constant_cols = near_const
            X = X.drop(columns=near_const)

    if X.shape[1] == 0:
        raise ValueError(
            "All remaining columns were dropped as near-constant. Lower or disable the near-constant filter."
        )

    kept_index = X.index
    X = X.reset_index(drop=True)
    if y_series is not None:
        y_series = y_series.reset_index(drop=True)

    # 11. Scaling
    X_num_values = X.to_numpy(dtype=float)
    scaler: Optional[Any] = None
    if config.scaling == "standard":
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_num_values)
    elif config.scaling == "minmax":
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X_num_values)
    elif config.scaling == "none":
        X_scaled = X_num_values.copy()
    else:
        raise ValueError(f"Unknown scaling method: {config.scaling}")

    summary.rows_after = len(X)
    summary.cols_after = X.shape[1]

    return PreprocessedData(
        X_df=X,
        X_scaled=X_scaled,
        feature_names=list(X.columns),
        y=y_series,
        kept_index=kept_index,
        summary=summary,
        scaler=scaler,
        X_supervised=X_supervised,
        y_supervised=y_supervised,
    )
