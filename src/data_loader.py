"""Dataset loading, decoding, missing-token normalization, and exploration helpers.

Derived from TPs/tp1/tp1.ipynb (Cells 4, 7, 37, 76), TPs/tp2/tp2.ipynb (Cells 5, 7, 9),
and TPs/tp3/tp3.ipynb (Cell 4). Fully dataset-agnostic.
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from scipy.io import arff

DEFAULT_MISSING_TOKENS: tuple[str, ...] = ("?", "", "NA", "N/A", "null")


@dataclass
class LoadedDataset:
    """Container holding a parsed DataFrame and loading metadata."""

    df: pd.DataFrame
    file_name: str
    file_type: str
    detected_separator: Optional[str] = None
    warnings: tuple[str, ...] = ()


def _default_column_type(series: pd.Series) -> str:
    """'numeric' for real numeric dtypes; booleans are categorical (they cannot be subtracted/averaged)."""
    if is_bool_dtype(series):
        return "categorical"
    return "numeric" if is_numeric_dtype(series) else "categorical"


def _clean_column_names(names: Iterable) -> list[str]:
    """Strip names and make them unique (a, a -> a, a_2) so df[col] always returns a Series."""
    cleaned = [str(c).strip() for c in names]
    seen: set[str] = set(cleaned)
    used: dict[str, int] = {}
    out: list[str] = []
    for name in cleaned:
        if name not in used:
            used[name] = 1
            out.append(name)
            continue
        n = used[name]
        while True:
            n += 1
            candidate = f"{name}_{n}"
            if candidate not in seen:
                break
        used[name] = n
        seen.add(candidate)
        used[candidate] = 1
        out.append(candidate)
    return out


def detect_csv_separator(text_sample: str) -> str:
    """Auto-detect a CSV delimiter from a text sample, defaulting to ','."""
    candidates = [",", ";", "\t", "|"]
    lines = [line for line in text_sample.splitlines() if line.strip()][:20]
    sample = "\n".join(lines)
    if not sample:
        return ","
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters="".join(candidates))
        if dialect.delimiter in candidates:
            return dialect.delimiter
    except csv.Error:
        pass

    counts = {sep: sum(line.count(sep) for line in lines) for sep in candidates}
    best_sep = max(counts, key=counts.get)
    return best_sep if counts[best_sep] > 0 else ","


def decode_and_clean_tokens(
    df: pd.DataFrame,
    missing_tokens: Iterable[str] = DEFAULT_MISSING_TOKENS,
) -> pd.DataFrame:
    """Decode byte-string columns (common in ARFF), strip whitespace, and map missing tokens to NaN."""
    cleaned = df.copy()
    tokens = list(missing_tokens)
    has_empty_token = "" in tokens
    non_empty_tokens = [t for t in tokens if t != ""]

    for col in cleaned.columns:
        if not is_numeric_dtype(cleaned[col]):
            series = cleaned[col]
            # Decode bytes when present (e.g., scipy.io.arff nominal attributes)
            if series.apply(lambda v: isinstance(v, (bytes, bytearray))).any():
                series = series.apply(
                    lambda v: v.decode("utf-8", errors="replace") if isinstance(v, (bytes, bytearray)) else v
                )
            # Strip surrounding whitespace on string values while preserving actual NaNs
            mask_notna = series.notna()
            series = series.where(~mask_notna, series.astype(str).str.strip())
            if has_empty_token:
                series = series.replace("", np.nan)
            if non_empty_tokens:
                series = series.replace(non_empty_tokens, np.nan)
            cleaned[col] = series

    return cleaned


def _try_coerce_numeric_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Convert object columns whose non-missing values are all numeric into numeric dtype."""
    out = df.copy()
    for col in out.columns:
        if not is_numeric_dtype(out[col]):
            non_null = out[col].dropna()
            if len(non_null) == 0:
                continue
            converted = pd.to_numeric(non_null, errors="coerce")
            if converted.notna().all():
                out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def load_csv_bytes(
    raw_bytes: bytes,
    file_name: str,
    separator: str = "auto",
    has_header: bool = True,
    decimal: str = ".",
    missing_tokens: Iterable[str] = DEFAULT_MISSING_TOKENS,
) -> LoadedDataset:
    """Load a CSV file from raw bytes with configurable separator, header, decimal, and missing tokens."""
    text: Optional[str] = None
    used_encoding = "utf-8"
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = raw_bytes.decode(enc)
            used_encoding = enc
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise ValueError(f"Unable to decode '{file_name}' as UTF-8 or Latin-1 text.")

    detected_sep = detect_csv_separator(text) if separator == "auto" else separator
    header_arg = 0 if has_header else None
    na_vals = list(missing_tokens)

    try:
        df = pd.read_csv(
            io.StringIO(text),
            sep=detected_sep,
            header=header_arg,
            decimal=decimal,
            na_values=na_vals,
            keep_default_na=True,
        )
    except Exception as exc:
        raise ValueError(
            f"Failed to parse CSV '{file_name}' with separator {detected_sep!r} and decimal {decimal!r}: {exc}"
        ) from exc

    if not has_header:
        df.columns = [f"col_{i}" for i in range(df.shape[1])]
    else:
        df.columns = _clean_column_names(df.columns)

    warnings_list: list[str] = []
    if df.shape[1] == 1 and separator == "auto":
        warnings_list.append(
            f"Only 1 column detected using separator {detected_sep!r}. Try selecting the separator manually."
        )
    if used_encoding == "latin-1":
        warnings_list.append("File decoded using fallback Latin-1 encoding.")

    df = decode_and_clean_tokens(df, missing_tokens=missing_tokens)
    df = _try_coerce_numeric_strings(df)
    return LoadedDataset(
        df=df,
        file_name=file_name,
        file_type="csv",
        detected_separator=detected_sep,
        warnings=tuple(warnings_list),
    )


def load_arff_bytes(
    raw_bytes: bytes,
    file_name: str,
    missing_tokens: Iterable[str] = DEFAULT_MISSING_TOKENS,
) -> LoadedDataset:
    """Load an ARFF file from raw bytes, decode byte strings, and normalize missing tokens."""
    text: Optional[str] = None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise ValueError(f"Unable to decode ARFF file '{file_name}'.")

    try:
        data, _meta = arff.loadarff(io.StringIO(text))
    except Exception as exc:
        raise ValueError(f"Failed to parse ARFF file '{file_name}': {exc}") from exc

    df = pd.DataFrame(data)
    df.columns = _clean_column_names(df.columns)
    df = decode_and_clean_tokens(df, missing_tokens=missing_tokens)
    df = _try_coerce_numeric_strings(df)
    return LoadedDataset(df=df, file_name=file_name, file_type="arff")


def load_excel_bytes(
    raw_bytes: bytes,
    file_name: str,
    has_header: bool = True,
    missing_tokens: Iterable[str] = DEFAULT_MISSING_TOKENS,
) -> LoadedDataset:
    """Load an Excel (.xlsx / .xls) file from raw bytes."""
    header_arg = 0 if has_header else None
    na_vals = list(missing_tokens)
    try:
        df = pd.read_excel(io.BytesIO(raw_bytes), header=header_arg, na_values=na_vals, keep_default_na=True)
    except Exception as exc:
        raise ValueError(f"Failed to parse Excel file '{file_name}': {exc}") from exc

    if not has_header:
        df.columns = [f"col_{i}" for i in range(df.shape[1])]
    else:
        df.columns = _clean_column_names(df.columns)

    df = decode_and_clean_tokens(df, missing_tokens=missing_tokens)
    df = _try_coerce_numeric_strings(df)
    return LoadedDataset(df=df, file_name=file_name, file_type="excel")


def load_uploaded_file(
    raw_bytes: bytes,
    file_name: str,
    separator: str = "auto",
    has_header: bool = True,
    decimal: str = ".",
    missing_tokens: Iterable[str] = DEFAULT_MISSING_TOKENS,
) -> LoadedDataset:
    """Dispatch loader based on file extension (.csv, .arff, .xlsx/.xls)."""
    if not raw_bytes:
        raise ValueError(f"Uploaded file '{file_name}' is empty.")

    lower = file_name.lower()
    if lower.endswith(".arff"):
        loaded = load_arff_bytes(raw_bytes, file_name, missing_tokens=missing_tokens)
    elif lower.endswith(".csv") or lower.endswith(".txt") or lower.endswith(".data"):
        loaded = load_csv_bytes(
            raw_bytes,
            file_name,
            separator=separator,
            has_header=has_header,
            decimal=decimal,
            missing_tokens=missing_tokens,
        )
    elif lower.endswith(".xlsx") or lower.endswith(".xls"):
        loaded = load_excel_bytes(
            raw_bytes,
            file_name,
            has_header=has_header,
            missing_tokens=missing_tokens,
        )
    else:
        raise ValueError(
            f"Unsupported file extension for '{file_name}'. Please upload a .csv, .arff, or .xlsx file."
        )

    if loaded.df.empty or loaded.df.shape[1] == 0:
        raise ValueError(f"Loaded dataset '{file_name}' contains no rows or columns.")
    return loaded


def _looks_like_id_name(name: str) -> bool:
    """True for names such as id, ID, user_id, customerId, order_no, 'Unnamed: 0' (not 'paid' or 'fluid')."""
    name = str(name).strip()
    if name.lower() in {"id", "index", "idx", "unnamed: 0"}:
        return True
    if re.search(r"[_\- .](id|no|number)$", name, flags=re.IGNORECASE):
        return True
    return bool(re.search(r"[a-z](Id|ID)$", name))


def suggest_id_columns(df: pd.DataFrame) -> list[str]:
    """Suggest row identifiers: all values distinct AND (ID-like name, or free text)."""
    n_rows = len(df)
    if n_rows <= 1:
        return []

    suggested: list[str] = []
    for col in df.columns:
        series = df[col]
        if series.notna().all() and series.nunique(dropna=False) == n_rows:
            if _looks_like_id_name(col) or not is_numeric_dtype(series):
                suggested.append(col)
    return suggested


def infer_column_types(df: pd.DataFrame) -> dict[str, str]:
    """Infer initial column types ('numeric' or 'categorical') from a DataFrame."""
    types: dict[str, str] = {}
    for col in df.columns:
        types[col] = _default_column_type(df[col])
    return types


def build_column_overview(
    df: pd.DataFrame,
    column_types: dict[str, str],
    label_col: Optional[str] = None,
    ignored_cols: Iterable[str] = (),
) -> pd.DataFrame:
    """Create a per-column overview table (adapted from TP1 afficher_infos)."""
    ignored_set = set(ignored_cols)
    roles: list[str] = []
    for col in df.columns:
        if col == label_col:
            roles.append("label")
        elif col in ignored_set or column_types.get(col) == "ignore":
            roles.append("ignored")
        else:
            roles.append(column_types.get(col, _default_column_type(df[col])))

    overview = pd.DataFrame(
        {
            "column": df.columns,
            "pandas_dtype": df.dtypes.astype(str).values,
            "role": roles,
            "unique_values": df.nunique(dropna=True).values,
            "missing_count": df.isna().sum().values,
            "missing_%": (df.isna().mean() * 100).round(2).values,
        }
    )
    return overview


def compute_five_number_summary(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    """Compute Min, Q1, Median, Q3, Max, Mean, Mode, Skewness, and IQR outlier counts (TP1 calculs)."""
    if not numeric_cols:
        return pd.DataFrame()

    rows = []
    for col in numeric_cols:
        s = pd.to_numeric(df[col], errors="coerce").dropna().astype(float)
        if s.empty:
            rows.append(
                {
                    "column": col,
                    "count": 0,
                    "min": np.nan,
                    "Q1": np.nan,
                    "median": np.nan,
                    "Q3": np.nan,
                    "max": np.nan,
                    "mean": np.nan,
                    "std": np.nan,
                    "mode": np.nan,
                    "skewness": np.nan,
                    "iqr_outliers": 0,
                }
            )
            continue
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        mode_vals = s.mode()
        mode_val = float(mode_vals.iloc[0]) if not mode_vals.empty else np.nan
        skew_val = float(s.skew()) if len(s) >= 3 else 0.0
        rows.append(
            {
                "column": col,
                "count": int(len(s)),
                "min": float(s.min()),
                "Q1": q1,
                "median": float(s.median()),
                "Q3": q3,
                "max": float(s.max()),
                "mean": float(s.mean()),
                "std": float(s.std(ddof=0)),
                "mode": mode_val,
                "skewness": round(skew_val, 3),
                "iqr_outliers": outliers,
            }
        )
    return pd.DataFrame(rows).set_index("column")
