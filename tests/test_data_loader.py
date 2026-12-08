"""Unit tests for src/data_loader.py using synthetic in-memory datasets."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from src.data_loader import (
    compute_five_number_summary,
    load_arff_bytes,
    load_csv_bytes,
    load_excel_bytes,
    load_uploaded_file,
    suggest_id_columns,
)


def test_load_csv_auto_separator_and_missing_tokens():
    csv_text = "id;x1;x2;cat\n1;10.5;?;a\n2;20.0;3.5;NA\n3;30.0;4.0;b\n"
    loaded = load_csv_bytes(csv_text.encode("utf-8"), "sample.csv", separator="auto")
    assert loaded.detected_separator == ";"
    assert loaded.df.shape == (3, 4)
    assert pd.isna(loaded.df.loc[0, "x2"])
    assert pd.isna(loaded.df.loc[1, "cat"])
    assert pd.api.types.is_numeric_dtype(loaded.df["x1"])
    assert pd.api.types.is_numeric_dtype(loaded.df["x2"])


def test_load_csv_no_header_and_comma_decimal():
    csv_text = "1,5;2,5;yes\n3,0;4,0;no\n"
    loaded = load_csv_bytes(
        csv_text.encode("utf-8"),
        "no_hdr.csv",
        separator=";",
        has_header=False,
        decimal=",",
    )
    assert list(loaded.df.columns) == ["col_0", "col_1", "col_2"]
    assert np.isclose(loaded.df.loc[0, "col_0"], 1.5)


def test_load_arff_bytes_decodes_strings_and_missing():
    arff_text = (
        "@relation test_rel\n"
        "@attribute num1 numeric\n"
        "@attribute cat1 {alpha, beta}\n"
        "@attribute cls {c1, c2}\n"
        "@data\n"
        "1.2, alpha, c1\n"
        "?, beta, c2\n"
        "3.4, ?, c1\n"
    )
    loaded = load_arff_bytes(arff_text.encode("utf-8"), "synthetic.arff")
    assert loaded.df.shape == (3, 3)
    assert pd.isna(loaded.df.loc[1, "num1"])
    assert pd.isna(loaded.df.loc[2, "cat1"])
    assert loaded.df.loc[0, "cat1"] == "alpha"


def test_load_excel_bytes():
    df_in = pd.DataFrame({"a": [1.0, 2.0, np.nan], "b": ["x", "y", "z"]})
    buf = io.BytesIO()
    df_in.to_excel(buf, index=False)
    loaded = load_excel_bytes(buf.getvalue(), "test.xlsx")
    assert loaded.df.shape == (3, 2)
    assert pd.isna(loaded.df.loc[2, "a"])


def test_suggest_id_columns_and_five_number_summary():
    df = pd.DataFrame(
        {
            "patient_id": [101, 102, 103, 104, 105],
            "measurement": [1.123, 2.456, 3.789, 4.012, 100.5],
            "group": ["a", "a", "b", "b", "a"],
        }
    )
    ids = suggest_id_columns(df)
    assert "patient_id" in ids
    assert "measurement" not in ids

    summary = compute_five_number_summary(df, ["measurement"])
    assert summary.loc["measurement", "min"] == pytest.approx(1.123)
    assert summary.loc["measurement", "max"] == pytest.approx(100.5)
    assert summary.loc["measurement", "iqr_outliers"] == 1


def test_invalid_upload_raises_clear_error():
    with pytest.raises(ValueError, match="empty"):
        load_uploaded_file(b"", "empty.csv")
    with pytest.raises(ValueError, match="Unsupported"):
        load_uploaded_file(b"abc", "bad.json")
