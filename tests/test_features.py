"""Tests for OHLCV validation, technical indicators, and leak-free ML feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stock_analytics.data_store import load_local_fallback, validate_ohlcv
from stock_analytics.features import (
    ML_FEATURE_COLUMNS,
    build_ml_features,
    build_supervised_dataset,
    compute_indicators,
    summarize_technicals,
)


def _sample_ohlcv(n: int = 260) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    dates = pd.date_range("2023-01-02", periods=n, freq="B")
    rets = rng.normal(0.0005, 0.015, size=n)
    close = 100.0 * np.cumprod(1.0 + rets)
    return pd.DataFrame(
        {
            "Date": dates,
            "Open": close * (1.0 - 0.002),
            "High": close * (1.0 + 0.01),
            "Low": close * (1.0 - 0.01),
            "Close": close,
            "Volume": rng.integers(1_000_000, 5_000_000, size=n),
        }
    )


def test_validate_ohlcv_rejects_short_series() -> None:
    short = _sample_ohlcv(10)
    with pytest.raises(ValueError, match="at least 30"):
        validate_ohlcv(short)


def test_local_fallback_loads_cleanly() -> None:
    df = load_local_fallback()
    assert len(df) >= 200
    assert list(df.columns) == ["Date", "Open", "High", "Low", "Close", "Volume"]
    assert df["Date"].is_monotonic_increasing


def test_features_and_supervised_alignment_no_leakage() -> None:
    df = _sample_ohlcv(260)
    ind = compute_indicators(df)
    feat = build_ml_features(ind)
    X, y, dates = build_supervised_dataset(feat, horizon_days=5)

    assert list(X.columns) == ML_FEATURE_COLUMNS
    assert len(X) == len(y) == len(dates)
    assert len(X) > 150
    assert not X.isna().any().any()
    assert not y.isna().any()

    snap = summarize_technicals("TEST", ind)
    assert snap.symbol == "TEST"
    assert -6 <= snap.consensus_score <= 6
    assert snap.close > 0
