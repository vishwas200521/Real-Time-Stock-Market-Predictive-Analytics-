"""Leak-free technical indicator calculation and ML feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from stock_analytics.schemas import TechnicalSnapshot

ML_FEATURE_COLUMNS = [
    "ret_1d",
    "ret_3d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "vol_10d",
    "vol_20d",
    "price_to_ma20",
    "price_to_ma50",
    "ma20_to_ma50",
    "rsi_14",
    "macd_hist",
    "bb_position",
    "atr_pct",
    "volume_ratio_20d",
    "hl_spread_pct",
    "day_of_week",
]


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute technical indicators and risk columns strictly using past/current values."""
    out = df.copy().sort_values("Date").reset_index(drop=True)
    close = out["Close"]
    high = out["High"]
    low = out["Low"]
    volume = out["Volume"]

    out["MA20"] = close.rolling(20).mean()
    out["MA50"] = close.rolling(50).mean()
    out["MA200"] = close.rolling(200).mean()
    out["EMA12"] = close.ewm(span=12, adjust=False).mean()
    out["EMA26"] = close.ewm(span=26, adjust=False).mean()

    bb_std = close.rolling(20).std()
    out["BB_Mid"] = out["MA20"]
    out["BB_Upper"] = out["BB_Mid"] + 2.0 * bb_std
    out["BB_Lower"] = out["BB_Mid"] - 2.0 * bb_std

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    rs = gain.rolling(14).mean() / loss.rolling(14).mean().replace(0.0, np.nan)
    out["RSI"] = 100.0 - (100.0 / (1.0 + rs))

    out["MACD"] = out["EMA12"] - out["EMA26"]
    out["MACD_Signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_Hist"] = out["MACD"] - out["MACD_Signal"]

    out["Daily_Return"] = close.pct_change()
    out["Volatility"] = out["Daily_Return"].rolling(20).std() * np.sqrt(252) * 100.0

    running_max = close.cummax()
    out["Drawdown"] = (close - running_max) / running_max * 100.0
    out["Cumulative_Return"] = (close / close.iloc[0] - 1.0) * 100.0

    low14 = low.rolling(14).min()
    high14 = high.rolling(14).max()
    span14 = (high14 - low14).replace(0.0, np.nan)
    out["Stoch_K"] = 100.0 * ((close - low14) / span14)
    out["Stoch_D"] = out["Stoch_K"].rolling(3).mean()
    out["Williams_R"] = -100.0 * ((high14 - close) / span14)

    tr = pd.concat(
        [high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    out["ATR"] = tr.rolling(14).mean()

    direction = np.sign(close.diff()).fillna(0.0)
    out["OBV"] = (direction * volume).cumsum()

    rf_daily = 0.04 / 252.0
    roll_mean = out["Daily_Return"].rolling(90).mean()
    roll_std = out["Daily_Return"].rolling(90).std().replace(0.0, np.nan)
    out["Rolling_Sharpe"] = (roll_mean - rf_daily) / roll_std * np.sqrt(252)

    return out


def build_ml_features(df_with_indicators: pd.DataFrame) -> pd.DataFrame:
    """Create stationary, scale-invariant tabular features suitable for tree & linear models."""
    out = df_with_indicators.copy()
    close = out["Close"]

    for lag in (1, 3, 5, 10, 20):
        out[f"ret_{lag}d"] = close.pct_change(lag)

    out["vol_10d"] = out["Daily_Return"].rolling(10).std() * np.sqrt(252)
    out["vol_20d"] = out["Daily_Return"].rolling(20).std() * np.sqrt(252)
    out["price_to_ma20"] = close / out["MA20"].replace(0.0, np.nan) - 1.0
    out["price_to_ma50"] = close / out["MA50"].replace(0.0, np.nan) - 1.0
    out["ma20_to_ma50"] = out["MA20"] / out["MA50"].replace(0.0, np.nan) - 1.0
    out["rsi_14"] = out["RSI"]
    out["macd_hist"] = out["MACD_Hist"] / close.replace(0.0, np.nan)

    bb_width = (out["BB_Upper"] - out["BB_Lower"]).replace(0.0, np.nan)
    out["bb_position"] = (close - out["BB_Lower"]) / bb_width
    out["atr_pct"] = out["ATR"] / close.replace(0.0, np.nan)
    vol_ma20 = out["Volume"].rolling(20).mean().replace(0.0, np.nan)
    out["volume_ratio_20d"] = (out["Volume"] / vol_ma20).fillna(1.0)
    out["hl_spread_pct"] = (out["High"] - out["Low"]) / close.replace(0.0, np.nan)
    out["day_of_week"] = pd.to_datetime(out["Date"]).dt.dayofweek.astype(float)

    return out


def build_supervised_dataset(
    df_features: pd.DataFrame,
    horizon_days: int = 1,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Build supervised (X, y_forward_return, dates) predicting log-return over `horizon_days`.

    Uses `close.shift(-horizon_days) / close - 1` so features at time t only predict t + h.
    """
    work = df_features.copy()
    work["target_return"] = work["Close"].shift(-horizon_days) / work["Close"] - 1.0
    valid = work.dropna(subset=[*ML_FEATURE_COLUMNS, "target_return"]).reset_index(drop=True)
    return valid[ML_FEATURE_COLUMNS], valid["target_return"], valid["Date"]


def summarize_technicals(symbol: str, df_with_indicators: pd.DataFrame) -> TechnicalSnapshot:
    """Compute latest technical snapshot and consensus score (-6..+6)."""
    latest = df_with_indicators.iloc[-1]
    score = 0

    rsi_val = float(latest["RSI"]) if pd.notna(latest["RSI"]) else None
    if rsi_val is not None:
        score += 1 if rsi_val < 30 else (-1 if rsi_val > 70 else 0)

    if pd.notna(latest["MACD"]) and pd.notna(latest["MACD_Signal"]):
        score += 1 if latest["MACD"] > latest["MACD_Signal"] else -1

    if pd.notna(latest["MA20"]) and pd.notna(latest["MA50"]):
        score += 1 if latest["MA20"] > latest["MA50"] else -1

    if pd.notna(latest["BB_Upper"]) and pd.notna(latest["BB_Lower"]):
        if latest["Close"] < latest["BB_Lower"]:
            score += 1
        elif latest["Close"] > latest["BB_Upper"]:
            score -= 1

    if pd.notna(latest["Williams_R"]):
        if latest["Williams_R"] < -80:
            score += 1
        elif latest["Williams_R"] > -20:
            score -= 1

    if len(df_with_indicators) >= 11 and pd.notna(latest["OBV"]):
        obv_prev = df_with_indicators["OBV"].iloc[-11]
        score += 1 if latest["OBV"] > obv_prev else -1

    if score >= 3:
        signal = "Strong Buy"
    elif score >= 1:
        signal = "Buy"
    elif score <= -3:
        signal = "Strong Sell"
    elif score <= -1:
        signal = "Sell"
    else:
        signal = "Neutral"

    def _opt(val: object) -> float | None:
        return round(float(val), 4) if pd.notna(val) else None

    return TechnicalSnapshot(
        symbol=symbol.upper(),
        as_of_date=pd.to_datetime(latest["Date"]).strftime("%Y-%m-%d"),
        close=round(float(latest["Close"]), 2),
        daily_return_pct=round(float(latest["Daily_Return"] or 0.0) * 100.0, 2),
        ma20=_opt(latest["MA20"]),
        ma50=_opt(latest["MA50"]),
        ma200=_opt(latest["MA200"]),
        rsi_14=_opt(latest["RSI"]),
        macd=_opt(latest["MACD"]),
        macd_signal=_opt(latest["MACD_Signal"]),
        atr_14=_opt(latest["ATR"]),
        annualized_volatility_pct=_opt(latest["Volatility"]),
        sharpe_90d=_opt(latest["Rolling_Sharpe"]),
        max_drawdown_pct=_opt(latest["Drawdown"]),
        consensus_score=score,
        consensus_signal=signal,
    )
