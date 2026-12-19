"""Classical forecasting + holdout evaluation, portfolio backtesting, Monte Carlo GBM, and news sentiment."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class ForecastResult:
    """Output container for classical time-series forecasts."""

    dates: list[pd.Timestamp]
    yhat: np.ndarray
    yhat_lower: np.ndarray
    yhat_upper: np.ndarray
    model_used: str
    prophet_model: Any = None
    prophet_forecast: pd.DataFrame | None = None


@dataclass(frozen=True)
class BacktestEvaluation:
    """Holdout evaluation metrics and series for time-series forecasting."""

    holdout_dates: list[pd.Timestamp]
    actual: np.ndarray
    predicted: np.ndarray
    mae: float
    rmse: float
    mape_pct: float
    directional_accuracy_pct: float
    model_used: str


def _holt_double_exponential_forecast(
    y: np.ndarray,
    horizon: int,
    alpha: float = 0.35,
    beta: float = 0.15,
    damping: float = 0.92,
) -> tuple[np.ndarray, np.ndarray]:
    """Damped Holt linear trend smoothing (pure NumPy, zero extra dependencies)."""
    level = float(y[0])
    trend = float(y[1] - y[0]) if len(y) > 1 else 0.0
    fitted = np.empty_like(y, dtype=float)
    fitted[0] = level

    for i in range(1, len(y)):
        prev_level = level
        prev_trend = trend
        level = alpha * float(y[i]) + (1.0 - alpha) * (prev_level + damping * prev_trend)
        trend = beta * (level - prev_level) + (1.0 - beta) * damping * prev_trend
        fitted[i] = prev_level + damping * prev_trend

    forecasts = np.empty(horizon, dtype=float)
    phi_sum = 0.0
    for h in range(1, horizon + 1):
        phi_sum += damping**h
        forecasts[h - 1] = level + phi_sum * trend

    residuals = y - fitted
    return forecasts, residuals


def forecast_time_series(
    dates: pd.Series,
    close_series: pd.Series,
    horizon_days: int,
    ci_level: float = 0.90,
    model_choice: str = "Facebook Prophet (or Ensemble)",
    prophet_cls: Any = None,
) -> ForecastResult:
    """
    Forecast future prices over business days with confidence intervals.

    Supports three distinct branches:
    - Facebook Prophet (falls back to Linear + Exponential Ensemble if unavailable)
    - Holt-Winters / Damped Holt Exponential Smoothing
    - Polynomial Trend Line (degree 2 quadratic fit)
    """
    ds = pd.to_datetime(dates).reset_index(drop=True)
    y = pd.Series(close_series, dtype=float).reset_index(drop=True)
    last_date = ds.iloc[-1]
    future_dates = list(pd.bdate_range(start=last_date + pd.tseries.offsets.BDay(1), periods=horizon_days))

    if prophet_cls is not None and model_choice == "Facebook Prophet (or Ensemble)":
        try:
            df_p = pd.DataFrame({"ds": ds, "y": y})
            m = prophet_cls(
                interval_width=ci_level,
                daily_seasonality=False,
                weekly_seasonality=True,
                yearly_seasonality=True,
            )
            m.fit(df_p)
            future_df = pd.DataFrame({"ds": list(ds) + future_dates})
            fc = m.predict(future_df)
            fc_future = fc[fc["ds"] > last_date].reset_index(drop=True)
            return ForecastResult(
                dates=future_dates,
                yhat=fc_future["yhat"].to_numpy(dtype=float),
                yhat_lower=fc_future["yhat_lower"].to_numpy(dtype=float),
                yhat_upper=fc_future["yhat_upper"].to_numpy(dtype=float),
                model_used="Facebook Prophet",
                prophet_model=m,
                prophet_forecast=fc,
            )
        except Exception:
            pass

    y_vals = y.to_numpy(dtype=float)
    z_score = float(stats.norm.ppf((1.0 + ci_level) / 2.0))
    x_hist = np.arange(len(y_vals), dtype=float)
    x_future = np.arange(len(y_vals), len(y_vals) + horizon_days, dtype=float)

    if model_choice == "Holt-Winters Exponential":
        yhat_vals, residuals = _holt_double_exponential_forecast(y_vals, horizon_days)
        model_used = "Holt-Damped Exponential"
    elif model_choice == "Polynomial Trend Line":
        deg = 2 if len(y_vals) >= 30 else 1
        poly = np.polyfit(x_hist, y_vals, deg=deg)
        yhat_vals = np.polyval(poly, x_future)
        residuals = y_vals - np.polyval(poly, x_hist)
        model_used = f"Polynomial Trend (deg={deg})"
    else:
        poly = np.polyfit(x_hist, y_vals, deg=1)
        trend_future = np.polyval(poly, x_future)
        alpha = 0.30
        exp_smooth = [float(y_vals[0])]
        for val in y_vals[1:]:
            exp_smooth.append(alpha * float(val) + (1.0 - alpha) * exp_smooth[-1])
        last_slope = (trend_future[-1] - trend_future[0]) / max(horizon_days, 1)
        es_future = exp_smooth[-1] + np.arange(1, horizon_days + 1, dtype=float) * last_slope
        yhat_vals = 0.5 * trend_future + 0.5 * es_future
        residuals = y_vals - np.polyval(poly, x_hist)
        model_used = "Trend + Exponential Ensemble"

    res_std = float(np.std(residuals)) if len(residuals) > 1 else max(float(y_vals[-1]) * 0.02, 0.01)
    uncertainty = z_score * res_std * np.sqrt(np.linspace(1.0, 2.5, horizon_days))
    yhat_vals = np.maximum(yhat_vals, 0.01)
    yhat_lower = np.maximum(yhat_vals - uncertainty, 0.01)
    yhat_upper = yhat_vals + uncertainty

    return ForecastResult(
        dates=future_dates,
        yhat=yhat_vals,
        yhat_lower=yhat_lower,
        yhat_upper=yhat_upper,
        model_used=model_used,
    )


def evaluate_classical_backtest(
    dates: pd.Series,
    close_series: pd.Series,
    holdout_days: int = 30,
    ci_level: float = 0.90,
    model_choice: str = "Facebook Prophet (or Ensemble)",
    prophet_cls: Any = None,
) -> BacktestEvaluation | None:
    """Evaluate classical forecasting model on the most recent `holdout_days` trading days."""
    if len(close_series) < holdout_days + 30:
        return None

    train_dates = dates.iloc[:-holdout_days].reset_index(drop=True)
    train_close = close_series.iloc[:-holdout_days].reset_index(drop=True)
    test_dates = list(pd.to_datetime(dates.iloc[-holdout_days:]))
    actual = close_series.iloc[-holdout_days:].to_numpy(dtype=float)

    fc = forecast_time_series(
        dates=train_dates,
        close_series=train_close,
        horizon_days=holdout_days,
        ci_level=ci_level,
        model_choice=model_choice,
        prophet_cls=prophet_cls,
    )
    pred = fc.yhat[:len(actual)]
    err = actual - pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    mape = float(np.mean(np.abs(err) / np.maximum(actual, 1e-6)) * 100.0)

    last_train_price = float(train_close.iloc[-1])
    actual_dirs = np.sign(np.diff(np.concatenate([[last_train_price], actual])))
    pred_dirs = np.sign(np.diff(np.concatenate([[last_train_price], pred])))
    dir_acc = float(np.mean(actual_dirs == pred_dirs) * 100.0)

    return BacktestEvaluation(
        holdout_dates=test_dates,
        actual=actual,
        predicted=pred,
        mae=round(mae, 2),
        rmse=round(rmse, 2),
        mape_pct=round(mape, 2),
        directional_accuracy_pct=round(dir_acc, 1),
        model_used=fc.model_used,
    )


def simulate_portfolio_strategies(
    df: pd.DataFrame,
    initial_cap: float,
    monthly_dca: float,
    rf_rate: float = 0.04,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """
    Simulate Buy & Hold vs Monthly Dollar-Cost Averaging (DCA).

    Triggers DCA on the first available trading day of every new calendar month
    after the starting month, avoiding missed buys when the 1st falls on a weekend/holiday.
    """
    sim_df = df.sort_values("Date").reset_index(drop=True).copy()
    dates = pd.to_datetime(sim_df["Date"])
    closes = sim_df["Close"].to_numpy(dtype=float)

    bh_shares = initial_cap / closes[0]
    sim_df["Buy_Hold_Value"] = closes * bh_shares

    dca_shares = initial_cap / closes[0]
    dca_total_invested = float(initial_cap)
    dca_values = np.empty(len(sim_df), dtype=float)
    dca_contributions = 0

    prev_ym = (dates.iloc[0].year, dates.iloc[0].month)
    for idx in range(len(sim_df)):
        cur_ym = (dates.iloc[idx].year, dates.iloc[idx].month)
        if idx > 0 and cur_ym != prev_ym:
            dca_shares += monthly_dca / closes[idx]
            dca_total_invested += monthly_dca
            dca_contributions += 1
            prev_ym = cur_ym
        dca_values[idx] = dca_shares * closes[idx]

    sim_df["DCA_Value"] = dca_values

    bh_final = float(sim_df["Buy_Hold_Value"].iloc[-1])
    bh_pnl = bh_final - initial_cap
    bh_roi = (bh_pnl / initial_cap) * 100.0 if initial_cap > 0 else 0.0

    dca_final = float(sim_df["DCA_Value"].iloc[-1])
    dca_pnl = dca_final - dca_total_invested
    dca_roi = (dca_pnl / dca_total_invested) * 100.0 if dca_total_invested > 0 else 0.0

    years = max(len(sim_df) / 252.0, 0.01)
    bh_cagr = ((bh_final / initial_cap) ** (1.0 / years) - 1.0) * 100.0 if initial_cap > 0 else 0.0
    dca_cagr = ((dca_final / dca_total_invested) ** (1.0 / years) - 1.0) * 100.0 if dca_total_invested > 0 else 0.0

    bh_dr = sim_df["Buy_Hold_Value"].pct_change().dropna()
    bh_sharpe = (
        float((bh_dr.mean() * 252.0 - rf_rate) / (bh_dr.std() * np.sqrt(252.0)))
        if len(bh_dr) > 1 and bh_dr.std() > 0
        else 0.0
    )
    dca_dr = sim_df["DCA_Value"].pct_change().dropna()
    dca_sharpe = (
        float((dca_dr.mean() * 252.0 - rf_rate) / (dca_dr.std() * np.sqrt(252.0)))
        if len(dca_dr) > 1 and dca_dr.std() > 0
        else 0.0
    )

    bh_runmax = sim_df["Buy_Hold_Value"].cummax()
    sim_df["Buy_Hold_Drawdown"] = (sim_df["Buy_Hold_Value"] - bh_runmax) / bh_runmax * 100.0
    dca_runmax = sim_df["DCA_Value"].cummax()
    sim_df["DCA_Drawdown"] = (sim_df["DCA_Value"] - dca_runmax) / dca_runmax * 100.0

    metrics = {
        "bh_final": bh_final,
        "bh_pnl": bh_pnl,
        "bh_roi": bh_roi,
        "bh_cagr": bh_cagr,
        "bh_sharpe": bh_sharpe,
        "bh_max_dd": float(sim_df["Buy_Hold_Drawdown"].min()),
        "dca_final": dca_final,
        "dca_total_invested": dca_total_invested,
        "dca_pnl": dca_pnl,
        "dca_roi": dca_roi,
        "dca_cagr": dca_cagr,
        "dca_sharpe": dca_sharpe,
        "dca_max_dd": float(sim_df["DCA_Drawdown"].min()),
        "dca_contributions": float(dca_contributions),
    }
    return sim_df, metrics


def simulate_monte_carlo_gbm(
    curr_price: float,
    daily_returns: pd.Series,
    last_date: pd.Timestamp,
    num_sims: int = 200,
    sim_horizon: int = 90,
    seed: int | None = 42,
) -> tuple[list[pd.Timestamp], np.ndarray]:
    """Simulate future Geometric Brownian Motion trajectories over business days."""
    ret = daily_returns.dropna()
    mu = float(ret.mean()) if len(ret) > 0 else 0.0
    sigma = float(ret.std()) if len(ret) > 1 else 0.01

    rng = np.random.default_rng(seed)
    sim_matrix = np.zeros((sim_horizon, num_sims), dtype=float)
    sim_matrix[0, :] = curr_price
    drift = mu - 0.5 * (sigma**2)
    for t in range(1, sim_horizon):
        eps = rng.normal(0.0, 1.0, size=num_sims)
        sim_matrix[t, :] = sim_matrix[t - 1, :] * np.exp(drift + sigma * eps)

    mc_dates = list(pd.bdate_range(start=pd.to_datetime(last_date), periods=sim_horizon))
    return mc_dates, sim_matrix


def parse_yfinance_news_item(article: dict[str, Any]) -> dict[str, str]:
    """Safely parse both legacy top-level and newer nested `content` yfinance news schemas."""
    content = article.get("content") if isinstance(article.get("content"), dict) else article

    title = str(content.get("title") or article.get("title") or "Untitled Article")

    link = "#"
    for candidate in (
        article.get("link"),
        (content.get("canonicalUrl") or {}).get("url") if isinstance(content.get("canonicalUrl"), dict) else None,
        (content.get("clickThroughUrl") or {}).get("url") if isinstance(content.get("clickThroughUrl"), dict) else None,
    ):
        if candidate:
            link = str(candidate)
            break

    publisher = "Unknown"
    if isinstance(content.get("provider"), dict) and content["provider"].get("displayName"):
        publisher = str(content["provider"]["displayName"])
    elif article.get("publisher"):
        publisher = str(article["publisher"])

    date_str = "N/A"
    pub_ts = article.get("providerPublishTime")
    pub_iso = content.get("pubDate") or content.get("displayTime")
    if isinstance(pub_ts, (int, float)) and pub_ts > 0:
        date_str = datetime.fromtimestamp(pub_ts).strftime("%b %d, %Y %H:%M")
    elif isinstance(pub_iso, str) and pub_iso:
        try:
            date_str = pd.to_datetime(pub_iso).strftime("%b %d, %Y %H:%M")
        except Exception:
            date_str = pub_iso

    return {"title": title, "link": link, "publisher": publisher, "date_str": date_str}


POSITIVE_WORDS = {
    "beat", "beats", "surge", "surges", "gain", "gains", "profit", "profits",
    "growth", "strong", "bull", "bullish", "buy", "upgrade", "upgraded", "record",
    "rise", "rises", "rally", "positive", "outperform", "exceeded", "exceeds",
    "above", "breakthrough", "innovation", "launch", "expand", "expands",
    "increase", "increases", "dividend", "raised", "tops", "recovery", "rebound",
}
NEGATIVE_WORDS = {
    "miss", "misses", "fall", "falls", "decline", "declines", "loss", "losses",
    "weak", "bear", "bearish", "sell", "downgrade", "downgraded", "low", "drop",
    "drops", "crash", "negative", "underperform", "below", "warning", "layoff",
    "layoffs", "cut", "cuts", "concern", "concerns", "risk", "risks", "lawsuit",
    "investigation", "fine", "penalty", "shortage", "recall", "default", "debt",
}
NEGATION_WORDS = {"not", "no", "never", "neither", "without", "unlikely", "barely"}


def score_news_sentiment(text: str) -> tuple[str, int, str]:
    """Score headline sentiment with punctuation stripping and simple negation flipping."""
    tokens = [tok.strip(".,!?:;\"'()[]{}$%-") for tok in text.lower().split()]
    score = 0
    for idx, tok in enumerate(tokens):
        if not tok:
            continue
        negated = idx > 0 and tokens[idx - 1] in NEGATION_WORDS
        if tok in POSITIVE_WORDS:
            score += -1 if negated else 1
        elif tok in NEGATIVE_WORDS:
            score += 1 if negated else -1

    if score > 0:
        return "🟢 Positive", score, "#10B981"
    if score < 0:
        return "🔴 Negative", score, "#EF4444"
    return "⚪ Neutral", 0, "#94A3B8"
