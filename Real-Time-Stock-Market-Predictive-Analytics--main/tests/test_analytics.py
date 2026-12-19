"""Unit tests for classical forecasting, holdout backtesting, DCA schedule, Monte Carlo, and news sentiment."""

from __future__ import annotations

import numpy as np
import pandas as pd

from stock_analytics.analytics import (
    evaluate_classical_backtest,
    forecast_time_series,
    parse_yfinance_news_item,
    score_news_sentiment,
    simulate_monte_carlo_gbm,
    simulate_portfolio_strategies,
)


def _sample_business_df(n: int = 120) -> pd.DataFrame:
    dates = pd.bdate_range("2023-01-02", periods=n)  # 2023-01-01 was Sunday -> starts Jan 2
    trend = np.linspace(100.0, 140.0, n)
    wave = 2.0 * np.sin(np.arange(n) / 5.0)
    close = trend + wave
    return pd.DataFrame({"Date": dates, "Close": close})


def test_forecast_branches_are_distinct_and_use_business_days() -> None:
    df = _sample_business_df(120)
    fc_holt = forecast_time_series(
        df["Date"], df["Close"], horizon_days=14, model_choice="Holt-Winters Exponential"
    )
    fc_poly = forecast_time_series(
        df["Date"], df["Close"], horizon_days=14, model_choice="Polynomial Trend Line"
    )
    fc_ens = forecast_time_series(
        df["Date"], df["Close"], horizon_days=14, model_choice="Facebook Prophet (or Ensemble)"
    )

    assert fc_holt.model_used == "Holt-Damped Exponential"
    assert fc_poly.model_used.startswith("Polynomial Trend")
    assert fc_ens.model_used == "Trend + Exponential Ensemble"

    assert not np.allclose(fc_holt.yhat, fc_poly.yhat)
    assert not np.allclose(fc_holt.yhat, fc_ens.yhat)
    assert all(d.dayofweek < 5 for d in fc_holt.dates)
    assert np.all(fc_holt.yhat_lower <= fc_holt.yhat)
    assert np.all(fc_holt.yhat <= fc_holt.yhat_upper)


def test_evaluate_classical_backtest_metrics() -> None:
    df = _sample_business_df(140)
    bt = evaluate_classical_backtest(
        df["Date"], df["Close"], holdout_days=20, model_choice="Holt-Winters Exponential"
    )
    assert bt is not None
    assert len(bt.actual) == len(bt.predicted) == 20
    assert bt.rmse >= bt.mae >= 0.0
    assert bt.mape_pct >= 0.0
    assert 0.0 <= bt.directional_accuracy_pct <= 100.0


def test_dca_never_skips_months_on_weekend_month_starts() -> None:
    # 2023-04-01 (Sat), 2023-07-01 (Sat), 2023-10-01 (Sun) are all weekends
    dates = pd.bdate_range("2023-01-02", "2023-12-29")
    df = pd.DataFrame({"Date": dates, "Close": np.full(len(dates), 100.0)})

    sim_df, metrics = simulate_portfolio_strategies(df, initial_cap=1000.0, monthly_dca=200.0)
    # 12 months total -> Jan initial + 11 subsequent monthly contributions
    assert metrics["dca_contributions"] == 11.0
    assert metrics["dca_total_invested"] == 1000.0 + 11 * 200.0
    assert sim_df["DCA_Value"].iloc[-1] == 3200.0
    assert metrics["bh_final"] == 1000.0


def test_monte_carlo_gbm_business_days_and_seed_reproducibility() -> None:
    df = _sample_business_df(100)
    rets = df["Close"].pct_change().dropna()
    dates1, mat1 = simulate_monte_carlo_gbm(140.0, rets, df["Date"].iloc[-1], num_sims=50, sim_horizon=30, seed=42)
    dates2, mat2 = simulate_monte_carlo_gbm(140.0, rets, df["Date"].iloc[-1], num_sims=50, sim_horizon=30, seed=42)

    assert mat1.shape == (30, 50)
    assert np.allclose(mat1, mat2)
    assert all(d.dayofweek < 5 for d in dates1)


def test_parse_yfinance_news_item_supports_legacy_and_nested_schemas() -> None:
    legacy = {
        "title": "Apple beats earnings",
        "link": "https://example.com/1",
        "publisher": "Reuters",
        "providerPublishTime": 1700000000,
    }
    nested = {
        "content": {
            "title": "NVDA growth surges",
            "canonicalUrl": {"url": "https://example.com/2"},
            "provider": {"displayName": "Bloomberg"},
            "pubDate": "2026-01-15T14:30:00Z",
        }
    }
    p_leg = parse_yfinance_news_item(legacy)
    p_nes = parse_yfinance_news_item(nested)

    assert p_leg["title"] == "Apple beats earnings"
    assert p_leg["publisher"] == "Reuters"
    assert p_nes["title"] == "NVDA growth surges"
    assert p_nes["link"] == "https://example.com/2"
    assert p_nes["publisher"] == "Bloomberg"
    assert "2026" in p_nes["date_str"]


def test_score_news_sentiment_handles_punctuation_and_negation() -> None:
    lbl_pos, s_pos, _ = score_news_sentiment("Company beats profit estimates!")
    lbl_neg, s_neg, _ = score_news_sentiment("Company did not beat estimates.")

    assert "Positive" in lbl_pos and s_pos > 0
    assert "Negative" in lbl_neg and s_neg < 0
