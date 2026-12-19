"""Tests for walk-forward ML benchmarking, TreeSHAP drivers, drift detection, and SQLite registry."""

from __future__ import annotations

from pathlib import Path

from stock_analytics.data_store import load_local_fallback
from stock_analytics.modeling import (
    compute_drift_report,
    load_experiments,
    run_ml_forecast,
)


def test_walk_forward_forecast_shap_and_registry(tmp_path: Path) -> None:
    raw_df = load_local_fallback().tail(450).reset_index(drop=True)
    exp_db = tmp_path / "experiments.db"

    res = run_ml_forecast(
        symbol="AAPL",
        raw_df=raw_df,
        horizon_days=10,
        confidence_level=0.90,
        db_path=exp_db,
    )

    assert res.symbol == "AAPL"
    assert len(res.forecasts) == 10
    assert len(res.benchmarks) == 3
    assert res.best_model in {b.model_name for b in res.benchmarks}
    assert len(res.top_shap_drivers) == 8
    assert all(p.lower_bound <= p.predicted_price <= p.upper_bound for p in res.forecasts)

    runs = load_experiments(limit=5, db_path=exp_db)
    assert len(runs) == 1
    assert runs.iloc[0]["run_id"] == res.experiment_run_id


def test_drift_report_runs_on_local_data() -> None:
    raw_df = load_local_fallback().tail(450).reset_index(drop=True)
    report = compute_drift_report("AAPL", raw_df, recent_window=60)

    assert report.total_features_checked >= 15
    assert 0.0 <= report.drift_share <= 1.0
    assert report.status in {"healthy", "warning", "retrain_recommended"}
