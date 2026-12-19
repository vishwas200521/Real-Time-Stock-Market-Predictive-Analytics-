"""Walk-forward ML benchmarking, XGBoost forecasting, TreeSHAP explainability, drift & experiment tracking."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from stock_analytics.data_store import ARTIFACTS_DIR
from stock_analytics.features import (
    ML_FEATURE_COLUMNS,
    build_ml_features,
    build_supervised_dataset,
    compute_indicators,
)
from stock_analytics.schemas import (
    DriftReport,
    FeatureDriftStat,
    FoldMetric,
    ForecastPoint,
    ForecastResponse,
    ModelBenchmark,
    ShapDriver,
)

EXPERIMENTS_DB = ARTIFACTS_DIR / "experiments.db"


class PersistenceReturnBaseline(BaseEstimator, RegressorMixin):
    """Predicts zero forward return (random-walk persistence price baseline)."""

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "PersistenceReturnBaseline":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.zeros(len(X), dtype=float)


def _make_candidates() -> dict[str, object]:
    return {
        "Naive_Persistence": PersistenceReturnBaseline(),
        "Ridge_Linear": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=10.0)),
            ]
        ),
        "XGBoost_Regressor": xgb.XGBRegressor(
            n_estimators=120,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=42,
            n_jobs=2,
        ),
    }


def _ensure_experiments_db(db_path: Path = EXPERIMENTS_DB) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS experiment_runs (
                run_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                symbol TEXT NOT NULL,
                horizon_days INTEGER NOT NULL,
                best_model TEXT NOT NULL,
                best_rmse REAL NOT NULL,
                best_mae REAL NOT NULL,
                best_directional_acc_pct REAL NOT NULL,
                benchmarks_json TEXT NOT NULL
            )
            """
        )
        conn.commit()


def log_experiment(
    symbol: str,
    horizon_days: int,
    best_model: str,
    benchmarks: list[ModelBenchmark],
    db_path: Path = EXPERIMENTS_DB,
) -> str:
    """Persist walk-forward benchmark results to SQLite experiment registry."""
    _ensure_experiments_db(db_path)
    run_id = uuid.uuid4().hex[:12]
    best = next((b for b in benchmarks if b.model_name == best_model), benchmarks[0])
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO experiment_runs (
                run_id, created_at, symbol, horizon_days, best_model,
                best_rmse, best_mae, best_directional_acc_pct, benchmarks_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                datetime.now(timezone.utc).isoformat(),
                symbol.upper(),
                int(horizon_days),
                best_model,
                best.mean_rmse,
                best.mean_mae,
                best.mean_directional_accuracy_pct,
                json.dumps([b.model_dump() for b in benchmarks]),
            ),
        )
        conn.commit()
    return run_id


def load_experiments(limit: int = 20, db_path: Path = EXPERIMENTS_DB) -> pd.DataFrame:
    """Load recent experiment runs from SQLite."""
    if not db_path.exists():
        return pd.DataFrame()
    _ensure_experiments_db(db_path)
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT run_id, created_at, symbol, horizon_days, best_model,
                   best_rmse, best_mae, best_directional_acc_pct
            FROM experiment_runs
            ORDER BY created_at DESC
            LIMIT ?
            """,
            conn,
            params=(limit,),
        )


def evaluate_walk_forward(
    df_features: pd.DataFrame,
    horizon_days: int = 5,
    n_splits: int = 5,
) -> tuple[list[ModelBenchmark], np.ndarray]:
    """
    Evaluate candidate models using leak-free walk-forward TimeSeriesSplit.

    Returns:
        Tuple of (sorted ModelBenchmark list, out-of-sample XGBoost return residuals).
    """
    X, y, dates = build_supervised_dataset(df_features, horizon_days=horizon_days)
    close_aligned = df_features.loc[
        df_features["Date"].isin(dates), "Close"
    ].reset_index(drop=True)

    actual_splits = min(n_splits, max(2, len(X) // 40))
    tscv = TimeSeriesSplit(n_splits=actual_splits)
    candidates = _make_candidates()

    fold_records: dict[str, list[FoldMetric]] = {name: [] for name in candidates}
    xgb_residuals: list[float] = []

    for fold_idx, (train_idx, test_idx) in enumerate(tscv.split(X), start=1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        p_base = close_aligned.iloc[test_idx].values
        p_actual = p_base * (1.0 + y_test.values)

        train_end_str = pd.to_datetime(dates.iloc[train_idx[-1]]).strftime("%Y-%m-%d")
        test_start_str = pd.to_datetime(dates.iloc[test_idx[0]]).strftime("%Y-%m-%d")
        test_end_str = pd.to_datetime(dates.iloc[test_idx[-1]]).strftime("%Y-%m-%d")

        for name, model in candidates.items():
            model.fit(X_train, y_train)
            pred_ret = np.asarray(model.predict(X_test), dtype=float)
            pred_price = p_base * (1.0 + pred_ret)

            rmse = float(root_mean_squared_error(p_actual, pred_price))
            mae = float(mean_absolute_error(p_actual, pred_price))
            mape = float(np.mean(np.abs((p_actual - pred_price) / np.maximum(p_actual, 1e-6))) * 100.0)
            dir_acc = float(
                np.mean(np.sign(pred_ret) == np.sign(y_test.values)) * 100.0
            )

            fold_records[name].append(
                FoldMetric(
                    fold=fold_idx,
                    train_end_date=train_end_str,
                    test_start_date=test_start_str,
                    test_end_date=test_end_str,
                    rmse=round(rmse, 4),
                    mae=round(mae, 4),
                    mape_pct=round(mape, 4),
                    directional_accuracy_pct=round(dir_acc, 2),
                )
            )
            if name == "XGBoost_Regressor":
                xgb_residuals.extend((y_test.values - pred_ret).tolist())

    benchmarks: list[ModelBenchmark] = []
    for name, folds in fold_records.items():
        benchmarks.append(
            ModelBenchmark(
                model_name=name,
                mean_rmse=round(float(np.mean([f.rmse for f in folds])), 4),
                mean_mae=round(float(np.mean([f.mae for f in folds])), 4),
                mean_mape_pct=round(float(np.mean([f.mape_pct for f in folds])), 4),
                mean_directional_accuracy_pct=round(
                    float(np.mean([f.directional_accuracy_pct for f in folds])), 2
                ),
                folds=folds,
            )
        )

    benchmarks.sort(key=lambda b: b.mean_rmse)
    return benchmarks, np.asarray(xgb_residuals, dtype=float)


def compute_treeshap_drivers(
    xgb_model: xgb.XGBRegressor,
    X_background: pd.DataFrame,
    X_latest: pd.DataFrame,
    top_k: int = 8,
) -> tuple[list[ShapDriver], dict[str, float]]:
    """Compute exact native TreeSHAP values using XGBoost's pred_contribs=True."""
    booster = xgb_model.get_booster()
    d_latest = xgb.DMatrix(X_latest[ML_FEATURE_COLUMNS], feature_names=ML_FEATURE_COLUMNS)
    contribs_latest = booster.predict(d_latest, pred_contribs=True)[0, :-1]

    d_bg = xgb.DMatrix(X_background[ML_FEATURE_COLUMNS].tail(250), feature_names=ML_FEATURE_COLUMNS)
    contribs_bg = booster.predict(d_bg, pred_contribs=True)[:, :-1]
    global_imp = {
        feat: round(float(val), 6)
        for feat, val in sorted(
            zip(ML_FEATURE_COLUMNS, np.mean(np.abs(contribs_bg), axis=0)),
            key=lambda kv: kv[1],
            reverse=True,
        )
    }

    drivers: list[ShapDriver] = []
    latest_vals = X_latest.iloc[0]
    ranked = sorted(
        zip(ML_FEATURE_COLUMNS, contribs_latest),
        key=lambda kv: abs(kv[1]),
        reverse=True,
    )
    for feat, impact in ranked[:top_k]:
        drivers.append(
            ShapDriver(
                feature=feat,
                feature_value=round(float(latest_vals[feat]), 4),
                shap_impact=round(float(impact), 6),
                direction="bullish" if impact >= 0 else "bearish",
            )
        )
    return drivers, global_imp


def run_ml_forecast(
    symbol: str,
    raw_df: pd.DataFrame,
    horizon_days: int = 14,
    confidence_level: float = 0.90,
    db_path: Path = EXPERIMENTS_DB,
) -> ForecastResponse:
    """
    Run walk-forward benchmark, train final XGBoost + TreeSHAP, and forecast future path.
    """
    df_ind = compute_indicators(raw_df)
    df_feat = build_ml_features(df_ind)

    eval_horizon = min(horizon_days, 20)
    benchmarks, oos_residuals = evaluate_walk_forward(df_feat, horizon_days=eval_horizon)
    best_model_name = benchmarks[0].model_name

    # Train final XGBoost model on full valid supervised window for explainability & prediction
    X_full, y_full, _ = build_supervised_dataset(df_feat, horizon_days=eval_horizon)
    final_xgb = _make_candidates()["XGBoost_Regressor"]
    final_xgb.fit(X_full, y_full)

    latest_valid = df_feat.dropna(subset=ML_FEATURE_COLUMNS).tail(1)
    X_latest = latest_valid[ML_FEATURE_COLUMNS]
    drivers, global_imp = compute_treeshap_drivers(final_xgb, X_full, X_latest)

    # Fit winning model for expected return over horizon
    winning_estimator = _make_candidates()[best_model_name]
    winning_estimator.fit(X_full, y_full)
    pred_eval_ret = float(winning_estimator.predict(X_latest)[0])

    # Scale return smoothly across requested horizon_days relative to eval_horizon
    daily_drift_ret = (1.0 + np.clip(pred_eval_ret, -0.35, 0.35)) ** (1.0 / max(eval_horizon, 1)) - 1.0
    resid_std = float(np.std(oos_residuals)) if len(oos_residuals) > 5 else 0.02
    z_score = float(stats.norm.ppf((1.0 + confidence_level) / 2.0))

    current_price = float(df_ind["Close"].iloc[-1])
    last_date = pd.to_datetime(df_ind["Date"].iloc[-1])

    forecasts: list[ForecastPoint] = []
    for step in range(1, horizon_days + 1):
        cum_ret = (1.0 + daily_drift_ret) ** step - 1.0
        pred_price = current_price * (1.0 + cum_ret)
        band = current_price * z_score * resid_std * np.sqrt(step / max(eval_horizon, 1))
        forecasts.append(
            ForecastPoint(
                step_day=step,
                date=(last_date + timedelta(days=step)).strftime("%Y-%m-%d"),
                predicted_price=round(pred_price, 2),
                lower_bound=round(max(0.01, pred_price - band), 2),
                upper_bound=round(pred_price + band, 2),
            )
        )

    target_price = forecasts[-1].predicted_price
    expected_ret_pct = round((target_price / current_price - 1.0) * 100.0, 2)
    run_id = log_experiment(symbol, horizon_days, best_model_name, benchmarks, db_path=db_path)

    return ForecastResponse(
        symbol=symbol.upper(),
        horizon_days=horizon_days,
        confidence_level=confidence_level,
        current_price=round(current_price, 2),
        best_model=best_model_name,
        predicted_target_price=target_price,
        expected_return_pct=expected_ret_pct,
        forecasts=forecasts,
        benchmarks=benchmarks,
        top_shap_drivers=drivers,
        global_feature_importance=global_imp,
        experiment_run_id=run_id,
    )


def compute_drift_report(
    symbol: str,
    raw_df: pd.DataFrame,
    recent_window: int = 60,
    alpha: float = 0.01,
) -> DriftReport:
    """Detect covariate drift between historical baseline and recent window using KS test."""
    df_feat = build_ml_features(compute_indicators(raw_df)).dropna(subset=ML_FEATURE_COLUMNS)
    if len(df_feat) <= recent_window + 30:
        recent_window = max(15, len(df_feat) // 4)

    baseline = df_feat.iloc[:-recent_window]
    recent = df_feat.iloc[-recent_window:]
    as_of_date = pd.to_datetime(df_feat["Date"].iloc[-1]).strftime("%Y-%m-%d")

    feature_stats: list[FeatureDriftStat] = []
    for col in ML_FEATURE_COLUMNS:
        if col == "day_of_week":
            continue
        b_vals = baseline[col].dropna().values
        r_vals = recent[col].dropna().values
        ks_res = stats.ks_2samp(b_vals, r_vals)
        drifted = bool(ks_res.pvalue < alpha)
        feature_stats.append(
            FeatureDriftStat(
                feature=col,
                baseline_mean=round(float(np.mean(b_vals)), 5),
                recent_mean=round(float(np.mean(r_vals)), 5),
                ks_statistic=round(float(ks_res.statistic), 4),
                p_value=round(float(ks_res.pvalue), 6),
                drifted=drifted,
            )
        )

    drifted_count = sum(1 for f in feature_stats if f.drifted)
    total = len(feature_stats)
    drift_share = round(drifted_count / max(total, 1), 3)

    if drift_share >= 0.40:
        status = "retrain_recommended"
    elif drift_share >= 0.20:
        status = "warning"
    else:
        status = "healthy"

    return DriftReport(
        symbol=symbol.upper(),
        as_of_date=as_of_date,
        baseline_rows=len(baseline),
        recent_rows=len(recent),
        drifted_feature_count=drifted_count,
        total_features_checked=total,
        drift_share=drift_share,
        status=status,
        features=sorted(feature_stats, key=lambda f: f.p_value),
    )
