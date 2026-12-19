"""Pydantic v2 data contracts for market data, ML benchmarks, drift monitoring, and AI agent outputs."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class TechnicalSnapshot(BaseModel):
    """Latest technical and risk indicators for a ticker."""

    symbol: str
    as_of_date: str
    close: float
    daily_return_pct: float
    ma20: float | None = None
    ma50: float | None = None
    ma200: float | None = None
    rsi_14: float | None = None
    macd: float | None = None
    macd_signal: float | None = None
    atr_14: float | None = None
    annualized_volatility_pct: float | None = None
    sharpe_90d: float | None = None
    max_drawdown_pct: float | None = None
    consensus_score: int = Field(..., ge=-6, le=6)
    consensus_signal: Literal["Strong Buy", "Buy", "Neutral", "Sell", "Strong Sell"]


class FoldMetric(BaseModel):
    """Out-of-sample metrics for a single walk-forward CV fold."""

    fold: int
    train_end_date: str
    test_start_date: str
    test_end_date: str
    rmse: float
    mae: float
    mape_pct: float
    directional_accuracy_pct: float


class ModelBenchmark(BaseModel):
    """Aggregated walk-forward validation metrics for a candidate model."""

    model_name: str
    mean_rmse: float
    mean_mae: float
    mean_mape_pct: float
    mean_directional_accuracy_pct: float
    folds: list[FoldMetric] = Field(default_factory=list)


class ShapDriver(BaseModel):
    """Single feature contribution toward the latest prediction."""

    feature: str
    feature_value: float
    shap_impact: float
    direction: Literal["bullish", "bearish"]


class ForecastPoint(BaseModel):
    """Single future horizon prediction with uncertainty interval."""

    step_day: int
    date: str
    predicted_price: float
    lower_bound: float
    upper_bound: float


class ForecastResponse(BaseModel):
    """Full ML forecast response with walk-forward benchmarks and TreeSHAP explainability."""

    symbol: str
    horizon_days: int
    confidence_level: float
    current_price: float
    best_model: str
    predicted_target_price: float
    expected_return_pct: float
    forecasts: list[ForecastPoint]
    benchmarks: list[ModelBenchmark]
    top_shap_drivers: list[ShapDriver]
    global_feature_importance: dict[str, float]
    experiment_run_id: str


class FeatureDriftStat(BaseModel):
    """Two-sample KS test drift check for an individual model feature."""

    feature: str
    baseline_mean: float
    recent_mean: float
    ks_statistic: float
    p_value: float
    drifted: bool


class DriftReport(BaseModel):
    """Feature and target-regime drift summary comparing recent window vs training baseline."""

    symbol: str
    as_of_date: str
    baseline_rows: int
    recent_rows: int
    drifted_feature_count: int
    total_features_checked: int
    drift_share: float
    status: Literal["healthy", "warning", "retrain_recommended"]
    features: list[FeatureDriftStat]


class ToolCallTrace(BaseModel):
    """Auditable record of a tool invoked by the AI Financial Analyst agent."""

    tool_name: str
    arguments: dict[str, object]
    duration_ms: float
    summary: str


class AgentAnalysisResponse(BaseModel):
    """Grounded structured memo produced by the tool-calling AI Financial Analyst."""

    symbol: str
    question: str
    mode: Literal["llm", "deterministic_grounded"]
    executive_summary: str
    bull_case: list[str]
    bear_case: list[str]
    risk_assessment: str
    cited_metrics: dict[str, str | float]
    tool_traces: list[ToolCallTrace]
    total_latency_ms: float
