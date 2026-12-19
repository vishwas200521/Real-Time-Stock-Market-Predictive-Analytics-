"""FastAPI production serving layer for technical indicators, ML forecasts, drift, and AI analyst."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from stock_analytics.agent import analyze_stock_with_agent
from stock_analytics.data_store import get_market_data
from stock_analytics.features import compute_indicators, summarize_technicals
from stock_analytics.modeling import compute_drift_report, load_experiments, run_ml_forecast
from stock_analytics.schemas import (
    AgentAnalysisResponse,
    DriftReport,
    ForecastResponse,
    TechnicalSnapshot,
)

app = FastAPI(
    title="Stock Market Predictive Analytics API",
    version="3.0.0",
    description="Walk-forward ML forecasting, TreeSHAP explainability, drift monitoring, and AI analyst.",
)


class ForecastRequest(BaseModel):
    symbol: str = Field(default="AAPL", min_length=1, max_length=16)
    horizon_days: int = Field(default=14, ge=5, le=90)
    confidence_level: float = Field(default=0.90, ge=0.50, le=0.99)
    prefer_live: bool = Field(default=False)


class AgentRequest(BaseModel):
    symbol: str = Field(default="AAPL", min_length=1, max_length=16)
    question: str = Field(
        default="What is the short-term outlook, key ML drivers, and risk profile?",
        min_length=3,
        max_length=500,
    )
    horizon_days: int = Field(default=14, ge=5, le=60)
    prefer_live: bool = Field(default=False)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok", "service": "stock-analytics", "version": "3.0.0"}


@app.get("/market/{symbol}/indicators", response_model=TechnicalSnapshot)
def get_indicators(symbol: str, prefer_live: bool = False) -> TechnicalSnapshot:
    """Compute latest technical indicators and consensus signal for a ticker."""
    try:
        df, _, _ = get_market_data(symbol=symbol, prefer_live=prefer_live)
        return summarize_technicals(symbol, compute_indicators(df))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/predict", response_model=ForecastResponse)
def predict(req: ForecastRequest) -> ForecastResponse:
    """Run walk-forward benchmark + XGBoost forecast + TreeSHAP attribution."""
    try:
        df, _, _ = get_market_data(symbol=req.symbol, prefer_live=req.prefer_live)
        return run_ml_forecast(
            symbol=req.symbol,
            raw_df=df,
            horizon_days=req.horizon_days,
            confidence_level=req.confidence_level,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/drift/{symbol}", response_model=DriftReport)
def drift(symbol: str, prefer_live: bool = False) -> DriftReport:
    """Compute KS-test feature drift between training baseline and recent 60 days."""
    try:
        df, _, _ = get_market_data(symbol=symbol, prefer_live=prefer_live)
        return compute_drift_report(symbol=symbol, raw_df=df)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/experiments")
def experiments(limit: int = 20) -> list[dict[str, object]]:
    """List recent walk-forward experiment runs from SQLite registry."""
    df = load_experiments(limit=limit)
    return df.to_dict(orient="records")


@app.post("/agent/analyze", response_model=AgentAnalysisResponse)
def agent_analyze(req: AgentRequest) -> AgentAnalysisResponse:
    """Run grounded tool-calling AI Financial Analyst memo."""
    try:
        return analyze_stock_with_agent(
            symbol=req.symbol,
            question=req.question,
            horizon_days=req.horizon_days,
            prefer_live_data=req.prefer_live,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
