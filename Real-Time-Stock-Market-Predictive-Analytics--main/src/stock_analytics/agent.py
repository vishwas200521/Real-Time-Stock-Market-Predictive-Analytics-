"""Grounded tool-calling AI Financial Analyst with optional live LLM + deterministic fallback."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Callable

import httpx
import numpy as np
import pandas as pd

from stock_analytics.data_store import get_market_data
from stock_analytics.features import compute_indicators, summarize_technicals
from stock_analytics.modeling import compute_drift_report, run_ml_forecast
from stock_analytics.schemas import AgentAnalysisResponse, ToolCallTrace

TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_price_and_indicators",
            "description": "Fetch latest price, moving averages, RSI, MACD, volatility, Sharpe, and consensus signal.",
            "parameters": {
                "type": "object",
                "properties": {"symbol": {"type": "string"}},
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_ml_forecast_tool",
            "description": "Run walk-forward ML benchmark (Naive vs Ridge vs XGBoost) and TreeSHAP forecast drivers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "horizon_days": {"type": "integer", "minimum": 5, "maximum": 60},
                },
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_feature_drift_tool",
            "description": "Check covariate drift between historical baseline and recent 60-day market regime.",
            "parameters": {
                "type": "object",
                "properties": {"symbol": {"type": "string"}},
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_risk_summary_tool",
            "description": "Compute historical VaR 95%, VaR 99%, annualized volatility, and max drawdown.",
            "parameters": {
                "type": "object",
                "properties": {"symbol": {"type": "string"}},
                "required": ["symbol"],
            },
        },
    },
]


def _tool_get_price_and_indicators(symbol: str, raw_df: pd.DataFrame) -> dict[str, Any]:
    df_ind = compute_indicators(raw_df)
    snap = summarize_technicals(symbol, df_ind)
    return snap.model_dump()


def _tool_run_ml_forecast(
    symbol: str, raw_df: pd.DataFrame, horizon_days: int = 14
) -> dict[str, Any]:
    fc = run_ml_forecast(symbol=symbol, raw_df=raw_df, horizon_days=horizon_days)
    best_bm = fc.benchmarks[0]
    return {
        "best_model": fc.best_model,
        "current_price": fc.current_price,
        "predicted_target_price": fc.predicted_target_price,
        "expected_return_pct": fc.expected_return_pct,
        "horizon_days": fc.horizon_days,
        "walk_forward_rmse": best_bm.mean_rmse,
        "walk_forward_directional_acc_pct": best_bm.mean_directional_accuracy_pct,
        "top_shap_drivers": [d.model_dump() for d in fc.top_shap_drivers[:4]],
    }


def _tool_check_drift(symbol: str, raw_df: pd.DataFrame) -> dict[str, Any]:
    report = compute_drift_report(symbol=symbol, raw_df=raw_df)
    return {
        "status": report.status,
        "drifted_feature_count": report.drifted_feature_count,
        "total_features_checked": report.total_features_checked,
        "drift_share": report.drift_share,
        "most_shifted_features": [f.feature for f in report.features[:3] if f.drifted],
    }


def _tool_get_risk_summary(symbol: str, raw_df: pd.DataFrame) -> dict[str, Any]:
    df_ind = compute_indicators(raw_df)
    ret = df_ind["Daily_Return"].dropna()
    var_95 = float(np.percentile(ret, 5) * 100.0)
    var_99 = float(np.percentile(ret, 1) * 100.0)
    ann_vol = float(ret.std() * np.sqrt(252) * 100.0)
    max_dd = float(df_ind["Drawdown"].min())
    return {
        "symbol": symbol.upper(),
        "var_95_daily_pct": round(var_95, 2),
        "var_99_daily_pct": round(var_99, 2),
        "annualized_volatility_pct": round(ann_vol, 2),
        "max_drawdown_pct": round(max_dd, 2),
    }


def _execute_tool(
    tool_name: str,
    args: dict[str, Any],
    symbol: str,
    raw_df: pd.DataFrame,
) -> tuple[dict[str, Any], ToolCallTrace]:
    registry: dict[str, Callable[..., dict[str, Any]]] = {
        "get_price_and_indicators": lambda **kw: _tool_get_price_and_indicators(symbol, raw_df),
        "run_ml_forecast_tool": lambda **kw: _tool_run_ml_forecast(
            symbol, raw_df, horizon_days=int(kw.get("horizon_days", 14))
        ),
        "check_feature_drift_tool": lambda **kw: _tool_check_drift(symbol, raw_df),
        "get_risk_summary_tool": lambda **kw: _tool_get_risk_summary(symbol, raw_df),
    }
    fn = registry.get(tool_name)
    if fn is None:
        raise ValueError(f"Unknown tool: {tool_name}")

    t0 = time.perf_counter()
    output = fn(**args)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    summary = ", ".join(f"{k}={v}" for k, v in list(output.items())[:4])
    trace = ToolCallTrace(
        tool_name=tool_name,
        arguments=args,
        duration_ms=elapsed_ms,
        summary=summary[:220],
    )
    return output, trace


def _synthesize_deterministic_memo(
    symbol: str,
    question: str,
    tool_outputs: dict[str, dict[str, Any]],
    traces: list[ToolCallTrace],
    total_ms: float,
) -> AgentAnalysisResponse:
    tech = tool_outputs["get_price_and_indicators"]
    fc = tool_outputs["run_ml_forecast_tool"]
    drift = tool_outputs["check_feature_drift_tool"]
    risk = tool_outputs["get_risk_summary_tool"]

    bull_case: list[str] = []
    bear_case: list[str] = []

    if tech["consensus_score"] >= 1:
        bull_case.append(
            f"Technical consensus is {tech['consensus_signal']} (score {tech['consensus_score']}/6) "
            f"at ${tech['close']:.2f}."
        )
    else:
        bear_case.append(
            f"Technical consensus is {tech['consensus_signal']} (score {tech['consensus_score']}/6) "
            f"with RSI-14 at {tech['rsi_14']:.1f}."
        )

    if fc["expected_return_pct"] >= 0:
        bull_case.append(
            f"{fc['best_model']} projects ${fc['predicted_target_price']:.2f} "
            f"({fc['expected_return_pct']:+.2f}% over {fc['horizon_days']}d) "
            f"with {fc['walk_forward_directional_acc_pct']:.1f}% walk-forward directional accuracy."
        )
    else:
        bear_case.append(
            f"{fc['best_model']} projects pullback to ${fc['predicted_target_price']:.2f} "
            f"({fc['expected_return_pct']:+.2f}% over {fc['horizon_days']}d)."
        )

    for drv in fc["top_shap_drivers"][:2]:
        line = (
            f"TreeSHAP driver `{drv['feature']}` (val={drv['feature_value']}) "
            f"contributes {drv['shap_impact']:+.5f} ({drv['direction']})."
        )
        if drv["direction"] == "bullish":
            bull_case.append(line)
        else:
            bear_case.append(line)

    if not bull_case:
        bull_case.append(f"90-day Sharpe ratio stands at {tech.get('sharpe_90d') or 0.0:.2f}.")
    if not bear_case:
        bear_case.append(
            f"Historical max drawdown is {risk['max_drawdown_pct']:.2f}% "
            f"and 99% daily VaR is {risk['var_99_daily_pct']:.2f}%."
        )

    exec_summary = (
        f"Grounded analysis for {symbol.upper()} answering '{question}': "
        f"Last close ${tech['close']:.2f} ({tech['consensus_signal']}). "
        f"Walk-forward winner `{fc['best_model']}` (RMSE ${fc['walk_forward_rmse']:.2f}) "
        f"targets ${fc['predicted_target_price']:.2f} ({fc['expected_return_pct']:+.2f}% in {fc['horizon_days']}d). "
        f"Feature drift status is `{drift['status']}` "
        f"({drift['drifted_feature_count']}/{drift['total_features_checked']} shifted features)."
    )

    risk_assessment = (
        f"Annualized volatility is {risk['annualized_volatility_pct']:.2f}%, "
        f"1-day VaR(95%) is {risk['var_95_daily_pct']:.2f}%, and max drawdown is {risk['max_drawdown_pct']:.2f}%. "
        f"Model drift check: {drift['status']}."
    )

    cited_metrics: dict[str, str | float] = {
        "close_price": tech["close"],
        "rsi_14": round(float(tech["rsi_14"] or 0.0), 2),
        "consensus_signal": tech["consensus_signal"],
        "best_model": fc["best_model"],
        "predicted_target_price": fc["predicted_target_price"],
        "expected_return_pct": fc["expected_return_pct"],
        "walk_forward_rmse": fc["walk_forward_rmse"],
        "annualized_volatility_pct": risk["annualized_volatility_pct"],
        "var_95_daily_pct": risk["var_95_daily_pct"],
        "drift_status": drift["status"],
    }

    return AgentAnalysisResponse(
        symbol=symbol.upper(),
        question=question,
        mode="deterministic_grounded",
        executive_summary=exec_summary,
        bull_case=bull_case,
        bear_case=bear_case,
        risk_assessment=risk_assessment,
        cited_metrics=cited_metrics,
        tool_traces=traces,
        total_latency_ms=round(total_ms, 2),
    )


def _try_llm_tool_loop(
    symbol: str,
    question: str,
    horizon_days: int,
    raw_df: pd.DataFrame,
) -> AgentAnalysisResponse | None:
    """Optional live OpenAI-compatible tool-calling loop when OPENAI_API_KEY is configured."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None

    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    t_start = time.perf_counter()

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a quantitative financial analyst. Always call the provided tools before "
                "answering. Never invent numbers not returned by a tool. Return strict JSON with keys: "
                "executive_summary (str), bull_case (list[str]), bear_case (list[str]), "
                "risk_assessment (str), cited_metrics (dict)."
            ),
        },
        {
            "role": "user",
            "content": f"Analyze ticker {symbol.upper()} (horizon={horizon_days}d). Question: {question}",
        },
    ]

    traces: list[ToolCallTrace] = []
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    try:
        with httpx.Client(timeout=25.0) as client:
            for _ in range(4):
                resp = client.post(
                    f"{base_url}/chat/completions",
                    headers=headers,
                    json={
                        "model": model,
                        "messages": messages,
                        "tools": TOOLS_SPEC,
                        "temperature": 0.1,
                    },
                )
                resp.raise_for_status()
                msg = resp.json()["choices"][0]["message"]
                messages.append(msg)

                tool_calls = msg.get("tool_calls") or []
                if not tool_calls:
                    parsed = json.loads(msg["content"])
                    return AgentAnalysisResponse(
                        symbol=symbol.upper(),
                        question=question,
                        mode="llm",
                        executive_summary=str(parsed["executive_summary"]),
                        bull_case=[str(x) for x in parsed.get("bull_case", [])],
                        bear_case=[str(x) for x in parsed.get("bear_case", [])],
                        risk_assessment=str(parsed.get("risk_assessment", "")),
                        cited_metrics=dict(parsed.get("cited_metrics", {})),
                        tool_traces=traces,
                        total_latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                    )

                for tc in tool_calls:
                    fn_name = tc["function"]["name"]
                    fn_args = json.loads(tc["function"].get("arguments") or "{}")
                    result, trace = _execute_tool(fn_name, fn_args, symbol, raw_df)
                    traces.append(trace)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": json.dumps(result),
                        }
                    )
    except Exception:
        return None
    return None


def analyze_stock_with_agent(
    symbol: str,
    question: str,
    horizon_days: int = 14,
    raw_df: pd.DataFrame | None = None,
    prefer_live_data: bool = True,
) -> AgentAnalysisResponse:
    """Run grounded tool-calling financial analysis on `symbol`."""
    if raw_df is None:
        raw_df, _, _ = get_market_data(symbol=symbol, prefer_live=prefer_live_data)

    llm_resp = _try_llm_tool_loop(symbol, question, horizon_days, raw_df)
    if llm_resp is not None:
        return llm_resp

    t_start = time.perf_counter()
    tool_plan: list[tuple[str, dict[str, Any]]] = [
        ("get_price_and_indicators", {"symbol": symbol.upper()}),
        ("run_ml_forecast_tool", {"symbol": symbol.upper(), "horizon_days": horizon_days}),
        ("get_risk_summary_tool", {"symbol": symbol.upper()}),
        ("check_feature_drift_tool", {"symbol": symbol.upper()}),
    ]

    outputs: dict[str, dict[str, Any]] = {}
    traces: list[ToolCallTrace] = []
    for name, args in tool_plan:
        out, trace = _execute_tool(name, args, symbol, raw_df)
        outputs[name] = out
        traces.append(trace)

    total_ms = (time.perf_counter() - t_start) * 1000.0
    return _synthesize_deterministic_memo(symbol, question, outputs, traces, total_ms)
