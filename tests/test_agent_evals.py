"""Automated grounding and tool-calling evals for the AI Financial Analyst agent."""

from __future__ import annotations

from stock_analytics.agent import analyze_stock_with_agent
from stock_analytics.data_store import load_local_fallback
from stock_analytics.features import compute_indicators, summarize_technicals


def test_agent_grounding_and_tool_trace_eval() -> None:
    raw_df = load_local_fallback().tail(450).reset_index(drop=True)
    expected_tech = summarize_technicals("LOCAL", compute_indicators(raw_df))

    memo = analyze_stock_with_agent(
        symbol="LOCAL",
        question="What are the ML drivers, risk, and drift status?",
        horizon_days=10,
        raw_df=raw_df,
        prefer_live_data=False,
    )

    called_tools = {t.tool_name for t in memo.tool_traces}
    assert called_tools == {
        "get_price_and_indicators",
        "run_ml_forecast_tool",
        "get_risk_summary_tool",
        "check_feature_drift_tool",
    }
    assert memo.cited_metrics["close_price"] == expected_tech.close
    assert memo.cited_metrics["consensus_signal"] == expected_tech.consensus_signal
    assert len(memo.bull_case) >= 1
    assert len(memo.bear_case) >= 1
    assert memo.total_latency_ms > 0
    assert f"${expected_tech.close:.2f}" in memo.executive_summary
