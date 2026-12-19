# 📈 Real-Time Stock Market Predictive Analytics Platform (v3.0)

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![XGBoost](https://img.shields.io/badge/ML-XGBoost%20%2B%20TreeSHAP-EC6824)](https://xgboost.readthedocs.io/)
[![Docker](https://img.shields.io/badge/Container-Docker-2496ED?logo=docker&logoColor=white)](./Dockerfile)

An end-to-end **Quantitative Analytics, MLOps & AI Engineering Platform** built with **Python, XGBoost, scikit-learn, FastAPI, Pydantic v2, SQLite, TreeSHAP, Streamlit, and Plotly**.

It unifies live market data ingestion (with SQLite + CSV offline fallback), leak-free walk-forward model benchmarking (`TimeSeriesSplit`), exact **TreeSHAP** feature attribution, **Kolmogorov-Smirnov covariate drift monitoring**, a **FastAPI** serving layer, a **grounded tool-calling AI Financial Analyst**, and a **10-tab interactive dark-glassmorphism Streamlit workbench**.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    YF["Yahoo Finance API\n(yfinance)"] -->|Live OHLCV| DS["data_store.py\nValidation + SQLite Cache"]
    CSV["Local CSV Fallback\n(data/*.csv)"] -->|Offline Safe| DS

    DS --> FE["features.py\nLeak-Free Indicators & Lags"]
    FE --> MOD["modeling.py\n5-Fold TimeSeriesSplit\nXGBoost + Ridge + TreeSHAP\nKS Drift + SQLite Registry"]
    FE --> ANA["analytics.py\nProphet / Holt / Poly + Holdout\nDCA Backtester + Monte Carlo GBM\nNews Sentiment"]

    MOD --> API["api.py\nFastAPI REST Endpoints"]
    MOD --> AG["agent.py\nTool-Calling AI Analyst"]
    FE --> AG
    DS --> UI["app/dashboard.py\n10-Tab Streamlit Workbench"]
    ANA --> UI
    MOD --> UI
    AG --> UI
```

---

## 📊 Empirical Walk-Forward Benchmark (Bundled AAPL Dataset)

All ML models predict forward returns strictly from past/current features (`close.shift(-h) / close - 1`) and are evaluated across 5 expanding `TimeSeriesSplit` folds. Observed results on the bundled `LOCAL` (`AAPL`) dataset (`horizon_days=14`):

| Model | Mean CV RMSE ($) | Mean CV MAE ($) | Mean CV MAPE (%) | Directional Accuracy (%) |
|---|---:|---:|---:|---:|
| **Naive Persistence** (Zero-Return Baseline) | **9.84** | **8.19** | **4.92%** | 0.1% |
| **Ridge Regression** (Scaled + Median Imputed) | 10.78 | 8.80 | 5.42% | **58.2%** |
| **XGBoost Regressor** (`max_depth=3`, `reg_lambda=5`) | 11.60 | 9.55 | 5.86% | 53.3% |

> **Why this matters:** In financial time series, a random-walk persistence baseline often achieves the lowest point-error RMSE, while linear/tree models capture directional edge (`58.2%` / `53.3%` directional accuracy). Paired with a 2-sample **Kolmogorov-Smirnov drift check** (`7/16` shifted features → `retrain_recommended` on recent 60-day vs. baseline split), the system surfaces *both* predictive edge and regime-shift risk transparently rather than cherry-picking metrics.

---

## 🚀 Platform Capabilities (10-Tab Workbench)

| Tab | Key Capabilities |
|---|---|
| **1. Executive Overview** | Candlestick / Line chart, SMA (20/50/200), Golden/Death Cross markers, Bollinger Bands, Fibonacci Retracements, Volume profile, Cumulative Return vs. Drawdown |
| **2. Technical Studio** | Multi-factor Consensus Signal Matrix (Buy/Sell/Hold), RSI (14), MACD (12,26,9), Stochastic (%K/%D), Williams %R, On-Balance Volume (OBV) |
| **3. AI Predictive Engine** | Distinct Prophet / Holt-Damped Exponential / Degree-2 Polynomial engines over business days + **30-day Holdout Validation** (RMSE, MAE, MAPE, Directional Accuracy) |
| **4. Portfolio Backtester** | Buy & Hold vs. Monthly Dollar-Cost Averaging (first trading day of every month), CAGR, Sharpe Ratio, Max Drawdown, optional `SPY` benchmark overlay |
| **5. Risk & Volatility** | Historical VaR (95% & 99%), Quantile Volatility Regime classifier, Rolling 90-day Sharpe Ratio, Monte Carlo GBM simulator (50–500 paths) |
| **6. Data Explorer** | Feature correlation heatmap, descriptive statistics, raw table viewer, CSV & JSON export |
| **7. Multi-Asset Comparison** | Normalize 2+ assets to base 100, performance summary table, return correlation matrix, Risk vs. Return scatter, rolling 30-day correlation |
| **8. Fundamentals & News** | Key financial ratios (Market Cap, P/E, EPS, Beta, ROE, D/E), Analyst price-target gauge, resilient `yfinance` news parser + negation-aware sentiment scoring |
| **9. ML Walk-Forward & SHAP** | 5-fold `TimeSeriesSplit` leaderboard, empirical residual confidence bands, exact native **TreeSHAP** (`pred_contribs`) drivers, KS-test drift monitor, SQLite experiment registry |
| **10. AI Financial Analyst** | Grounded tool-calling agent executing 4 live Python tools (`get_price_and_indicators`, `run_ml_forecast_tool`, `get_risk_summary_tool`, `check_feature_drift_tool`) with auditable latency traces |

Plus **Sidebar Smart Alerts** for live price thresholds and RSI overbought/oversold triggers.

---

## ⚡ FastAPI Serving Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service liveness & version check |
| `GET` | `/market/{symbol}/indicators` | Latest technical snapshot & consensus score |
| `POST` | `/predict` | Walk-forward benchmark, horizon forecast & TreeSHAP drivers |
| `GET` | `/drift/{symbol}` | KS-test feature drift report (recent 60d vs. baseline) |
| `GET` | `/experiments` | Recent benchmark runs logged in `artifacts/experiments.db` |
| `POST` | `/agent/analyze` | Structured, metric-cited bull/bear memo with tool traces |

Example request:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"symbol": "LOCAL", "horizon_days": 14, "confidence_level": 0.90, "prefer_live": false}'
```

---

## 📂 Project Structure

```text
Real-Time-Stock-Market-Predictive-Analytics--main/
├── .github/workflows/ci.yml         # Automated pytest & compileall CI pipeline
├── .streamlit/config.toml           # Dark theme & server defaults
├── app/
│   ├── dashboard.py                 # 10-tab Streamlit Workbench
│   └── styles.css                   # Custom Bloomberg-style glassmorphism CSS
├── src/
│   ├── download_data.py             # Historical CSV downloader
│   └── stock_analytics/
│       ├── schemas.py               # Pydantic v2 data & API contracts
│       ├── data_store.py            # OHLCV validation & SQLite cache
│       ├── features.py              # Leak-free indicators & ML feature builder
│       ├── modeling.py              # Walk-forward CV, XGBoost, TreeSHAP & drift
│       ├── analytics.py             # Classical forecasting, holdout eval, DCA, GBM & sentiment
│       ├── agent.py                 # Grounded tool-calling AI Financial Analyst
│       └── api.py                   # FastAPI serving layer
├── tests/
│   ├── conftest.py                  # Path setup for root/nested test execution
│   ├── test_features.py             # OHLCV validation & zero-leakage tests
│   ├── test_modeling.py             # Walk-forward CV, TreeSHAP & drift tests
│   ├── test_analytics.py            # Holdout backtest, DCA schedule, GBM & sentiment tests
│   ├── test_api.py                  # FastAPI TestClient integration tests
│   └── test_agent_evals.py          # AI analyst grounding & tool-trace evals
├── data/                            # Offline fallback OHLCV datasets
├── notebooks/                       # Exploratory Data Analysis & Prophet notebooks
├── Dockerfile
├── pyproject.toml
└── requirements.txt
```

---

## ⚙️ Installation & Usage

### 1. Clone & Install
```bash
git clone https://github.com/vishwas200521/Real-Time-Stock-Market-Predictive-Analytics--main.git
cd Real-Time-Stock-Market-Predictive-Analytics--main
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Automated Tests (14 Tests)
```bash
python -m pytest -v
```

### 3. Launch the Streamlit Dashboard
```bash
streamlit run app/dashboard.py
```

### 4. Launch the FastAPI Backend
```bash
# Windows PowerShell: $env:PYTHONPATH="src"
# macOS/Linux: export PYTHONPATH=src
uvicorn stock_analytics.api:app --reload --port 8000
```

### 5. Build & Run with Docker
```bash
docker build -t stock-analytics:v3 .
docker run -p 8000:8000 stock-analytics:v3
```

---

## 🧭 Engineering Trade-offs & Roadmap

- **Leak-free returns vs. raw prices:** Models predict forward percentage returns rather than raw price levels so tree splits generalize across price regimes.
- **Zero-dependency deterministic fallback:** Both `yfinance` and `OPENAI_API_KEY` degrade cleanly to bundled datasets and deterministic metric synthesis for reliable demos and CI runs.
- **Next planned upgrades:** Replace lexicon sentiment with FinBERT (`transformers`), add async webhook/email alerts, and expand CI with `ruff` linting and Docker build checks.

---

## 👨‍💻 Author

**Vishwas B**
- **LinkedIn**: [Vishwas B](https://www.linkedin.com/in/vishwas-b-209854300/)
- **GitHub**: [@vishwas200521](https://github.com/vishwas200521)
