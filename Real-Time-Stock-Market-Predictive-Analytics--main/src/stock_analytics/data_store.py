"""Market data ingestion, validation, and SQLite local caching layer."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

try:
    import yfinance as yf

    HAS_YFINANCE = True
except ImportError:
    HAS_YFINANCE = False

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DB_PATH = ARTIFACTS_DIR / "market_cache.db"

REQUIRED_COLUMNS = ("Date", "Open", "High", "Low", "Close", "Volume")


def _ensure_db(db_path: Path = DB_PATH) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ohlcv_bars (
                symbol TEXT NOT NULL,
                date TEXT NOT NULL,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL,
                volume REAL NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (symbol, date)
            )
            """
        )
        conn.commit()


def validate_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize OHLCV columns, sorting ascending by naive datetime Date."""
    if df.empty:
        raise ValueError("OHLCV dataframe is empty.")

    out = df.copy()
    if hasattr(out.columns, "levels"):
        out.columns = out.columns.get_level_values(0)

    if "Date" not in out.columns and out.index.name == "Date":
        out = out.reset_index()

    missing = [col for col in REQUIRED_COLUMNS if col not in out.columns]
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {missing}")

    out = out[list(REQUIRED_COLUMNS)].copy()
    out["Date"] = pd.to_datetime(out["Date"]).dt.tz_localize(None)
    for col in ("Open", "High", "Low", "Close", "Volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.dropna(subset=["Date", "Open", "High", "Low", "Close"])
    out["Volume"] = out["Volume"].fillna(0.0).clip(lower=0.0)
    out = out[out["Close"] > 0]
    out = out.drop_duplicates(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    if len(out) < 30:
        raise ValueError(f"Need at least 30 valid bars, got {len(out)}.")
    return out


def save_to_cache(symbol: str, df: pd.DataFrame, db_path: Path = DB_PATH) -> None:
    """Upsert validated OHLCV rows into local SQLite cache."""
    clean = validate_ohlcv(df)
    _ensure_db(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    rows = [
        (
            symbol.upper(),
            row.Date.strftime("%Y-%m-%d"),
            float(row.Open),
            float(row.High),
            float(row.Low),
            float(row.Close),
            float(row.Volume),
            now_iso,
        )
        for row in clean.itertuples(index=False)
    ]
    with sqlite3.connect(db_path) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO ohlcv_bars
            (symbol, date, open, high, low, close, volume, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()


def load_from_cache(symbol: str, db_path: Path = DB_PATH) -> pd.DataFrame | None:
    """Load cached OHLCV bars from SQLite if present."""
    if not db_path.exists():
        return None
    _ensure_db(db_path)
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(
            """
            SELECT date AS Date, open AS Open, high AS High, low AS Low,
                   close AS Close, volume AS Volume
            FROM ohlcv_bars
            WHERE symbol = ?
            ORDER BY date ASC
            """,
            conn,
            params=(symbol.upper(),),
        )
    if df.empty:
        return None
    return validate_ohlcv(df)


def load_local_fallback(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load bundled local CSV dataset as an offline-safe fallback."""
    for filename in ("stock_features.csv", "stock.csv"):
        candidate = data_dir / filename
        if candidate.exists():
            raw = pd.read_csv(candidate)
            return validate_ohlcv(raw)
    raise FileNotFoundError(f"No fallback CSV found in {data_dir}")


def get_market_data(
    symbol: str = "AAPL",
    period: str = "5y",
    prefer_live: bool = True,
    db_path: Path = DB_PATH,
    data_dir: Path = DATA_DIR,
) -> tuple[pd.DataFrame, str, bool]:
    """
    Fetch OHLCV data in priority order: live yfinance -> SQLite cache -> bundled CSV.

    Returns:
        Tuple of (validated_df, source_label, is_live).
    """
    sym = symbol.strip().upper() or "LOCAL"

    if prefer_live and HAS_YFINANCE and sym != "LOCAL":
        try:
            hist = yf.Ticker(sym).history(period=period, auto_adjust=True)
            if not hist.empty and len(hist) >= 30:
                df = validate_ohlcv(hist.reset_index())
                save_to_cache(sym, df, db_path=db_path)
                return df, f"Live Yahoo Finance ({sym})", True
        except Exception:
            pass

    cached = load_from_cache(sym, db_path=db_path)
    if cached is not None:
        return cached, f"SQLite Cache ({sym})", False

    fallback = load_local_fallback(data_dir=data_dir)
    return fallback, "Local CSV Fallback (AAPL)", False
