import sqlite3
from pathlib import Path

import pandas as pd

from smart_reader import smart_read_csv

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "paisa.db"

COLUMN_ALIASES = {
    "date": ["date", "txn_date", "transaction_date", "value_date"],
    "description": [
        "description",
        "narration",
        "particulars",
        "details",
        "transaction_details",
    ],
    "amount": ["amount", "value", "txn_amount", "transaction_amount"],
    "type": ["type", "transaction_type", "txn_type", "dr_cr", "debit_credit"],
    "balance": ["balance", "closing_balance", "running_balance"],
    "category": ["category", "categories", "tag"],
}

REQUIRED = {"date", "description", "amount", "type"}


def normalise_columns(df):
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    mapping = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in df.columns:
                mapping[alias] = canonical
                break
    return df.rename(columns=mapping)


def validate_schema(df):
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(
            "This doesn't look like a bank statement. "
            f"Missing columns: {', '.join(sorted(missing))}. "
            "Expected at least: Date, Description, Amount, Type."
        )


def _clean_amount_series(series):
    cleaned = (
        series.astype(str)
        .str.replace("₹", "", regex=False)
        .str.replace("Rs.", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def _normalise_type(val):
    text = str(val).strip().upper()
    if text in {"DR", "DEBIT", "D", "WITHDRAWAL"}:
        return "DEBIT"
    if text in {"CR", "CREDIT", "C", "DEPOSIT"}:
        return "CREDIT"
    return text if text in {"DEBIT", "CREDIT"} else "DEBIT"


def _parse_dates(series):
    raw = series.astype(str).str.strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y"):
        parsed = pd.to_datetime(raw, format=fmt, errors="coerce")
        if parsed.notna().sum() >= max(1, int(len(raw) * 0.7)):
            return parsed
    return pd.to_datetime(raw, errors="coerce", dayfirst=True)


def clean_dataframe(csv_path):
    """
    3-tier CSV ingestion pipeline:
      1. Standard pandas read + alias normalisation
      2. Regex/heuristic smart_reader
      3. Optional Gemini AI reader (if GEMINI_API_KEY is configured)
    """
    try:
        df = pd.read_csv(csv_path, na_values=["", "NA", "N/A", "-", "null"])
        df = normalise_columns(df)
        validate_schema(df)
    except Exception as std_err:
        try:
            df = smart_read_csv(csv_path)
        except Exception as smart_err:
            try:
                from ai_reader import read_with_ai

                df = read_with_ai(csv_path)
            except Exception as ai_err:
                raise ValueError(
                    f"Could not parse CSV ({std_err}). "
                    f"Smart reader failed ({smart_err}); AI fallback unavailable ({ai_err})."
                )

    df["date"] = _parse_dates(df["date"])

    if "amount" in df.columns:
        df["amount"] = _clean_amount_series(df["amount"]).abs()

    if "balance" in df.columns:
        df["balance"] = _clean_amount_series(df["balance"])

    df = df.dropna(subset=["date", "amount"]).copy()

    if "description" in df.columns:
        df["description"] = (
            df["description"].fillna("UNKNOWN").astype(str).str.strip()
        )
        df.loc[df["description"] == "", "description"] = "UNKNOWN"
    else:
        df["description"] = "UNKNOWN"

    if "type" not in df.columns:
        df["type"] = "DEBIT"
    else:
        df["type"] = df["type"].apply(_normalise_type)

    df = df.drop_duplicates().reset_index(drop=True)
    return df


def save_to_db(df, db_path=None):
    db_path = Path(db_path or DB_PATH)
    to_save = df.copy()
    if "date" in to_save.columns:
        to_save["date"] = pd.to_datetime(to_save["date"]).dt.strftime("%Y-%m-%d")
    conn = sqlite3.connect(db_path)
    try:
        to_save.to_sql("transactions", conn, if_exists="replace", index=False)
    finally:
        conn.close()


def load_from_db(db_path=None):
    db_path = Path(db_path or DB_PATH)
    if not db_path.exists():
        return pd.DataFrame()
    conn = sqlite3.connect(db_path)
    try:
        exists = pd.read_sql(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='transactions' LIMIT 1",
            conn,
        )
        if exists.empty:
            return pd.DataFrame()
        df = pd.read_sql("SELECT * FROM transactions", conn)
    finally:
        conn.close()

    if df.empty or "date" not in df.columns:
        return pd.DataFrame()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df.dropna(subset=["date"]).reset_index(drop=True)


def save_budgets(budgets_dict, db_path=None):
    db_path = Path(db_path or DB_PATH)
    rows = [{"category": str(k), "limit_amount": float(v)} for k, v in budgets_dict.items()]
    budget_df = pd.DataFrame(rows)
    conn = sqlite3.connect(db_path)
    try:
        budget_df.to_sql("budgets", conn, if_exists="replace", index=False)
    finally:
        conn.close()


def load_budgets(db_path=None):
    db_path = Path(db_path or DB_PATH)
    if not db_path.exists():
        return {}
    conn = sqlite3.connect(db_path)
    try:
        exists = pd.read_sql(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='budgets' LIMIT 1",
            conn,
        )
        if exists.empty:
            return {}
        bdf = pd.read_sql("SELECT category, limit_amount FROM budgets", conn)
    finally:
        conn.close()
    return {row["category"]: float(row["limit_amount"]) for _, row in bdf.iterrows()}


def clear_db(db_path=None):
    db_path = Path(db_path or DB_PATH)
    if not db_path.exists():
        return
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("DROP TABLE IF EXISTS transactions")
        conn.execute("DROP TABLE IF EXISTS budgets")
        conn.commit()
    finally:
        conn.close()
