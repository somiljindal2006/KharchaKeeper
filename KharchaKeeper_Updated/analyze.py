import re
import sqlite3
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

CATEGORY_RULES = {
    "Food": ["ZOMATO", "SWIGGY", "RESTAURANT", "CAFE", "DOMINOS", "DINING", "COFFEE", "STARBUCKS"],
    "Groceries": ["BLINKIT", "ZEPTO", "BIGBASKET", "GROCERY", "DMART", "SUPERMARKET"],
    "Transport": ["OLA", "UBER", "RAPIDO", "METRO", "PETROL", "FUEL", "IRCTC", "RAIL"],
    "Rent": ["RENT", "LANDLORD", "HOUSING", "PG "],
    "Bills": ["ELECTRICITY", "JIO", "AIRTEL", "RECHARGE", "BROADBAND", "WATER", "GAS", "WIFI"],
    "Entertainment": ["NETFLIX", "PRIME", "SPOTIFY", "HOTSTAR", "BOOKMYSHOW", "STREAMING", "MOVIE"],
    "Shopping": ["AMAZON", "FLIPKART", "MYNTRA", "AJIO", "MEESHO", "MALL"],
    "Health": ["PHARMACY", "APOLLO", "MEDICAL", "HOSPITAL", "CLINIC", "HEALTH", "GYM"],
    "Education": ["COLLEGE", "FEES", "TUITION", "UDEMY", "COURSERA", "BOOKS", "COURSE"],
    "Cash": ["ATM", "CASH WITHDRAWAL"],
    "Transfer": ["FRIEND", "SETTLEMENT", "TRANSFER"],
}


def categorize(description) -> str:
    """Return the category for a transaction description."""
    if not description:
        return "Other"
    text = str(description).upper()
    for category, keywords in CATEGORY_RULES.items():
        for kw in keywords:
            if kw in text:
                return category
    return "Other"


def debit_only(df):
    """Return only debit transactions (money going out)."""
    if df.empty or "type" not in df.columns:
        return df.copy()
    return df[df["type"].astype(str).str.upper() == "DEBIT"].copy()


def credit_only(df):
    """Return only credit transactions (money coming in)."""
    if df.empty or "type" not in df.columns:
        return df.copy()
    return df[df["type"].astype(str).str.upper() == "CREDIT"].copy()


def monthly_summary(df):
    """Total amount per month."""
    if df.empty:
        return pd.DataFrame(columns=["month", "amount"])
    data = df.copy()
    data["month"] = data["date"].dt.to_period("M").astype(str)
    return (
        data.groupby("month", as_index=False)["amount"]
        .sum()
        .sort_values("month")
        .reset_index(drop=True)
    )


def monthly_cashflow(df):
    """Monthly income, expense, net savings, and savings rate."""
    if df.empty:
        return pd.DataFrame(columns=["month", "income", "expense", "net_savings", "savings_rate"])

    data = df.copy()
    data["month"] = data["date"].dt.to_period("M").astype(str)
    data["type_upper"] = data["type"].astype(str).str.upper()

    pivoted = (
        data.pivot_table(
            index="month",
            columns="type_upper",
            values="amount",
            aggfunc="sum",
            fill_value=0.0,
        )
        .reset_index()
    )
    if "CREDIT" not in pivoted.columns:
        pivoted["CREDIT"] = 0.0
    if "DEBIT" not in pivoted.columns:
        pivoted["DEBIT"] = 0.0

    pivoted = pivoted.rename(columns={"CREDIT": "income", "DEBIT": "expense"})
    pivoted["net_savings"] = pivoted["income"] - pivoted["expense"]
    pivoted["savings_rate"] = pivoted.apply(
        lambda r: (r["net_savings"] / r["income"] * 100.0) if r["income"] > 0 else 0.0,
        axis=1,
    )
    return pivoted[["month", "income", "expense", "net_savings", "savings_rate"]].sort_values("month").reset_index(drop=True)


def category_summary(df, month=None):
    """Total spending per category, optionally filtered to one month."""
    if df.empty:
        return pd.DataFrame(columns=["category", "amount"])
    data = df.copy()
    if month:
        data["month"] = data["date"].dt.to_period("M").astype(str)
        data = data[data["month"] == month]
    return (
        data.groupby("category", as_index=False)["amount"]
        .sum()
        .sort_values("amount", ascending=False)
        .reset_index(drop=True)
    )


def daily_spending_trend(df):
    """Daily total debit spend with a 7-day rolling average."""
    if df.empty:
        return pd.DataFrame(columns=["date", "amount", "rolling_7d"])
    data = df.copy()
    data["day"] = data["date"].dt.floor("D")
    daily = data.groupby("day", as_index=False)["amount"].sum().rename(columns={"day": "date"})
    daily = daily.sort_values("date").reset_index(drop=True)
    daily["rolling_7d"] = daily["amount"].rolling(window=7, min_periods=1).mean()
    return daily


def _normalise_merchant(description: str) -> str:
    text = str(description).upper().strip()
    text = re.sub(r"^(UPI|IMPS|NEFT|POS|ATM)[/\-\s]+", "", text)
    text = re.sub(r"\d{3,}", "", text)
    text = re.sub(r"\s+", " ", text).strip(" /-_")
    return text or "UNKNOWN"


def detect_recurring_transactions(df, min_months: int = 2):
    """
    Identify likely recurring bills or subscriptions based on descriptions
    appearing across at least `min_months` distinct months with consistent amounts.
    """
    spends = debit_only(df)
    if spends.empty:
        return pd.DataFrame(
            columns=["merchant", "category", "months_seen", "occurrences", "avg_amount", "consistency"]
        )

    spends["month"] = spends["date"].dt.to_period("M").astype(str)
    spends["merchant"] = spends["description"].apply(_normalise_merchant)
    spends = spends[spends["merchant"] != "UNKNOWN"]

    rows = []
    for merchant, group in spends.groupby("merchant"):
        months_seen = group["month"].nunique()
        if months_seen < min_months:
            continue
        mean_amt = float(group["amount"].mean())
        std_amt = float(group["amount"].std(ddof=0)) if len(group) > 1 else 0.0
        cv = (std_amt / mean_amt) if mean_amt > 0 else 1.0
        if cv <= 0.35:
            top_cat = group["category"].mode().iloc[0] if "category" in group.columns and not group["category"].mode().empty else "Other"
            consistency = "Fixed" if cv <= 0.05 else "Regular"
            rows.append(
                {
                    "merchant": merchant.title(),
                    "category": top_cat,
                    "months_seen": int(months_seen),
                    "occurrences": int(len(group)),
                    "avg_amount": round(mean_amt, 2),
                    "consistency": consistency,
                }
            )

    if not rows:
        return pd.DataFrame(
            columns=["merchant", "category", "months_seen", "occurrences", "avg_amount", "consistency"]
        )
    return pd.DataFrame(rows).sort_values(["months_seen", "avg_amount"], ascending=[False, False]).reset_index(drop=True)
