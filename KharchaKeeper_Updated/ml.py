"""
Machine learning helpers for KharchaKeeper:
  1. Per-category Isolation Forest anomaly detection (+ statistical comparison)
  2. Next-month spending forecast using Linear Regression / weighted average
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression

MIN_ROWS_FOR_DETECTION = 8
CONTAMINATION = 0.1


def detect_anomalies(df):
    """
    Flag unusual transactions using Isolation Forest per category.
    Adds:
      - is_anomaly (bool)
      - anomaly_score (float): lower = more unusual
    """
    df = df.copy()
    df["is_anomaly"] = False
    df["anomaly_score"] = 0.0

    if df.empty or "category" not in df.columns or "amount" not in df.columns:
        return df

    for _, group in df.groupby("category"):
        if len(group) < MIN_ROWS_FOR_DETECTION:
            continue

        amounts = group["amount"].values.reshape(-1, 1)
        model = IsolationForest(
            contamination=CONTAMINATION,
            random_state=42,
        )
        labels = model.fit_predict(amounts)
        scores = model.decision_function(amounts)

        df.loc[group.index, "is_anomaly"] = labels == -1
        df.loc[group.index, "anomaly_score"] = scores

    return df


def detect_anomalies_statistical(df, multiplier: float = 3.0):
    """
    Flag transactions exceeding `multiplier` x category median.
    Adds:
      - is_anomaly (bool)
      - anomaly_score (float): ratio to category median
    """
    df = df.copy()
    df["is_anomaly"] = False
    df["anomaly_score"] = 0.0

    if df.empty or "category" not in df.columns or "amount" not in df.columns:
        return df

    for _, group in df.groupby("category"):
        if len(group) < 5:
            continue
        median = float(group["amount"].median())
        if median <= 0:
            continue
        df.loc[group.index, "is_anomaly"] = group["amount"] > median * multiplier
        df.loc[group.index, "anomaly_score"] = group["amount"] / median

    return df


def explain_anomaly(row, df):
    """
    Return a plain-English explanation for why a transaction was flagged.
    """
    cat = row["category"]
    flag_col = "is_anomaly" if "is_anomaly" in df.columns else "anomaly"
    same_category = df[(df["category"] == cat) & (~df[flag_col])]

    if same_category.empty:
        return f"₹{row['amount']:,.0f} in {cat}."

    typical = float(same_category["amount"].median())
    ratio = float(row["amount"]) / typical if typical > 0 else 0.0

    if ratio >= 2:
        return (
            f"₹{row['amount']:,.0f} in {cat} — about "
            f"{ratio:.1f}× your usual {cat} spend (₹{typical:,.0f} median)."
        )
    if ratio <= 0.5:
        return (
            f"₹{row['amount']:,.0f} in {cat} — unusually low vs. your "
            f"typical {cat} spend (₹{typical:,.0f} median)."
        )
    return (
        f"₹{row['amount']:,.0f} in {cat} — statistical outlier vs. your "
        f"usual ₹{typical:,.0f} {cat} median."
    )


def forecast_next_month(monthly_df):
    """
    Predict next month's total spending using Linear Regression on monthly totals.
    Falls back to mean if fewer than 2 months are available.
    """
    if monthly_df.empty:
        return None

    ordered = monthly_df.sort_values("month").reset_index(drop=True)
    last_period = pd.Period(ordered["month"].iloc[-1], freq="M")
    next_month_str = str(last_period + 1)

    y = ordered["amount"].astype(float).values
    if len(y) == 1:
        predicted = float(y[0])
        slope = 0.0
        method = "Single-month baseline"
    else:
        X = np.arange(len(y)).reshape(-1, 1)
        model = LinearRegression()
        model.fit(X, y)
        predicted = max(0.0, float(model.predict([[len(y)]])[0]))
        slope = float(model.coef_[0])
        method = "Linear trend regression"

    last_actual = float(y[-1])
    delta = predicted - last_actual
    pct_change = (delta / last_actual * 100.0) if last_actual > 0 else 0.0

    return {
        "next_month": next_month_str,
        "predicted_amount": round(predicted, 2),
        "last_actual": round(last_actual, 2),
        "delta": round(delta, 2),
        "pct_change": round(pct_change, 1),
        "monthly_slope": round(slope, 2),
        "method": method,
    }
