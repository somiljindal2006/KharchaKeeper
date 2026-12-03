import os
import tempfile
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

from analyze import (
    CATEGORY_RULES,
    categorize,
    category_summary,
    credit_only,
    debit_only,
    detect_recurring_transactions,
    daily_spending_trend,
    monthly_cashflow,
    monthly_summary,
)
from charts import (
    bar_by_month,
    bar_income_vs_expense,
    daily_trend_chart,
    forecast_chart,
    pie_by_category,
)
from ml import (
    detect_anomalies,
    detect_anomalies_statistical,
    explain_anomaly,
    forecast_next_month,
)
from pipeline import (
    clean_dataframe,
    clear_db,
    load_budgets,
    load_from_db,
    save_budgets,
    save_to_db,
)

BASE_DIR = Path(__file__).resolve().parent

SAMPLE_FILES = {
    "Synthetic 500 Transactions (Full Demo)": BASE_DIR / "kharchakeeper_synthetic_transactions_500.csv",
    "Sample Bank Statement 1": BASE_DIR / "sample_bank_statement.csv",
    "Sample Bank Statement 2": BASE_DIR / "sample_bank_statement_2.csv",
}

if "session_id" not in st.session_state:
    st.session_state["session_id"] = uuid.uuid4().hex

SESSION_DB_PATH = Path(tempfile.gettempdir()) / f"kharchakeeper_{st.session_state['session_id']}.db"

st.set_page_config(
    page_title="KharchaKeeper | Personal Finance & Spend Intelligence",
    page_icon="₹",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# Professional Fintech CSS Styling
# ------------------------------------------------------------------
st.markdown(
    """
<style>
    /* Main canvas & typography */
    .stApp {
        background-color: #F8FAFC;
        color: #0F172A;
    }
    section[data-testid="stSidebar"] {
        background-color: #0F172A;
        color: #F8FAFC;
    }
    section[data-testid="stSidebar"] * {
        color: #E2E8F0;
    }
    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stRadio label,
    section[data-testid="stSidebar"] .stFileUploader label {
        color: #CBD5E1 !important;
        font-weight: 500;
    }
    section[data-testid="stSidebar"] button {
        background-color: #1E293B !important;
        border: 1px solid #334155 !important;
        color: #F8FAFC !important;
        border-radius: 8px !important;
    }
    section[data-testid="stSidebar"] button:hover {
        border-color: #14B8A6 !important;
        color: #5EEAD4 !important;
    }

    /* Hero banner */
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #134E4A 100%);
        padding: 1.5rem 2rem;
        border-radius: 16px;
        color: #FFFFFF;
        margin-bottom: 1.25rem;
        box-shadow: 0 4px 20px rgba(15, 23, 42, 0.12);
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 0.95rem;
        color: #CBD5E1;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }

    /* KPI cards */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.82rem;
        color: #0F766E;
        margin-top: 0.3rem;
        font-weight: 500;
    }
    .kpi-sub.warn {
        color: #D97706;
    }
    .kpi-sub.danger {
        color: #DC2626;
    }

    /* Budget & Insight cards */
    .card-box {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
    }
    .progress-track {
        width: 100%;
        height: 10px;
        background: #E2E8F0;
        border-radius: 999px;
        overflow: hidden;
        margin: 0.55rem 0;
    }
    .progress-fill {
        height: 100%;
        border-radius: 999px;
    }
    .badge {
        display: inline-block;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .badge-ok { background: #DCFCE7; color: #166534; }
    .badge-warn { background: #FEF3C7; color: #92400E; }
    .badge-danger { background: #FEE2E2; color: #991B1B; }
</style>
""",
    unsafe_allow_html=True,
)


def _prepare_transactions(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    if "category" in df.columns and df["category"].notna().any():
        df["category"] = df["category"].fillna("Other").astype(str)
    else:
        df["category"] = df["description"].apply(categorize)
    return df


def _apply_anomaly_detection(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    spends = debit_only(df)
    if mode == "ML (Isolation Forest)":
        spends = detect_anomalies(spends)
    else:
        spends = detect_anomalies_statistical(spends)

    out = df.copy()
    out["is_anomaly"] = spends["is_anomaly"].reindex(out.index, fill_value=False)
    out["anomaly_score"] = spends["anomaly_score"].reindex(out.index, fill_value=0.0)
    return out


def _render_kpi_card(label: str, value: str, sub: str = "", sub_cls: str = ""):
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub {sub_cls}">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------
# Sidebar: Navigation, Data Loading & Persistence
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ₹ KharchaKeeper")
    st.caption("Personal Finance & Spend Intelligence")
    st.markdown("---")

    page = st.radio(
        "Navigation",
        ["Overview", "Transactions", "Budgets", "Insights & ML"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("### Data Source")
    uploaded_file = st.file_uploader("Upload bank statement (CSV)", type=["csv"])

    sample_choice = st.selectbox(
        "Or try a sample statement",
        ["— Select a demo CSV —"] + list(SAMPLE_FILES.keys()),
    )
    if st.button("Load Selected Sample", use_container_width=True):
        if sample_choice in SAMPLE_FILES and SAMPLE_FILES[sample_choice].exists():
            loaded_df = _prepare_transactions(clean_dataframe(SAMPLE_FILES[sample_choice]))
            save_to_db(loaded_df, db_path=SESSION_DB_PATH)
            st.session_state["df"] = loaded_df
            st.session_state["source_name"] = sample_choice
            st.rerun()

    if uploaded_file is not None:
        file_sig = f"{uploaded_file.name}_{uploaded_file.size}"
        if st.session_state.get("uploaded_sig") != file_sig:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name
            try:
                loaded_df = _prepare_transactions(clean_dataframe(tmp_path))
                save_to_db(loaded_df, db_path=SESSION_DB_PATH)
                st.session_state["df"] = loaded_df
                st.session_state["uploaded_sig"] = file_sig
                st.session_state["source_name"] = uploaded_file.name
            except Exception as exc:
                st.error(f"Could not read file: {exc}")
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

    # Restore from SQLite if session state is empty
    if "df" not in st.session_state:
        db_df = load_from_db(db_path=SESSION_DB_PATH)
        if not db_df.empty:
            st.session_state["df"] = _prepare_transactions(db_df)
            st.session_state["source_name"] = "Current Session Database"

    st.markdown("---")
    anomaly_mode = st.selectbox(
        "Anomaly Detection Engine",
        ["ML (Isolation Forest)", "Statistical (3× Median)"],
    )

    if st.button("Clear Saved Data", use_container_width=True):
        clear_db(db_path=SESSION_DB_PATH)
        for key in ["df", "uploaded_sig", "source_name"]:
            st.session_state.pop(key, None)
        st.rerun()


# ------------------------------------------------------------------
# Hero Header
# ------------------------------------------------------------------
source_label = st.session_state.get("source_name", "No statement loaded")
st.markdown(
    f"""
    <div class="hero-banner">
        <p class="hero-title">KharchaKeeper Dashboard</p>
        <p class="hero-subtitle">Active dataset: <b>{source_label}</b> · Private per-session SQLite workspace</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if "df" not in st.session_state or st.session_state["df"].empty:
    st.info(
        "Upload a bank statement CSV in the sidebar or click **Load Selected Sample** to explore the dashboard."
    )
    st.stop()

raw_df = st.session_state["df"]
df = _apply_anomaly_detection(raw_df, anomaly_mode)
spends = debit_only(df)
incomes = credit_only(df)

# Sidebar global month filter
all_months = sorted(df["date"].dt.to_period("M").astype(str).unique().tolist())
with st.sidebar:
    st.markdown("### Global Filter")
    selected_months = st.multiselect(
        "Months",
        options=all_months,
        default=all_months,
    )

if selected_months:
    df_view = df[df["date"].dt.to_period("M").astype(str).isin(selected_months)].copy()
else:
    df_view = df.copy()

spends_view = debit_only(df_view)
incomes_view = credit_only(df_view)

# ==================================================================
# PAGE 1: OVERVIEW
# ==================================================================
if page == "Overview":
    total_income = float(incomes_view["amount"].sum()) if not incomes_view.empty else 0.0
    total_spent = float(spends_view["amount"].sum()) if not spends_view.empty else 0.0
    net_savings = total_income - total_spent
    savings_rate = (net_savings / total_income * 100.0) if total_income > 0 else 0.0
    unusual_count = int(spends_view["is_anomaly"].sum()) if not spends_view.empty else 0

    category_totals = category_summary(spends_view)
    monthly_totals = monthly_summary(spends_view)
    cashflow_df = monthly_cashflow(df_view)

    top_cat = category_totals.iloc[0]["category"] if not category_totals.empty else "—"
    top_cat_amt = float(category_totals.iloc[0]["amount"]) if not category_totals.empty else 0.0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        _render_kpi_card(
            "Total Income",
            f"₹{total_income:,.0f}",
            f"{len(incomes_view)} credit entries",
        )
    with k2:
        _render_kpi_card(
            "Total Spent",
            f"₹{total_spent:,.0f}",
            f"Top: {top_cat} (₹{top_cat_amt:,.0f})",
        )
    with k3:
        sub_cls = "danger" if net_savings < 0 else ""
        _render_kpi_card(
            "Net Savings",
            f"₹{net_savings:,.0f}",
            f"{savings_rate:.1f}% savings rate" if total_income > 0 else "No credits in range",
            sub_cls=sub_cls,
        )
    with k4:
        _render_kpi_card(
            "Flagged Anomalies",
            f"{unusual_count}",
            f"Engine: {anomaly_mode.split()[0]}",
            sub_cls="warn" if unusual_count > 0 else "",
        )

    st.markdown("<br>", unsafe_allow_html=True)

    if spends_view.empty:
        st.info("No debit transactions in the selected months.")
    else:
        c1, c2 = st.columns([1, 1.25])
        with c1:
            st.plotly_chart(pie_by_category(category_totals), use_container_width=True)
        with c2:
            if total_income > 0:
                st.plotly_chart(bar_income_vs_expense(cashflow_df), use_container_width=True)
            else:
                st.plotly_chart(bar_by_month(monthly_totals), use_container_width=True)

        daily_df = daily_spending_trend(spends_view)
        if not daily_df.empty:
            st.plotly_chart(daily_trend_chart(daily_df), use_container_width=True)

# ==================================================================
# PAGE 2: TRANSACTIONS
# ==================================================================
elif page == "Transactions":
    st.subheader("Transaction Explorer")

    f1, f2, f3, f4 = st.columns([1.4, 1, 1, 0.8])
    search_text = f1.text_input("Search description", placeholder="e.g., Zomato, Rent, UPI...")
    cat_options = sorted(df_view["category"].dropna().astype(str).unique().tolist())
    selected_cats = f2.multiselect("Category", cat_options, default=cat_options)
    txn_type = f3.selectbox("Type", ["All", "DEBIT", "CREDIT"])
    only_anomalies = f4.checkbox("Anomalies only")

    filtered = df_view[df_view["category"].astype(str).isin(selected_cats)].copy()
    if txn_type != "All":
        filtered = filtered[filtered["type"].astype(str).str.upper() == txn_type]
    if search_text:
        filtered = filtered[
            filtered["description"].astype(str).str.contains(
                search_text, case=False, na=False, regex=False
            )
        ]
    if only_anomalies:
        filtered = filtered[filtered["is_anomaly"]]

    filtered = filtered.sort_values("date", ascending=False).reset_index(drop=True)
    st.caption(f"Showing {len(filtered)} of {len(df_view)} transactions.")

    display_df = filtered.copy()
    display_df["date"] = display_df["date"].dt.strftime("%Y-%m-%d")
    display_df["status"] = display_df["is_anomaly"].map({True: "Flagged", False: "Normal"})

    cols_to_show = [c for c in ["date", "description", "category", "type", "amount", "balance", "status"] if c in display_df.columns]
    st.dataframe(
        display_df[cols_to_show],
        use_container_width=True,
        hide_index=True,
        column_config={
            "amount": st.column_config.NumberColumn("Amount", format="₹%.2f"),
            "balance": st.column_config.NumberColumn("Balance", format="₹%.2f"),
        },
    )

    col_dl, col_recat = st.columns([1, 2])
    with col_dl:
        st.download_button(
            "Download Filtered CSV",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="kharchakeeper_filtered.csv",
            mime="text/csv",
            disabled=filtered.empty,
            use_container_width=True,
        )

    with st.expander("Re-categorize a merchant or description"):
        if not filtered.empty:
            desc_choices = sorted(filtered["description"].unique().tolist())
            target_desc = st.selectbox("Select description", desc_choices)
            all_cats = sorted(set(CATEGORY_RULES.keys()) | {"Other", "Health"})
            new_cat = st.selectbox("Assign category", all_cats)
            if st.button("Update Category & Save to Database"):
                updated = st.session_state["df"].copy()
                updated.loc[updated["description"] == target_desc, "category"] = new_cat
                st.session_state["df"] = updated
                save_to_db(updated, db_path=SESSION_DB_PATH)
                st.success(f"Updated '{target_desc}' to {new_cat} and saved to SQLite.")
                st.rerun()

# ==================================================================
# PAGE 3: BUDGETS
# ==================================================================
elif page == "Budgets":
    st.subheader("Monthly Category Budgets")
    if spends.empty:
        st.info("No debit transactions available to track budgets.")
        st.stop()

    budget_month = st.selectbox("Select month to track", sorted(all_months, reverse=True))
    month_spends = spends[spends["date"].dt.to_period("M").astype(str) == budget_month]
    month_totals = category_summary(month_spends)
    spent_map = {row["category"]: float(row["amount"]) for _, row in month_totals.iterrows()}

    saved_budgets = load_budgets(db_path=SESSION_DB_PATH)
    categories_to_budget = sorted(set(spent_map.keys()) | set(saved_budgets.keys()))

    total_budget = sum(saved_budgets.get(c, 5000.0) for c in categories_to_budget)
    total_month_spent = sum(spent_map.values())
    overall_ratio = (total_month_spent / total_budget) if total_budget > 0 else 0.0

    b1, b2, b3 = st.columns(3)
    with b1:
        _render_kpi_card("Monthly Budget", f"₹{total_budget:,.0f}", f"For {budget_month}")
    with b2:
        _render_kpi_card("Spent So Far", f"₹{total_month_spent:,.0f}", f"{overall_ratio:.0%} of total limit")
    with b3:
        rem = total_budget - total_month_spent
        _render_kpi_card(
            "Remaining",
            f"₹{rem:,.0f}",
            "Over budget" if rem < 0 else "On track",
            sub_cls="danger" if rem < 0 else "",
        )

    st.markdown("<br>", unsafe_allow_html=True)

    updated_budgets = dict(saved_budgets)
    cols = st.columns(2)
    for idx, cat in enumerate(categories_to_budget):
        spent = spent_map.get(cat, 0.0)
        default_val = float(saved_budgets.get(cat, 5000.0))
        with cols[idx % 2]:
            limit = st.number_input(
                f"{cat} Monthly Limit (₹)",
                min_value=0.0,
                value=default_val,
                step=500.0,
                key=f"budget_input_{cat}",
            )
            updated_budgets[cat] = limit
            ratio = (spent / limit) if limit > 0 else 0.0
            pct_width = min(ratio * 100.0, 100.0)
            if ratio > 1.0:
                color = "#DC2626"
                badge = f"<span class='badge badge-danger'>Over by ₹{spent - limit:,.0f}</span>"
            elif ratio >= 0.8:
                color = "#D97706"
                badge = f"<span class='badge badge-warn'>{ratio:.0%} used</span>"
            else:
                color = "#10B981"
                badge = f"<span class='badge badge-ok'>{ratio:.0%} used</span>"

            st.markdown(
                f"""
                <div class="card-box">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <b>{cat}</b>
                        {badge}
                    </div>
                    <div class="progress-track">
                        <div class="progress-fill" style="width:{pct_width:.1f}%;background:{color};"></div>
                    </div>
                    <div style="font-size:0.84rem;color:#475569;">
                        ₹{spent:,.0f} spent of ₹{limit:,.0f}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if st.button("Save All Budgets to Database", type="primary"):
        save_budgets(updated_budgets, db_path=SESSION_DB_PATH)
        st.success("Budgets saved for this session.")

# ==================================================================
# PAGE 4: INSIGHTS & ML
# ==================================================================
elif page == "Insights & ML":
    st.subheader("AI & Statistical Spending Insights")
    if spends_view.empty:
        st.info("No debit transactions available for insights.")
        st.stop()

    monthly_totals = monthly_summary(spends_view)
    forecast_info = forecast_next_month(monthly_totals)

    # 1. Next-Month Forecast
    st.markdown("### Next-Month Spend Forecast")
    if forecast_info:
        f1, f2, f3 = st.columns(3)
        with f1:
            _render_kpi_card(
                f"Forecast ({forecast_info['next_month']})",
                f"₹{forecast_info['predicted_amount']:,.0f}",
                forecast_info["method"],
            )
        with f2:
            _render_kpi_card(
                "Last Month Actual",
                f"₹{forecast_info['last_actual']:,.0f}",
                monthly_totals["month"].iloc[-1],
            )
        with f3:
            delta = forecast_info["delta"]
            direction = "increase" if delta >= 0 else "decrease"
            _render_kpi_card(
                "Projected Change",
                f"₹{abs(delta):,.0f}",
                f"{abs(forecast_info['pct_change']):.1f}% {direction}",
                sub_cls="warn" if delta > 0 else "",
            )
        st.plotly_chart(forecast_chart(monthly_totals, forecast_info), use_container_width=True)

    # 2. Recurring & Subscriptions
    st.markdown("### Recurring Bills & Subscriptions")
    recurring_df = detect_recurring_transactions(df)
    if recurring_df.empty:
        st.info("No recurring merchants detected yet (requires at least 2 months of data).")
    else:
        est_monthly = float(recurring_df["avg_amount"].sum())
        st.caption(
            f"Detected **{len(recurring_df)}** recurring commitments totaling roughly **₹{est_monthly:,.0f}/month**."
        )
        st.dataframe(
            recurring_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "avg_amount": st.column_config.NumberColumn("Avg Amount", format="₹%.2f"),
            },
        )

    # 3. Anomaly Detection Comparison
    st.markdown(f"### Unusual Transactions ({anomaly_mode})")
    anomalies = spends_view[spends_view["is_anomaly"]].sort_values("amount", ascending=False)
    if anomalies.empty:
        st.success("No unusual transactions flagged under the current detection engine.")
    else:
        st.caption("Statistical/ML flags for review—not fraud determinations.")
        for _, row in anomalies.head(12).iterrows():
            explanation = explain_anomaly(row, spends_view)
            st.warning(
                f"**{row['date'].strftime('%Y-%m-%d')}** · {row['description']} — {explanation}"
            )
