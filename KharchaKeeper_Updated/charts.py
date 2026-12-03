import plotly.express as px
import plotly.graph_objects as go

PALETTE = [
    "#0F766E",
    "#0284C7",
    "#6366F1",
    "#F59E0B",
    "#EC4899",
    "#10B981",
    "#8B5CF6",
    "#EF4444",
    "#14B8A6",
    "#64748B",
]

LAYOUT_DEFAULTS = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, system-ui, sans-serif", color="#0F172A", size=13),
    margin=dict(t=48, b=24, l=16, r=16),
)


def pie_by_category(cat_df):
    total = float(cat_df["amount"].sum()) if not cat_df.empty else 0.0
    fig = px.pie(
        cat_df,
        names="category",
        values="amount",
        hole=0.58,
        color_discrete_sequence=PALETTE,
        title="Spending by Category",
    )
    fig.update_traces(
        textposition="inside",
        textinfo="percent+label",
        hovertemplate="<b>%{label}</b><br>₹%{value:,.0f} (%{percent})<extra></extra>",
    )
    fig.add_annotation(
        text=f"<b>₹{total:,.0f}</b><br><span style='font-size:11px;color:#64748B'>Total Spend</span>",
        x=0.5,
        y=0.5,
        font=dict(size=16, color="#0F172A"),
        showarrow=False,
    )
    fig.update_layout(**LAYOUT_DEFAULTS, showlegend=False)
    return fig


def bar_by_month(monthly_df):
    fig = px.bar(
        monthly_df,
        x="month",
        y="amount",
        title="Monthly Spending",
        color_discrete_sequence=["#0F766E"],
    )
    fig.update_traces(
        hovertemplate="<b>%{x}</b><br>₹%{y:,.0f}<extra></extra>",
        marker_line_width=0,
    )
    fig.update_layout(
        **LAYOUT_DEFAULTS,
        xaxis_title="",
        yaxis_title="Amount (₹)",
        yaxis=dict(gridcolor="#E2E8F0", tickprefix="₹"),
    )
    return fig


def bar_income_vs_expense(cashflow_df):
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Income",
            x=cashflow_df["month"],
            y=cashflow_df["income"],
            marker_color="#10B981",
            hovertemplate="<b>%{x}</b><br>Income: ₹%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Expense",
            x=cashflow_df["month"],
            y=cashflow_df["expense"],
            marker_color="#0F766E",
            hovertemplate="<b>%{x}</b><br>Expense: ₹%{y:,.0f}<extra></extra>",
        )
    )
    fig.update_layout(
        **LAYOUT_DEFAULTS,
        barmode="group",
        title="Monthly Income vs. Expense",
        xaxis_title="",
        yaxis_title="Amount (₹)",
        yaxis=dict(gridcolor="#E2E8F0", tickprefix="₹"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def daily_trend_chart(daily_df):
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            name="Daily Spend",
            x=daily_df["date"],
            y=daily_df["amount"],
            mode="lines",
            line=dict(color="rgba(2, 132, 199, 0.35)", width=1.5),
            fill="tozeroy",
            fillcolor="rgba(2, 132, 199, 0.08)",
            hovertemplate="%{x|%d %b %Y}<br>Spend: ₹%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            name="7-Day Avg",
            x=daily_df["date"],
            y=daily_df["rolling_7d"],
            mode="lines",
            line=dict(color="#0F766E", width=2.5),
            hovertemplate="%{x|%d %b %Y}<br>7-Day Avg: ₹%{y:,.0f}<extra></extra>",
        )
    )
    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title="Daily Spending Trend & 7-Day Moving Average",
        xaxis_title="",
        yaxis_title="Amount (₹)",
        yaxis=dict(gridcolor="#E2E8F0", tickprefix="₹"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def forecast_chart(monthly_df, forecast_info):
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            name="Actual Spend",
            x=monthly_df["month"],
            y=monthly_df["amount"],
            mode="lines+markers",
            line=dict(color="#0F766E", width=3),
            marker=dict(size=8),
            hovertemplate="<b>%{x}</b><br>Actual: ₹%{y:,.0f}<extra></extra>",
        )
    )
    if forecast_info and not monthly_df.empty:
        fig.add_trace(
            go.Scatter(
                name="Next-Month Forecast",
                x=[monthly_df["month"].iloc[-1], forecast_info["next_month"]],
                y=[monthly_df["amount"].iloc[-1], forecast_info["predicted_amount"]],
                mode="lines+markers",
                line=dict(color="#F59E0B", width=3, dash="dash"),
                marker=dict(size=10, symbol="diamond"),
                hovertemplate="<b>%{x}</b><br>Forecast: ₹%{y:,.0f}<extra></extra>",
            )
        )
    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title="Monthly Spend Trajectory & Next-Month Forecast",
        xaxis_title="",
        yaxis_title="Amount (₹)",
        yaxis=dict(gridcolor="#E2E8F0", tickprefix="₹"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig
