# KharchaKeeper — Personal Finance & Spend Intelligence

KharchaKeeper is a Python-based personal finance dashboard built with **Streamlit**, **Pandas**, **Plotly**, **Scikit-learn**, and **SQLite**. It ingests bank statement CSVs, categorizes transactions, tracks monthly budgets, detects recurring bills, flags spending anomalies using Machine Learning, and forecasts next-month expenses.

## Features
- **3-Tier CSV Ingestion (`pipeline.py`, `smart_reader.py`, `ai_reader.py`):** Handles standard bank CSVs, messy multi-header exports, and an optional Gemini AI column mapper.
- **SQLite Persistence (`paisa.db`):** Saves uploaded transactions and monthly category budgets across browser sessions.
- **Income, Expense & Savings Analytics (`analyze.py`):** Tracks cash flow, savings rate, daily spending trends, and recurring subscriptions.
- **ML Anomaly Detection & Forecasting (`ml.py`):** Compares `IsolationForest` outlier detection against a `3× median` statistical rule, and predicts next-month spending via Linear Regression.
- **Interactive Fintech UI (`app.py`, `charts.py`):** Sidebar navigation, KPI summary cards, donut/grouped-bar/trend Plotly charts, searchable transaction explorer, and color-coded budget cards.

## Setup & Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. *(Optional)* Copy `.env.example` to `.env` and add your `GEMINI_API_KEY` if you want to enable the AI CSV fallback reader.
3. Launch the app:
   ```bash
   streamlit run app.py
   ```
4. Use **Load Selected Sample** in the sidebar to test immediately with the included CSV datasets.
