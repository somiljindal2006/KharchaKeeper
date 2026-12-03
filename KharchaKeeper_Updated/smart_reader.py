import pandas as pd


def find_header_line(lines):
    """
    Scan the first 50 lines of a CSV to locate the actual header row.
    """
    for i, line in enumerate(lines[:50]):
        line_lower = line.lower()
        if "," in line_lower:
            if ("date" in line_lower or "txn" in line_lower) and (
                "amount" in line_lower
                or "description" in line_lower
                or "balance" in line_lower
            ):
                return i
    return 0


def _clean_numeric_series(series):
    cleaned = (
        series.astype(str)
        .str.replace("₹", "", regex=False)
        .str.replace("Rs.", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def smart_read_csv(filepath):
    """
    Read messy bank statement CSVs by skipping metadata headers and
    normalising single- or dual-column debit/credit formats.
    """
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    header_index = find_header_line(lines)

    try:
        df = pd.read_csv(
            filepath,
            skiprows=header_index,
            on_bad_lines="skip",
            index_col=False,
        )
    except Exception as exc:
        raise ValueError(f"Could not parse the CSV structure: {exc}")

    df.columns = [str(c).strip().lower() for c in df.columns]

    dr_col = next((c for c in df.columns if "dr" in c and "amount" in c), None)
    cr_col = next((c for c in df.columns if "cr" in c and "amount" in c), None)

    if dr_col and cr_col:
        df[dr_col] = _clean_numeric_series(df[dr_col]).fillna(0)
        df[cr_col] = _clean_numeric_series(df[cr_col]).fillna(0)
        df["amount"] = df[dr_col] + df[cr_col]
        df["type"] = df.apply(
            lambda row: "DEBIT"
            if row[dr_col] > 0
            else ("CREDIT" if row[cr_col] > 0 else "UNKNOWN"),
            axis=1,
        )
        df = df.drop(columns=[dr_col, cr_col])

    mapping = {}
    for col in df.columns:
        if any(kw in col for kw in ["date", "time"]):
            mapping[col] = "date"
        elif any(kw in col for kw in ["desc", "narr", "detail", "particular"]):
            mapping[col] = "description"
        elif col == "amount" or any(kw in col for kw in ["value", "price"]):
            mapping[col] = "amount"
        elif any(kw in col for kw in ["type", "dr/cr", "direction"]):
            mapping[col] = "type"

    df = df.rename(columns=mapping)

    if "balance" in df.columns:
        df["balance"] = (
            df["balance"].astype(str).str.replace(r"[^\d.]", "", regex=True)
        )
        df["balance"] = pd.to_numeric(df["balance"], errors="coerce")

    if "description" not in df.columns:
        df["description"] = "Unknown Transaction"

    return df
