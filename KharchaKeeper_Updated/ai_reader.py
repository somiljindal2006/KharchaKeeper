import json
import os
import pandas as pd
from dotenv import load_dotenv


def read_with_ai(filepath):
    """
    Fallback CSV reader using Gemini to map non-standard bank statement columns.
    Requires GEMINI_API_KEY in the environment or a local .env file.
    """
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY not found. Add it to a .env file to enable AI CSV parsing."
        )

    from google import genai

    client = genai.Client(api_key=api_key)

    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            raw_text = f.read(3000)
    except Exception as exc:
        raise ValueError(f"Could not read file to send to AI: {exc}")

    prompt = f"""
You are an expert data engineer. I have a bank statement CSV that may have metadata at the top and non-standard column names.

Here is the raw text of the first few lines:
---
{raw_text}
---

Identify the exact column names (as they appear in the raw text) corresponding to:
1. "date" (e.g. Txn Date, Date, Value Date)
2. "description" (e.g. Description, Narration, Particulars)
3. "amount" (e.g. Amount, Value, Dr Amount, Cr Amount)
4. "type" (e.g. Dr/Cr, Type, Debit/Credit)

RULES:
- If there are SEPARATE columns for Debit (Dr) and Credit (Cr), map them to "dr_amount" and "cr_amount".
- Return ONLY a valid JSON dictionary with no markdown code fences.
"""

    try:
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt,
        )
        clean_json = (
            response.text.strip().replace("```json", "").replace("```", "").strip()
        )
        mapping = json.loads(clean_json)
    except Exception as exc:
        raise ValueError(f"AI failed to understand the file structure: {exc}")

    if not mapping:
        raise ValueError("AI returned an empty column mapping.")

    first_col_name = list(mapping.keys())[0]
    skip_rows = 0
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            if first_col_name.lower() in line.lower():
                skip_rows = i
                break

    try:
        df = pd.read_csv(filepath, skiprows=skip_rows, on_bad_lines="skip")
    except Exception as exc:
        raise ValueError(f"Pandas could not parse the CSV after AI mapping: {exc}")

    actual_mapping = {k: v for k, v in mapping.items() if k in df.columns}
    df = df.rename(columns=actual_mapping)

    if "dr_amount" in df.columns and "cr_amount" in df.columns:
        df["dr_amount"] = pd.to_numeric(
            df["dr_amount"].astype(str).str.replace(",", "", regex=False),
            errors="coerce",
        ).fillna(0)
        df["cr_amount"] = pd.to_numeric(
            df["cr_amount"].astype(str).str.replace(",", "", regex=False),
            errors="coerce",
        ).fillna(0)
        df["amount"] = df["dr_amount"] + df["cr_amount"]
        df["type"] = df.apply(
            lambda x: "DEBIT" if x["dr_amount"] > 0 else "CREDIT", axis=1
        )
        df = df.drop(columns=["dr_amount", "cr_amount"])

    if "balance" in df.columns:
        df["balance"] = (
            df["balance"].astype(str).str.replace(r"[^\d.]", "", regex=True)
        )
        df["balance"] = pd.to_numeric(df["balance"], errors="coerce")

    return df
