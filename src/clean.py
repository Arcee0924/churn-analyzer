import pandas as pd

REQUIRED_COLUMNS = ["tenure", "Contract", "MonthlyCharges", "TotalCharges",]

def validate_columns(df):
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

def quality_report(df):
    return {
        "rows": len(df),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_values": df.isna().sum()[df.isna().sum() > 0].to_dict(),
    }

def clean_data(df):
    df = df.copy()
    validate_columns(df)

    # remove duplicates and the ID column (it carries no pattern)
    df = df.drop_duplicates()
    if "customerID" in df.columns:
        df = df.drop(columns="customerID")

    # TotalCharges is stored as text with blanks: convert to numbers
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # fill missing TotalCharges with 0 (these are brand-new customers with tenure 0)
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    # target as 1/0
    if "Churn" in df.columns:
        df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    return df


if __name__ == "__main__":
    import sqlite3
    conn = sqlite3.connect("data/churn.db")
    raw_df = pd.read_sql("SELECT * FROM customers", conn)
    conn.close()

    print("Before cleaning:", quality_report(raw_df))
    cleaned_df = clean_data(raw_df)
    print("After cleaning:", quality_report(cleaned_df))
    print("TotalCharges dtype:", cleaned_df["TotalCharges"].dtype)

