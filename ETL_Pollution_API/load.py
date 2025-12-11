import os
import pandas as pd
import numpy as np
from supabase import create_client, Client
from dotenv import load_dotenv
import time

# -----------------------------
# Load environment variables
# -----------------------------
load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)


# -----------------------------
# Helper: Convert one row
# -----------------------------
def convert_record(row):
    record = {}

    for col, val in row.items():

        # Convert timestamps → ISO strings
        if col == "time" and val not in (None, np.nan):
            val = pd.to_datetime(val).isoformat()

        # Replace NaN → None
        if isinstance(val, float) and np.isnan(val):
            val = None

        record[col] = val

    return record


# -----------------------------
# Helper: Insert one batch
# -----------------------------
def batch_insert(table_name, batch):
    retries = 0
    max_retries = 2

    while retries <= max_retries:
        try:
            supabase.table(table_name).insert(batch).execute()
            return True

        except Exception as e:
            print(f"Batch insert failed (attempt {retries+1}): {e}")
            retries += 1
            time.sleep(1.2)

    return False


# -----------------------------
# MAIN LOAD FUNCTION
# -----------------------------
def load_air_quality(csv_path):
    df = pd.read_csv(csv_path)

    # Allowed Supabase table columns
    allowed_cols = [
        "city", "time", "pm10", "pm2_5", "carbon_monoxide",
        "nitrogen_dioxide", "sulphur_dioxide", "ozone", "uv_index",
        "aqi_category", "severity_score", "risk_flag", "hour"
    ]

    # Keep only columns present in your CSV
    existing_cols = [col for col in allowed_cols if col in df.columns]
    print("Using columns:", existing_cols)

    df = df[existing_cols]

    # Convert NaN → None
    df = df.where(pd.notnull(df), None)

    # Convert datetime → ISO format
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"]).dt.strftime("%Y-%m-%dT%H:%M:%S")

    # Create list of records
    records = [convert_record(row) for _, row in df.iterrows()]

    total_rows = len(records)
    success_rows = 0
    batch_size = 200

    print(f"\nLoading {total_rows} records into Supabase...\n")

    # Batch insert loop
    for i in range(0, total_rows, batch_size):
        batch = records[i:i + batch_size]
        ok = batch_insert("air_quality_data", batch)

        if ok:
            success_rows += len(batch)
        else:
            print(f"❌ Failed batch starting at row {i}")

    # Summary
    print("\n-----------------------------")
    print("LOAD SUMMARY")
    print("-----------------------------")
    print(f"Total rows:      {total_rows}")
    print(f"Inserted rows:   {success_rows}")
    print(f"Failed rows:     {total_rows - success_rows}")
    print("-----------------------------\n")

    return success_rows


# -----------------------------
# Run Loader
# -----------------------------
if __name__ == "__main__":
    csv_file = "data/staged/air_quality_transformed.csv"
    load_air_quality(csv_file)