# etl_analysis.py

import os
import time
import logging
from dotenv import load_dotenv
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from supabase import create_client, Client

# -----------------------------
# Setup
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
PLOTS_DIR = os.path.join(PROCESSED_DIR, "plots")
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

# Logging
LOG_DIR = os.path.join(BASE_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    filename=os.path.join(LOG_DIR, "etl_analysis.log"),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

# Load env and init supabase
load_dotenv()
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    raise RuntimeError("Supabase credentials missing. Set SUPABASE_URL and SUPABASE_KEY in .env")

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# -----------------------------
# Helper: fetch all rows from table
# -----------------------------
def fetch_table(table_name: str) -> pd.DataFrame:
    """
    Fetch all rows from Supabase table into a pandas DataFrame.
    """
    logging.info(f"Fetching table {table_name} from Supabase")
    # Use a single select; if huge datasets need pagination, implement here
    resp = supabase.table(table_name).select("*").execute()
    # supabase client returns response with .data or dict
    rows = None
    try:
        rows = resp.data  # typical
    except Exception:
        try:
            rows = resp.get("data")
        except Exception:
            rows = None

    if rows is None:
        # Try treating resp as dict-like
        if isinstance(resp, dict):
            rows = resp.get("data", [])
        else:
            raise RuntimeError("Unexpected response from Supabase client while fetching data.")

    df = pd.DataFrame(rows)
    logging.info(f"Fetched {len(df)} rows from {table_name}")
    return df

# -----------------------------
# Analysis functions
# -----------------------------
def prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and prepare DataFrame:
    - Ensure time is datetime
    - Convert numeric columns
    - Ensure column names expected by downstream
    """
    if df.empty:
        return df

    # Standardize column names to lower-case (if not already)
    df.columns = [c.lower() for c in df.columns]

    # Convert time
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], errors="coerce")
    else:
        logging.warning("'time' column not found in data")

    # Numeric columns that we care about
    numeric_cols = [
        "pm2_5", "pm10", "ozone", "sulphur_dioxide",
        "nitrogen_dioxide", "carbon_monoxide", "uv_index", "severity_score", "hour"
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # risk flag / aqi_category ensure lower-case names
    if "risk_flag" in df.columns:
        df["risk_flag"] = df["risk_flag"].astype(str)
    elif "risk" in df.columns:
        # sometimes column named 'risk' in transformed CSV
        df = df.rename(columns={"risk": "risk_flag"})

    if "aqi_category" in df.columns:
        df["aqi_category"] = df["aqi_category"].astype(str)

    # city lower-case/capitalization cleanup
    if "city" in df.columns:
        df["city"] = df["city"].astype(str)

    return df

def compute_kpis(df: pd.DataFrame) -> dict:
    """
    Compute KPI metrics:
    - City with highest average PM2.5
    - City with the highest average severity_score
    - Percentage of High/Moderate/Low risk hours (global)
    - Hour of day with worst AQI (highest average pm2_5)
    Returns metrics as a dict
    """
    metrics = {}
    if df.empty:
        logging.warning("Empty dataframe received for KPI computation")
        return metrics

    # City with highest average PM2.5
    if "pm2_5" in df.columns:
        avg_pm25_by_city = df.groupby("city", dropna=False)["pm2_5"].mean().dropna()
        if not avg_pm25_by_city.empty:
            top_city_pm25 = avg_pm25_by_city.idxmax()
            metrics["city_highest_avg_pm2_5"] = top_city_pm25
            metrics["city_highest_avg_pm2_5_value"] = float(avg_pm25_by_city.max())
        else:
            metrics["city_highest_avg_pm2_5"] = None
            metrics["city_highest_avg_pm2_5_value"] = None
    else:
        metrics["city_highest_avg_pm2_5"] = None
        metrics["city_highest_avg_pm2_5_value"] = None

    # City with highest average severity_score
    if "severity_score" in df.columns:
        avg_severity_by_city = df.groupby("city", dropna=False)["severity_score"].mean().dropna()
        if not avg_severity_by_city.empty:
            top_city_severity = avg_severity_by_city.idxmax()
            metrics["city_highest_avg_severity"] = top_city_severity
            metrics["city_highest_avg_severity_value"] = float(avg_severity_by_city.max())
        else:
            metrics["city_highest_avg_severity"] = None
            metrics["city_highest_avg_severity_value"] = None
    else:
        metrics["city_highest_avg_severity"] = None
        metrics["city_highest_avg_severity_value"] = None

    # Percentage of High/Moderate/Low risk hours (global)
    if "risk_flag" in df.columns:
        risk_counts = df["risk_flag"].value_counts(dropna=False)
        total = risk_counts.sum()
        def pct(name):
            return float(risk_counts.get(name, 0) / total * 100) if total > 0 else 0.0
        metrics["pct_high_risk_hours"] = pct("High Risk")
        metrics["pct_moderate_risk_hours"] = pct("Moderate Risk")
        metrics["pct_low_risk_hours"] = pct("Low Risk")
    else:
        metrics["pct_high_risk_hours"] = None
        metrics["pct_moderate_risk_hours"] = None
        metrics["pct_low_risk_hours"] = None

    # Hour of day with worst AQI (highest average pm2_5)
    if "time" in df.columns and "pm2_5" in df.columns:
        # Extract hour
        df["hour_of_day_for_aqi"] = df["time"].dt.hour
        by_hour = df.groupby("hour_of_day_for_aqi")["pm2_5"].mean().dropna()
        if not by_hour.empty:
            worst_hour = int(by_hour.idxmax())
            metrics["worst_aqi_hour_of_day"] = worst_hour
            metrics["worst_aqi_hour_avg_pm2_5"] = float(by_hour.max())
        else:
            metrics["worst_aqi_hour_of_day"] = None
            metrics["worst_aqi_hour_avg_pm2_5"] = None
    else:
        metrics["worst_aqi_hour_of_day"] = None
        metrics["worst_aqi_hour_avg_pm2_5"] = None

    return metrics

# -----------------------------
# Reporting & Exports
# -----------------------------
def save_summary_metrics(metrics: dict, out_path: str):
    """
    Save metrics dict into a small CSV for easy reading
    """
    rows = [{"metric": k, "value": v} for k, v in metrics.items()]
    pd.DataFrame(rows).to_csv(out_path, index=False)
    logging.info(f"Saved summary metrics to {out_path}")

def save_city_risk_distribution(df: pd.DataFrame, out_path: str):
    """
    For each city compute distribution (counts & percentages) of risk_flag
    """
    if "city" not in df.columns or "risk_flag" not in df.columns:
        logging.warning("City or risk_flag column missing, cannot build city risk distribution")
        pd.DataFrame().to_csv(out_path, index=False)
        return

    pivot = (
        df.groupby(["city", "risk_flag"])
        .size()
        .rename("count")
        .reset_index()
    )
    # compute percentage per city
    total_by_city = pivot.groupby("city")["count"].sum().rename("total").reset_index()
    pivot = pivot.merge(total_by_city, on="city")
    pivot["percent"] = pivot["count"] / pivot["total"] * 100

    pivot.to_csv(out_path, index=False)
    logging.info(f"Saved city risk distribution to {out_path}")

def save_pollution_trends(df: pd.DataFrame, out_path: str):
    """
    Save time->pm2_5,pm10,ozone per city in long form
    """
    needed = ["city", "time", "pm2_5", "pm10", "ozone"]
    existing = [c for c in needed if c in df.columns]
    if not existing:
        logging.warning("No required columns for pollution trends")
        pd.DataFrame().to_csv(out_path, index=False)
        return

    trends = df[[c for c in needed if c in df.columns]].copy()
    # ensure sorted
    trends = trends.sort_values(["city", "time"])
    trends.to_csv(out_path, index=False)
    logging.info(f"Saved pollution trends to {out_path}")

# -----------------------------
# Visualizations (matplotlib)
# -----------------------------
def plot_histogram_pm25(df: pd.DataFrame, out_file: str):
    if "pm2_5" not in df.columns:
        logging.warning("pm2_5 missing; cannot plot histogram")
        return
    plt.figure(figsize=(8,6))
    plt.hist(df["pm2_5"].dropna(), bins=30)
    plt.xlabel("PM2.5")
    plt.ylabel("Frequency")
    plt.title("Histogram of PM2.5")
    plt.tight_layout()
    plt.savefig(out_file)
    plt.close()
    logging.info(f"Saved PM2.5 histogram to {out_file}")

def plot_risk_flags_per_city(df: pd.DataFrame, out_file: str):
    if "city" not in df.columns or "risk_flag" not in df.columns:
        logging.warning("city or risk_flag missing; cannot plot risk flags per city")
        return
    # pivot counts
    counts = df.groupby(["city", "risk_flag"]).size().unstack(fill_value=0)
    counts.plot(kind="bar", stacked=False, figsize=(10,6))
    plt.xlabel("City")
    plt.ylabel("Count")
    plt.title("Risk Flags per City")
    plt.legend(title="risk_flag")
    plt.tight_layout()
    plt.savefig(out_file)
    plt.close()
    logging.info(f"Saved risk flags per city bar chart to {out_file}")

def plot_hourly_pm25_trends(df: pd.DataFrame, out_file: str):
    if "city" not in df.columns or "time" not in df.columns or "pm2_5" not in df.columns:
        logging.warning("Required columns missing; cannot plot hourly PM2.5 trends")
        return
    # prepare hourly average per city (hour-of-day)
    df["hour_of_day"] = df["time"].dt.hour
    pivot = df.groupby(["hour_of_day", "city"])["pm2_5"].mean().unstack()
    pivot.plot(figsize=(12,6))
    plt.xlabel("Hour of day")
    plt.ylabel("Avg PM2.5")
    plt.title("Hourly PM2.5 trends by City")
    plt.tight_layout()
    plt.savefig(out_file)
    plt.close()
    logging.info(f"Saved hourly PM2.5 trends to {out_file}")

def plot_scatter_severity_vs_pm25(df: pd.DataFrame, out_file: str):
    if "severity_score" not in df.columns or "pm2_5" not in df.columns:
        logging.warning("severity_score or pm2_5 missing; cannot plot scatter")
        return

    # Drop rows where either column is missing
    scatter_df = df[["pm2_5", "severity_score"]].dropna()

    if scatter_df.empty:
        logging.warning("No valid rows for scatter plot (pm2_5 & severity_score)")
        return

    plt.figure(figsize=(8,6))
    plt.scatter(scatter_df["pm2_5"], scatter_df["severity_score"])
    plt.xlabel("PM2.5")
    plt.ylabel("Severity Score")
    plt.title("Severity Score vs PM2.5")
    plt.tight_layout()
    plt.savefig(out_file)
    plt.close()
    logging.info(f"Saved scatter severity vs pm2_5 to {out_file}")

# -----------------------------
# Main
# -----------------------------
def main():
    table_name = "air_quality_data"

    # fetch
    df = fetch_table(table_name)
    if df.empty:
        print("No data fetched from Supabase. Exiting.")
        return

    df = prepare_df(df)

    # KPI metrics
    metrics = compute_kpis(df)
    summary_path = os.path.join(PROCESSED_DIR, "summary_metrics.csv")
    save_summary_metrics(metrics, summary_path)
    print("Saved summary_metrics.csv")

    # city risk distribution
    city_risk_path = os.path.join(PROCESSED_DIR, "city_risk_distribution.csv")
    save_city_risk_distribution(df, city_risk_path)
    print("Saved city_risk_distribution.csv")

    # pollution trends
    trends_path = os.path.join(PROCESSED_DIR, "pollution_trends.csv")
    save_pollution_trends(df, trends_path)
    print("Saved pollution_trends.csv")

    # Visualizations
    plot_histogram_pm25(df, os.path.join(PLOTS_DIR, "histogram_pm25.png"))
    plot_risk_flags_per_city(df, os.path.join(PLOTS_DIR, "risk_flags_per_city.png"))
    plot_hourly_pm25_trends(df, os.path.join(PLOTS_DIR, "hourly_pm25_trends.png"))
    plot_scatter_severity_vs_pm25(df, os.path.join(PLOTS_DIR, "severity_vs_pm25.png"))

    print("Plots saved to", PLOTS_DIR)
    logging.info("ETL analysis completed successfully.")

if __name__ == "__main__":
    start = time.time()
    main()
    logging.info("Total run time: %.2f seconds", time.time() - start)