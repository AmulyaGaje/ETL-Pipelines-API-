# transform.py
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import pandas as pd

# ---- Config (can be changed or read from .env if you like) ----
BASE_DIR = Path(__file__).resolve().parents[0]
RAW_DIR = BASE_DIR / "data" / "raw"
STAGED_DIR = BASE_DIR / "data" / "staged"
STAGED_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_CSV = STAGED_DIR / "air_quality_transformed.csv"

# Pollutant columns required in output (order doesn't matter)
REQUIRED_POLLUTANTS = [
    "pm10",
    "pm2_5",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone",
    "uv_index",
]


def _infer_city_from_filename(p: Path) -> str:
    # expected pattern: <city>_raw_<timestamp>.* ; returns city (replace underscores)
    name = p.stem  # filename without extension
    # remove trailing raw_<ts> if present
    parts = name.split("_raw_")
    city_part = parts[0] if parts else name
    return city_part.replace("_", " ").title()


def _build_df_from_open_meteo(payload: Dict, city_name: str) -> pd.DataFrame:
    """
    Convert Open-Meteo air-quality payload to DataFrame with hourly rows.
    Expects payload like: {"hourly": {"time": [...], "pm10": [...], "pm2_5": [...], ...}, ...}
    """
    hourly = payload.get("hourly")
    if not isinstance(hourly, dict):
        # No hourly block; return empty DF with columns
        cols = ["city", "time"] + REQUIRED_POLLUTANTS
        return pd.DataFrame(columns=cols)

    # Prepare dict for DataFrame constructor
    # Keep only keys in hourly that we care about (time + pollutants)
    data: Dict[str, List] = {}
    time_values = hourly.get("time") or hourly.get("times") or []
    data["time"] = time_values

    # Map possible key variants (Open-Meteo uses pm2_5 etc.)
    # We'll pick value if present, else None
    for col in REQUIRED_POLLUTANTS:
        # Open-Meteo keys match these names; pm2_5 might be "pm2_5" exactly.
        data[col] = hourly.get(col, [None] * len(time_values))

    # Build df
    df = pd.DataFrame(data)

    # attach city column
    df["city"] = city_name

    # reorder columns: city, time, pollutants...
    cols = ["city", "time"] + REQUIRED_POLLUTANTS
    df = df.loc[:, cols]

    return df


def _categorize_pm25(pm25_val) -> str:
    try:
        v = float(pm25_val)
    except Exception:
        return "Unknown"
    if v <= 50:
        return "Good"
    if v <= 100:
        return "Moderate"
    if v <= 200:
        return "Unhealthy"
    if v <= 300:
        return "Very Unhealthy"
    return "Hazardous"


def _compute_severity(row: pd.Series) -> float:
    # severity = (pm2_5 * 5) + (pm10 * 3) +
    #            (nitrogen_dioxide * 4) + (sulphur_dioxide * 4) +
    #            (carbon_monoxide * 2) + (ozone * 3)
    # treat NaN as 0 for the weighted sum (but rows with all NaNs are removed earlier)
    pm2_5 = 0.0 if pd.isna(row.get("pm2_5")) else float(row.get("pm2_5"))
    pm10 = 0.0 if pd.isna(row.get("pm10")) else float(row.get("pm10"))
    no2 = 0.0 if pd.isna(row.get("nitrogen_dioxide")) else float(row.get("nitrogen_dioxide"))
    so2 = 0.0 if pd.isna(row.get("sulphur_dioxide")) else float(row.get("sulphur_dioxide"))
    co = 0.0 if pd.isna(row.get("carbon_monoxide")) else float(row.get("carbon_monoxide"))
    o3 = 0.0 if pd.isna(row.get("ozone")) else float(row.get("ozone"))

    severity = (pm2_5 * 5) + (pm10 * 3) + (no2 * 4) + (so2 * 4) + (co * 2) + (o3 * 3)
    return severity


def _risk_class_from_severity(sev: float) -> str:
    if sev > 400:
        return "High Risk"
    if sev > 200:
        return "Moderate Risk"
    return "Low Risk"


def transform_all_raw_files(raw_dir: Path = RAW_DIR) -> Path:
    """
    Read all raw JSON files in data/raw/, transform into a single DataFrame,
    and save to data/staged/air_quality_transformed.csv
    Returns the path to the saved CSV.
    """
    raw_files = sorted(raw_dir.glob("*_raw_*.json"))
    if not raw_files:
        raise SystemExit(f"No raw JSON files found in {raw_dir}. Run extract.py first.")

    all_dfs: List[pd.DataFrame] = []
    print(f"Found {len(raw_files)} raw files. Processing...")

    for rf in raw_files:
        city = _infer_city_from_filename(rf)
        try:
            payload = json.loads(rf.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"Skipping {rf.name}: failed to read/parse JSON: {e}")
            continue

        # If payload is an "error" payload (we saved error files on failures), skip but print
        if isinstance(payload, dict) and ("error" in payload and "results" not in payload and "hourly" not in payload):
            print(f"Skipping {rf.name}: looks like an error file (contains 'error').")
            continue

        # Build df from payload shape
        df = _build_df_from_open_meteo(payload if isinstance(payload, dict) else {}, city_name=city)
        if df.empty:
            print(f"File {rf.name}: no hourly data found - skipping.")
            continue

        # Convert time -> datetime
        # Open-Meteo times are ISO strings; attempt parsing
        try:
            df["time"] = pd.to_datetime(df["time"], errors="coerce")
        except Exception:
            df["time"] = pd.to_datetime(df["time"].astype(str), errors="coerce")

        # Convert pollutant columns to numeric
        for col in REQUIRED_POLLUTANTS:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Drop rows where ALL pollutant readings are missing
        pollutant_cols = REQUIRED_POLLUTANTS.copy()
        df = df.dropna(axis=0, how="all", subset=pollutant_cols)

        if df.empty:
            print(f"After dropping rows with all pollutant NaNs, {rf.name} has no usable rows - skipping.")
            continue

        # Feature engineering
        # AQI category based on pm2_5
        df["aqi_category"] = df["pm2_5"].apply(_categorize_pm25)

        # severity score
        df["severity_score"] = df.apply(_compute_severity, axis=1)

        # risk class
        df["risk_class"] = df["severity_score"].apply(_risk_class_from_severity)

        # hour of day
        df["hour"] = df["time"].dt.hour

        # Ensure final columns exist and in reasonable order
        final_cols = [
            "city",
            "time",
            "hour",
            "pm10",
            "pm2_5",
            "carbon_monoxide",
            "nitrogen_dioxide",
            "sulphur_dioxide",
            "ozone",
            "uv_index",
            "aqi_category",
            "severity_score",
            "risk_class",
        ]

        # Add missing cols with NaN if any (defensive)
        for c in final_cols:
            if c not in df.columns:
                df[c] = pd.NA

        df = df.loc[:, final_cols]

        print(f"Processed {rf.name} -> {len(df)} rows (city={city}).")
        all_dfs.append(df)

    if not all_dfs:
        raise SystemExit("No transformed data assembled from raw files. Nothing to save.")

    combined = pd.concat(all_dfs, ignore_index=True)
    # Sort for readability
    combined = combined.sort_values(by=["city", "time"]).reset_index(drop=True)

    combined.to_csv(OUTPUT_CSV, index=False)
    print(f"\n✅ Transformed data saved to: {OUTPUT_CSV}")
    print(f"Total rows: {len(combined)}; unique cities: {combined['city'].nunique()}")

    return OUTPUT_CSV


if __name__ == "__main__":
    out_path = transform_all_raw_files()
