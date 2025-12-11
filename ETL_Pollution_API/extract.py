# extract.py
from __future__ import annotations

import json
import os
import time
import logging
from datetime import datetime, timezone
from pathlib import Path
from random import uniform
from typing import Any, Dict, List, Optional

import requests
from dotenv import load_dotenv

load_dotenv()

# ---------- Configuration (overridable via .env) ----------
RAW_DIR = Path(os.getenv("RAW_DIR", Path(__file__).resolve().parents[0] / "data" / "raw"))
RAW_DIR.mkdir(parents=True, exist_ok=True)

MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))
TIMEOUT_SECONDS = float(os.getenv("TIMEOUT_SECONDS", "10"))
SLEEP_BETWEEN_CALLS = float(os.getenv("SLEEP_BETWEEN_CALLS", "0.3"))

API_BASE = os.getenv("OPEN_METEO_AQ_BASE", "https://air-quality-api.open-meteo.com/v1/air-quality")
HOURLY_PARAMS = "pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,ozone,sulphur_dioxide,uv_index"

# Cities with coordinates
CITIES = {
    "Delhi": (28.7041, 77.1025),
    "Mumbai": (19.0760, 72.8777),
    "Bengaluru": (12.9716, 77.5946),
    "Hyderabad": (17.3850, 78.4867),
    "Kolkata": (22.5726, 88.3639),
}

# ---------- Logging ----------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("extract")

# ---------- Helpers ----------


def _utc_ts() -> str:
    """Compact UTC timestamp for filenames: YYYYmmddTHHMMSSZ"""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _safe_city(city: str) -> str:
    s = city.strip().lower().replace(" ", "_")
    return "".join(ch for ch in s if ch.isalnum() or ch in {"_", "-"}) or "city"


def _save_json(payload: Any, city: str) -> str:
    """Save JSON-serializable payload into RAW_DIR and return absolute path."""
    ts = _utc_ts()
    fname = f"{_safe_city(city)}_raw_{ts}.json"
    path = RAW_DIR / fname
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, default=str)
        logger.info("Saved raw file: %s", path)
        return str(path.resolve())
    except Exception as e:
        # fallback to .txt with repr
        alt = RAW_DIR / f"{_safe_city(city)}_raw_{ts}.txt"
        with open(alt, "w", encoding="utf-8") as f:
            f.write(f"Failed to JSON dump payload: {e}\n\nrepr(payload):\n{repr(payload)}")
        logger.warning("Saved fallback text file: %s", alt)
        return str(alt.resolve())


def _build_url(lat: float, lon: float) -> str:
    """Construct Open-Meteo air-quality URL with query params."""
    # API: https://air-quality-api.open-meteo.com/v1/air-quality?latitude=...&longitude=...&hourly=...
    return f"{API_BASE}?latitude={lat}&longitude={lon}&hourly={HOURLY_PARAMS}"


def _fetch_url_with_retries(url: str, max_retries: int = MAX_RETRIES, timeout: float = TIMEOUT_SECONDS) -> Dict[str, Any]:
    """GET request with retry/backoff. Returns dict with keys: ok,payload,status_code,error."""
    last_exc: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            logger.info("Requesting (attempt %d/%d): %s", attempt, max_retries, url)
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            try:
                payload = resp.json()
            except ValueError:
                payload = {"raw_text": resp.text}
            return {"ok": True, "payload": payload, "status_code": resp.status_code}
        except requests.RequestException as e:
            last_exc = e
            logger.warning("Request failed on attempt %d: %s", attempt, e)
        except Exception as e:
            last_exc = e
            logger.warning("Unexpected error on attempt %d: %s", attempt, e)

        if attempt < max_retries:
            backoff = (2 ** (attempt - 1)) + uniform(0.1, 0.5)
            logger.info("Retrying in %.2f seconds...", backoff)
            time.sleep(backoff)

    return {"ok": False, "error": str(last_exc) if last_exc else "unknown error"}


# ---------- Public extraction function ----------


def extract_all_cities(cities: Optional[Dict[str, tuple]] = None) -> List[str]:
    """
    Extract hourly pollutant data for listed cities, save raw JSON per city, and return list of saved file paths.
    """
    cities_to_use = cities or CITIES
    saved_paths: List[str] = []
    logger.info("Starting extraction for %d cities", len(cities_to_use))

    for city, (lat, lon) in cities_to_use.items():
        try:
            url = _build_url(lat, lon)
            res = _fetch_url_with_retries(url)
            if res.get("ok"):
                payload = res["payload"]
                # Save raw JSON
                path = _save_json(payload, city)
                saved_paths.append(path)

                # Print a compact sample summary: hourly keys and first 3 values for each metric if present
                print(f"\n=== {city} — saved: {path} ===")
                hourly = payload.get("hourly") if isinstance(payload, dict) else None
                if isinstance(hourly, dict):
                    # show available keys and sample values
                    for key in sorted(hourly.keys()):
                        values = hourly.get(key)
                        sample = values[:3] if isinstance(values, list) else values
                        print(f"  {key}: sample -> {sample}")
                else:
                    print("  (no 'hourly' section in payload)")

            else:
                # Save error payload for traceability
                err_payload = {"error": res.get("error", "fetch failed"), "url": url}
                path = _save_json(err_payload, f"{city}_error")
                saved_paths.append(path)
                print(f"\n--- {city} ERROR saved -> {path} ---")
        except Exception as e:
            # Catch-all to avoid crashing the loop
            logger.exception("Unhandled exception while processing city=%s: %s", city, e)
            err_path = _save_json({"error": str(e)}, f"{city}_error")
            saved_paths.append(err_path)
        time.sleep(SLEEP_BETWEEN_CALLS)

    logger.info("Extraction finished. %d files saved.", len(saved_paths))
    return saved_paths


# ---------- CLI ----------
if __name__ == "__main__":
    print("Starting AtmosTrack Extract (Open-Meteo Air Quality)")
    out = extract_all_cities()
    print("\nSaved files:")
    for p in out:
        print(" -", p)
