"""
Genuine FastMCP Stdio Server for SolarBrain Agentic AI Bonus (SMJE 3203).

Exposes 5 MCP tools and 1 MCP resource over stdio JSON-RPC transport:
  - Tool 1: fetch_weather_forecast   (Live Open-Meteo irradiance & ambient temp)
  - Tool 2: estimate_module_temp     (NOCT thermal bridge equation)
  - Tool 3: predict_pv_power         (Trained PyTorch SolarPowerPredictor)
  - Tool 4: check_inverter_health    (>15% digital-twin dropout evaluator)
  - Tool 5: search_solar_knowledge_base (Local ChromaDB RAG retriever)
  - Resource: solar://model/metadata (Verified SolarBrain checkpoint metadata)

CRITICAL STDIO RULE: Never print debug output to stdout. All diagnostics go strictly to stderr.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
try:
    from mcp.server.fastmcp import FastMCP
except ModuleNotFoundError:
    # Official mcp >= 2.0 renamed FastMCP to MCPServer with compatible decorator API
    from mcp.server.mcpserver import MCPServer as FastMCP

# Ensure project root is importable when launched as a subprocess via `python src/mcp_server/solar_mcp_server.py`
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.app.logic import PEAK_PLANT_CAPACITY_KW, evaluate_maintenance_alert  # noqa: E402
from src.model.predict import (  # noqa: E402
    SolarPowerPredictor,
    estimate_module_temperature,
    load_predictor,
)
from src.rag.retriever import retrieve_engineering_docs  # noqa: E402

# Route ALL server logging strictly to stderr so stdout carries pure MCP JSON-RPC frames
logging.basicConfig(
    stream=sys.stderr,
    level=logging.WARNING,
    format="[SolarMCP] %(levelname)s: %(message)s",
)
logger = logging.getLogger("solarbrain.mcp_server")

MODELS_DIR = ROOT_DIR / "models"
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"

# Built-in fallback coordinates for major Malaysian cities when geocoding is unavailable/offline
MALAYSIA_CITY_FALLBACKS: dict[str, tuple[float, float, str, str]] = {
    "kuala lumpur": (3.1390, 101.6869, "Kuala Lumpur, Malaysia", "Asia/Kuala_Lumpur"),
    "kl": (3.1390, 101.6869, "Kuala Lumpur, Malaysia", "Asia/Kuala_Lumpur"),
    "utm": (3.1730, 101.7210, "Kuala Lumpur (UTM MJIIT), Malaysia", "Asia/Kuala_Lumpur"),
    "mjiit": (3.1730, 101.7210, "Kuala Lumpur (UTM MJIIT), Malaysia", "Asia/Kuala_Lumpur"),
    "penang": (5.4141, 100.3288, "George Town, Malaysia", "Asia/Kuala_Lumpur"),
    "george town": (5.4141, 100.3288, "George Town, Malaysia", "Asia/Kuala_Lumpur"),
    "pulau pinang": (5.4141, 100.3288, "George Town, Malaysia", "Asia/Kuala_Lumpur"),
    "johor bahru": (1.4927, 103.7414, "Johor Bahru, Malaysia", "Asia/Kuala_Lumpur"),
    "jb": (1.4927, 103.7414, "Johor Bahru, Malaysia", "Asia/Kuala_Lumpur"),
    "johor": (1.4927, 103.7414, "Johor Bahru, Malaysia", "Asia/Kuala_Lumpur"),
    "skudai": (1.5382, 103.6579, "Skudai, Malaysia", "Asia/Kuala_Lumpur"),
    "ipoh": (4.5975, 101.0901, "Ipoh, Malaysia", "Asia/Kuala_Lumpur"),
    "perak": (4.5975, 101.0901, "Ipoh, Malaysia", "Asia/Kuala_Lumpur"),
    "melaka": (2.1896, 102.2501, "Melaka, Malaysia", "Asia/Kuala_Lumpur"),
    "malacca": (2.1896, 102.2501, "Melaka, Malaysia", "Asia/Kuala_Lumpur"),
    "kuching": (1.5533, 110.3592, "Kuching, Malaysia", "Asia/Kuching"),
    "sarawak": (1.5533, 110.3592, "Kuching, Malaysia", "Asia/Kuching"),
    "kota kinabalu": (5.9804, 116.0735, "Kota Kinabalu, Malaysia", "Asia/Kuching"),
    "kk": (5.9804, 116.0735, "Kota Kinabalu, Malaysia", "Asia/Kuching"),
    "sabah": (5.9804, 116.0735, "Kota Kinabalu, Malaysia", "Asia/Kuching"),
    "shah alam": (3.0733, 101.5185, "Shah Alam, Malaysia", "Asia/Kuala_Lumpur"),
    "selangor": (3.0733, 101.5185, "Shah Alam, Malaysia", "Asia/Kuala_Lumpur"),
    "putrajaya": (2.9264, 101.6964, "Putrajaya, Malaysia", "Asia/Kuala_Lumpur"),
}

mcp = FastMCP("SolarBrain-PV-MCP-Server")

_PREDICTOR: SolarPowerPredictor | None = None


def _get_predictor() -> SolarPowerPredictor:
    """Lazy-load the real trained PyTorch SolarPowerPredictor once per MCP server process."""
    global _PREDICTOR
    if _PREDICTOR is None:
        _PREDICTOR = load_predictor(MODELS_DIR)
    return _PREDICTOR


def _parse_time_hhmm_to_fractional_hour(time_hhmm: str) -> tuple[float, str]:
    """Parse 'HH:MM' or ISO timestamp into (fractional_hour, normalized 'HH:MM')."""
    text = str(time_hhmm).strip()
    match = re.search(r"(\d{1,2}):(\d{2})", text)
    if not match:
        raise ValueError(
            f"Invalid time_hhmm '{time_hhmm}'. Expected 'HH:MM' (e.g., '13:30')."
        )
    hour = int(match.group(1))
    minute = int(match.group(2))
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Time out of range: '{time_hhmm}'.")
    return float(hour + minute / 60.0), f"{hour:02d}:{minute:02d}"


def _lookup_malaysia_fallback(query: str) -> tuple[float, float, str, str] | None:
    """Look up a Malaysian city/alias in the offline fallback coordinate dictionary."""
    norm = re.sub(r"\s+", " ", query.strip().lower())
    if not norm:
        return None
    if norm in MALAYSIA_CITY_FALLBACKS:
        return MALAYSIA_CITY_FALLBACKS[norm]
    for key in sorted(MALAYSIA_CITY_FALLBACKS.keys(), key=len, reverse=True):
        if len(key) >= 4 and key in norm:
            return MALAYSIA_CITY_FALLBACKS[key]
    return None


def _resolve_location(
    location: str,
    latitude: float | None = None,
    longitude: float | None = None,
    location_name: str | None = None,
) -> tuple[float, float, str, str, str]:
    """
    Resolve a Malaysian or global city name into (lat, lon, resolved_label, timezone, source).
    Uses explicit coordinates if provided, else Open-Meteo's free Geocoding API, with
    built-in Malaysian city fallbacks and a clean Kuala Lumpur default.
    """
    if latitude is not None and longitude is not None:
        label = (location_name or location or "Custom Coordinates").strip()
        return float(latitude), float(longitude), label, "auto", "explicit_coordinates"

    query = (location_name or location or "Kuala Lumpur").strip()
    try:
        with httpx.Client(timeout=8.0) as client:
            resp = client.get(
                OPEN_METEO_GEOCODE_URL,
                params={"name": query, "count": 1, "format": "json"},
            )
            resp.raise_for_status()
            payload = resp.json()
        results = payload.get("results") or []
        if results:
            top = results[0]
            r_lat = float(top["latitude"])
            r_lon = float(top["longitude"])
            r_name = str(top.get("name") or query).strip()
            r_country = str(top.get("country") or "").strip()
            r_tz = str(top.get("timezone") or "auto")
            resolved_label = f"{r_name}, {r_country}" if r_country else r_name
            return r_lat, r_lon, resolved_label, r_tz, "open_meteo_geocoding"
    except Exception as exc:
        logger.warning("Open-Meteo geocoding failed for '%s': %s", query, exc)

    fb = _lookup_malaysia_fallback(query)
    if fb is not None:
        return fb[0], fb[1], fb[2], fb[3], "malaysia_fallback"

    kl = MALAYSIA_CITY_FALLBACKS["kuala lumpur"]
    return kl[0], kl[1], kl[2], kl[3], "default_kuala_lumpur"


@mcp.tool()
def fetch_weather_forecast(
    location: str = "Kuala Lumpur",
    hours_ahead: int = 6,
    latitude: float | None = None,
    longitude: float | None = None,
    location_name: str | None = None,
) -> dict[str, Any]:
    """
    Fetch live hourly solar shortwave radiation (W/m² and kW/m²) and ambient temperature (°C)
    from the free Open-Meteo Forecast API for ANY city in Malaysia or worldwide.
    Automatically resolves `location` via Open-Meteo Geocoding (with built-in fallbacks
    for major Malaysian cities and a clean Kuala Lumpur default) and returns timestamps in
    the city's local timezone.
    """
    n_hours = max(1, min(int(hours_ahead), 24))
    requested_loc = (location_name or location or "Kuala Lumpur").strip()
    lat, lon, resolved_location, resolved_tz, geocode_source = _resolve_location(
        location=location,
        latitude=latitude,
        longitude=longitude,
        location_name=location_name,
    )
    params = {
        "latitude": float(lat),
        "longitude": float(lon),
        "hourly": "shortwave_radiation,temperature_2m",
        "current": "shortwave_radiation,temperature_2m",
        "timezone": "auto",
        "forecast_days": 2,
    }
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(OPEN_METEO_URL, params=params)
            resp.raise_for_status()
            data = resp.json()

        hourly = data.get("hourly", {})
        times: list[str] = hourly.get("time", [])
        rads: list[float | None] = hourly.get("shortwave_radiation", [])
        temps: list[float | None] = hourly.get("temperature_2m", [])

        if not times:
            return {
                "status": "offline_error",
                "requested_location": requested_loc,
                "resolved_location": resolved_location,
                "location_name": resolved_location,
                "geocode_source": geocode_source,
                "latitude": float(lat),
                "longitude": float(lon),
                "timezone": resolved_tz,
                "hours_ahead": n_hours,
                "error": "Open-Meteo returned an empty hourly forecast.",
                "hourly_forecast": [],
            }

        # Align start index to the current local hour reported by Open-Meteo
        current_time_str = str(data.get("current", {}).get("time", ""))
        start_idx = 0
        if current_time_str and len(current_time_str) >= 13:
            current_hour_prefix = current_time_str[:13] + ":00"
            for idx, t_str in enumerate(times):
                if t_str >= current_hour_prefix:
                    start_idx = idx
                    break
        else:
            now_prefix = datetime.now().strftime("%Y-%m-%dT%H:00")
            for idx, t_str in enumerate(times):
                if t_str >= now_prefix:
                    start_idx = idx
                    break

        end_idx = min(len(times), start_idx + n_hours)
        sliced: list[dict[str, Any]] = []
        for idx in range(start_idx, end_idx):
            t_iso = str(times[idx])
            rad_wm2 = float(rads[idx]) if idx < len(rads) and rads[idx] is not None else 0.0
            rad_wm2 = max(0.0, rad_wm2)
            temp_c = float(temps[idx]) if idx < len(temps) and temps[idx] is not None else 28.0
            time_hhmm = t_iso.split("T")[-1][:5] if "T" in t_iso else t_iso[-5:]
            sliced.append(
                {
                    "time_iso": t_iso,
                    "time_hhmm": time_hhmm,
                    "shortwave_radiation_wm2": round(rad_wm2, 2),
                    "irradiation_kw_m2": round(rad_wm2 / 1000.0, 4),
                    "ambient_temp_c": round(temp_c, 2),
                }
            )

        return {
            "status": "ok",
            "source": "Open-Meteo Live Forecast API",
            "requested_location": requested_loc,
            "resolved_location": resolved_location,
            "location_name": resolved_location,
            "geocode_source": geocode_source,
            "latitude": float(lat),
            "longitude": float(lon),
            "timezone": str(data.get("timezone", resolved_tz)),
            "current_local_time": current_time_str,
            "hours_ahead": len(sliced),
            "hourly_forecast": sliced,
        }
    except Exception as exc:
        logger.warning("Open-Meteo weather fetch failed: %s", exc)
        return {
            "status": "offline_error",
            "source": "Open-Meteo Live Forecast API",
            "requested_location": requested_loc,
            "resolved_location": resolved_location,
            "location_name": resolved_location,
            "geocode_source": geocode_source,
            "latitude": float(lat),
            "longitude": float(lon),
            "timezone": resolved_tz,
            "hours_ahead": n_hours,
            "error": f"{type(exc).__name__}: {exc}",
            "hourly_forecast": [],
        }


@mcp.tool()
def estimate_module_temp(
    ambient_temp_c: float,
    irradiation_kw_m2: float,
    noct: float = 45.0,
) -> dict[str, Any]:
    """
    Estimate PV module temperature (T_mod in °C) from ambient temperature and solar
    irradiation (kW/m²) using the NOCT thermal bridge equation:
    T_mod = T_amb + ((NOCT - 20) / 800) * (irradiation_kw_m2 * 1000).
    """
    amb = float(ambient_temp_c)
    irrad = max(0.0, float(irradiation_kw_m2))
    noct_val = float(noct)
    t_mod = float(estimate_module_temperature(amb, irrad, noct_c=noct_val))
    delta_t = t_mod - amb
    return {
        "ambient_temp_c": round(amb, 2),
        "irradiation_kw_m2": round(irrad, 4),
        "irradiance_wm2": round(irrad * 1000.0, 2),
        "noct_c": round(noct_val, 2),
        "module_temp_c": round(t_mod, 2),
        "delta_t_c": round(delta_t, 2),
        "formula": "T_mod = T_amb + ((NOCT - 20) / 800) * G_wm2",
    }


@mcp.tool()
def predict_pv_power(
    irradiation_kw_m2: float,
    ambient_temp_c: float,
    module_temp_c: float,
    time_hhmm: str,
) -> dict[str, Any]:
    """
    Run real PyTorch MLP inference using the trained SolarBrain ANN (`models/solar_ann_best.pt`)
    with train-only StandardScalers and the nighttime zero-generation physics guard.
    """
    predictor = _get_predictor()
    irrad = max(0.0, float(irradiation_kw_m2))
    amb = float(ambient_temp_c)
    mod = float(module_temp_c)
    frac_hour, norm_time = _parse_time_hhmm_to_fractional_hour(time_hhmm)

    pred_kw = float(
        predictor.predict_single(
            irradiation=irrad,
            ambient_temperature=amb,
            module_temperature=mod,
            fractional_hour=frac_hour,
            apply_guard=True,
        )
    )
    pct_peak = (pred_kw / PEAK_PLANT_CAPACITY_KW) * 100.0
    guard_active = irrad <= predictor.irrad_threshold

    return {
        "model_name": str(predictor.config["winning_architecture"]["name"]),
        "time_hhmm": norm_time,
        "irradiation_kw_m2": round(irrad, 4),
        "ambient_temp_c": round(amb, 2),
        "module_temp_c": round(mod, 2),
        "predicted_ac_power_kw": round(pred_kw, 2),
        "pct_peak_capacity": round(pct_peak, 2),
        "peak_capacity_kw": PEAK_PLANT_CAPACITY_KW,
        "nighttime_guard_active": bool(guard_active),
        "nighttime_guard_status": (
            "ACTIVE (clamped to 0.0 kW; G <= 1e-4 kW/m²)"
            if guard_active
            else "STANDBY (daytime ANN inference)"
        ),
    }


@mcp.tool()
def check_inverter_health(
    predicted_kw: float,
    observed_kw: float,
    irradiation_kw_m2: float,
) -> dict[str, Any]:
    """
    Evaluate our >15% digital-twin inverter dropout threshold comparing expected healthy
    SolarBrain ANN power (`predicted_kw`) against measured plant output (`observed_kw`).
    """
    res = evaluate_maintenance_alert(
        predicted_kw=float(predicted_kw),
        actual_kw=float(observed_kw),
        irradiation_kw_m2=float(irradiation_kw_m2),
    )
    return {
        "status": str(res["status"]),
        "alert": bool(res["alert"]),
        "threshold_pct": 15.0,
        "predicted_kw": round(float(predicted_kw), 2),
        "observed_kw": round(float(observed_kw), 2),
        "irradiation_kw_m2": round(float(irradiation_kw_m2), 4),
        "deficit_pct": float(res["deficit_pct"]),
        "lost_capacity_kw": float(res["lost_capacity_kw"]),
        "estimated_offline_inverters": int(res["estimated_offline_inverters"]),
    }


@mcp.tool()
def search_solar_knowledge_base(
    query: str,
    top_k: int = 3,
) -> dict[str, Any]:
    """
    Search the local persistent ChromaDB engineering knowledge base (O&M troubleshooting,
    NOCT & c-Si thermal derating physics, and Malaysia Solar ATAP / NEM 3.0 dispatch policy).
    Returns ranked, source-traceable excerpts.
    """
    k = max(1, min(int(top_k), 8))
    hits = retrieve_engineering_docs(query=query, top_k=k)
    return {
        "query": str(query),
        "top_k": k,
        "result_count": len(hits),
        "results": hits,
    }


@mcp.resource("solar://model/metadata")
def get_model_metadata() -> str:
    """Return verified JSON metadata for the trained SolarBrain PyTorch checkpoint."""
    cfg_path = MODELS_DIR / "model_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    win = cfg["winning_architecture"]
    payload = {
        "model_name": win["name"],
        "checkpoint": "models/solar_ann_best.pt",
        "architecture": win["architecture"],
        "trainable_params": win["trainable_params"],
        "feature_columns": cfg["feature_columns"],
        "target_column": cfg["target_column"],
        "best_epoch": win["best_epoch"],
        "seed": cfg["seed"],
        "scalers_fit_split": cfg["scalers"]["fit_split"],
        "train_rows": cfg["scalers"]["train_rows"],
        "val_metrics": win["val_metrics"],
        "test_metrics": win["test_metrics"],
        "physics_guard": cfg["physics_guard"],
        "nighttime_max_abs_guarded_kw": win["nighttime_max_abs_guarded_kw"],
        "peak_plant_capacity_kw": PEAK_PLANT_CAPACITY_KW,
    }
    return json.dumps(payload, indent=2)


if __name__ == "__main__":
    mcp.run(transport="stdio")
