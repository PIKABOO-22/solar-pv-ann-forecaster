"""
Domain & Diagnostic Helper Logic for the SolarBrain Streamlit Dashboard.

Wraps real inference via src.model.predict.SolarPowerPredictor for:
  - Single-point What-If forecasting & digital-twin maintenance alerts (>15% drop)
  - 24-hour simulated diurnal PV generation curves (00:00 to 23:45 in 15-min steps)
  - Unseen CSV batch evaluation, Full-Day / Daytime-Only metrics, and dropout detection
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.model.predict import (
    DEFAULT_IRRAD_THRESHOLD,
    SolarPowerPredictor,
    estimate_module_temperature,
)


PEAK_PLANT_CAPACITY_KW = 29150.0
UNDERPERFORMANCE_THRESHOLD = 0.15
BATCH_ALERT_MIN_IRRAD = 0.10

REQUIRED_CSV_COLUMNS = [
    "DATE_TIME",
    "IRRADIATION",
    "AMBIENT_TEMPERATURE",
    "MODULE_TEMPERATURE",
]


def evaluate_maintenance_alert(
    predicted_kw: float,
    actual_kw: float | None,
    irradiation_kw_m2: float,
    threshold: float = UNDERPERFORMANCE_THRESHOLD,
    irrad_guard_threshold: float = DEFAULT_IRRAD_THRESHOLD,
) -> dict[str, object]:
    """
    Compare observed actual AC power against predicted healthy plant output.

    Flags an Inverter Dropout / Maintenance Alert ONLY during daytime
    (irradiation > irrad_guard_threshold and predicted_kw > 0) when actual output
    falls strictly more than `threshold` (15%) below predicted healthy output.
    Never false-triggers at night.
    """
    if actual_kw is None:
        return {
            "alert": False,
            "status": "not_provided",
            "lost_capacity_kw": 0.0,
            "deficit_pct": 0.0,
            "estimated_offline_inverters": 0,
        }

    is_night = (
        float(irradiation_kw_m2) <= irrad_guard_threshold
        or float(predicted_kw) <= 0.0
    )
    if is_night:
        return {
            "alert": False,
            "status": "nighttime_normal",
            "lost_capacity_kw": 0.0,
            "deficit_pct": 0.0,
            "estimated_offline_inverters": 0,
        }

    pred = float(predicted_kw)
    act = float(actual_kw)
    lost_kw = max(0.0, pred - act)
    deficit_ratio = (pred - act) / pred

    if deficit_ratio > threshold:
        est_offline = max(1, min(22, int(round(deficit_ratio * 22))))
        return {
            "alert": True,
            "status": "maintenance_alert",
            "lost_capacity_kw": round(lost_kw, 2),
            "deficit_pct": round(deficit_ratio * 100.0, 2),
            "estimated_offline_inverters": est_offline,
        }

    return {
        "alert": False,
        "status": "healthy",
        "lost_capacity_kw": round(lost_kw, 2),
        "deficit_pct": round(max(0.0, deficit_ratio * 100.0), 2),
        "estimated_offline_inverters": 0,
    }


def simulate_diurnal_profile(
    predictor: SolarPowerPredictor,
    peak_irradiation_kw_m2: float,
    ambient_temperature_c: float,
    module_temperature_c: float,
    use_noct: bool = True,
) -> pd.DataFrame:
    """
    Generate a 96-step (00:00 to 23:45) simulated diurnal solar curve using the
    trained PyTorch ANN. Solar irradiance follows a half-sine daylight envelope
    between 06:00 and 18:30 peaking at `peak_irradiation_kw_m2` and 0.0 at night.
    """
    minutes = np.arange(0, 24 * 60, 15)
    frac_hours = minutes / 60.0
    time_labels = [f"{int(m // 60):02d}:{int(m % 60):02d}" for m in minutes]

    # Daylight window 06:00 (6.0h) to 18:30 (18.5h)
    sunrise_h = 6.0
    day_length_h = 12.5
    phase = np.pi * (frac_hours - sunrise_h) / day_length_h
    daylight_factor = np.where(
        (frac_hours >= sunrise_h) & (frac_hours <= sunrise_h + day_length_h),
        np.sin(phase),
        0.0,
    )
    daylight_factor = np.maximum(daylight_factor, 0.0)
    irrad_curve = float(peak_irradiation_kw_m2) * daylight_factor

    # Mild diurnal ambient temperature variation (-2.5 C pre-dawn, +1.5 C afternoon)
    amb_curve = (
        float(ambient_temperature_c)
        - 1.5
        + 3.0 * np.maximum(0.0, np.sin(np.pi * (frac_hours - 5.0) / 14.5))
    )

    if use_noct:
        mod_curve = estimate_module_temperature(amb_curve, irrad_curve)
    else:
        # Scale thermal delta above ambient proportionally to solar irradiance envelope
        thermal_delta = max(0.0, float(module_temperature_c) - float(ambient_temperature_c))
        mod_curve = amb_curve + thermal_delta * daylight_factor

    sim_df = pd.DataFrame(
        {
            "TIME_LABEL": time_labels,
            "FRACTIONAL_HOUR": frac_hours,
            "DATE_TIME": pd.to_datetime("2020-06-15 " + pd.Series(time_labels)),
            "IRRADIATION": np.round(irrad_curve, 4),
            "AMBIENT_TEMPERATURE": np.round(amb_curve, 2),
            "MODULE_TEMPERATURE": np.round(mod_curve, 2),
        }
    )
    sim_df["PREDICTED_AC_POWER_KW"] = np.round(
        predictor.predict_dataframe(sim_df), 2
    )
    return sim_df


def validate_uploaded_csv(df: pd.DataFrame) -> tuple[bool, str]:
    """Verify required columns exist and contain parseable values."""
    missing = [c for c in REQUIRED_CSV_COLUMNS if c not in df.columns]
    if missing:
        return (
            False,
            f"Missing required column(s): {', '.join(missing)}. "
            f"Expected at least: {', '.join(REQUIRED_CSV_COLUMNS)}.",
        )
    if df.empty:
        return False, "Uploaded CSV contains 0 rows."
    return True, "OK"


def score_batch_dataframe(
    predictor: SolarPowerPredictor,
    df: pd.DataFrame,
    underperf_threshold: float = UNDERPERFORMANCE_THRESHOLD,
    alert_min_irrad: float = BATCH_ALERT_MIN_IRRAD,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """
    Run batch PyTorch ANN inference on an unseen CSV DataFrame, compute Full-Day
    and Daytime-Only metrics (when AC_POWER is present), and flag >15% daytime
    underperformance / inverter dropout intervals.
    """
    scored = df.copy()
    scored["DATE_TIME"] = pd.to_datetime(scored["DATE_TIME"], dayfirst=False, errors="coerce")
    if scored["DATE_TIME"].isna().any():
        # Fallback for DD-MM-YYYY HH:MM formatted timestamps
        scored["DATE_TIME"] = pd.to_datetime(df["DATE_TIME"], dayfirst=True)

    scored = scored.sort_values("DATE_TIME").reset_index(drop=True)
    preds = predictor.predict_dataframe(scored)
    scored["PREDICTED_AC_POWER_KW"] = np.round(preds, 2)
    scored["PHYSICS_GUARD_ACTIVE"] = (
        scored["IRRADIATION"].to_numpy(dtype=np.float64) <= predictor.irrad_threshold
    )

    has_actual = "AC_POWER" in scored.columns and not scored["AC_POWER"].isna().all()
    summary: dict[str, object] = {
        "total_rows": int(len(scored)),
        "daytime_rows": int((scored["IRRADIATION"] > 0).sum()),
        "nighttime_rows": int((scored["IRRADIATION"] <= predictor.irrad_threshold).sum()),
        "peak_predicted_kw": float(np.max(preds)),
        "estimated_energy_mwh": float(np.sum(preds) * 0.25 / 1000.0),
        "has_actual": has_actual,
        "full_day_metrics": None,
        "daytime_metrics": None,
        "alert_count": 0,
        "lost_energy_mwh": 0.0,
    }

    if has_actual:
        y_true = scored["AC_POWER"].to_numpy(dtype=np.float64)
        scored["RESIDUAL_KW"] = np.round(y_true - preds, 2)
        scored["LOST_CAPACITY_KW"] = np.round(np.maximum(0.0, preds - y_true), 2)

        with np.errstate(divide="ignore", invalid="ignore"):
            deficit_ratio = np.where(preds > 0.0, (preds - y_true) / preds, 0.0)

        scored["DEFICIT_PCT"] = np.round(np.maximum(0.0, deficit_ratio * 100.0), 2)
        alert_mask = (
            (scored["IRRADIATION"].to_numpy(dtype=np.float64) > alert_min_irrad)
            & (preds > 0.0)
            & (deficit_ratio > underperf_threshold)
        )
        scored["MAINTENANCE_ALERT"] = alert_mask

        summary["full_day_metrics"] = {
            "mae_kw": float(mean_absolute_error(y_true, preds)),
            "rmse_kw": float(np.sqrt(mean_squared_error(y_true, preds))),
            "r2": float(r2_score(y_true, preds)),
        }

        day_mask = scored["IRRADIATION"].to_numpy(dtype=np.float64) > 0.0
        if int(day_mask.sum()) > 1:
            summary["daytime_metrics"] = {
                "mae_kw": float(mean_absolute_error(y_true[day_mask], preds[day_mask])),
                "rmse_kw": float(np.sqrt(mean_squared_error(y_true[day_mask], preds[day_mask]))),
                "r2": float(r2_score(y_true[day_mask], preds[day_mask])),
            }

        summary["alert_count"] = int(alert_mask.sum())
        summary["lost_energy_mwh"] = float(
            np.sum(scored.loc[alert_mask, "LOST_CAPACITY_KW"]) * 0.25 / 1000.0
        )

    return scored, summary


def extract_alert_table(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Return sorted table of daytime >15% underperformance / inverter dropout rows."""
    if "MAINTENANCE_ALERT" not in scored_df.columns:
        return pd.DataFrame()
    alerts = scored_df.loc[scored_df["MAINTENANCE_ALERT"]].copy()
    if alerts.empty:
        return alerts

    cols = [
        "DATE_TIME",
        "IRRADIATION",
        "AMBIENT_TEMPERATURE",
        "MODULE_TEMPERATURE",
        "AC_POWER",
        "PREDICTED_AC_POWER_KW",
        "LOST_CAPACITY_KW",
        "DEFICIT_PCT",
    ]
    if "ACTIVE_INVERTERS" in alerts.columns:
        cols.insert(4, "ACTIVE_INVERTERS")

    present_cols = [c for c in cols if c in alerts.columns]
    return alerts[present_cols].sort_values("LOST_CAPACITY_KW", ascending=False).reset_index(drop=True)
