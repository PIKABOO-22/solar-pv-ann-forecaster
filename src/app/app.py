"""
Solar Forecast Dashboard — Pixelated Solar Telemetry & AI Assistant.

Strictly loads and invokes our trained PyTorch MLP ANN and train-only
StandardScalers via src.model.predict.SolarPowerPredictor (zero mocked outputs).
"""

from __future__ import annotations

import base64
import html
import json
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.agent.orchestrator import (  # noqa: E402
    DEFAULT_TRACES_DIR,
    FALLBACK_GEMINI_MODEL,
    PRIMARY_GEMINI_MODEL,
    probe_mcp_server_sync,
    run_agent_sync,
)
from src.app.dark_figures import (  # noqa: E402
    forecast_fig,
    loss_curves_fig,
    residuals_fig,
)
from src.app.logic import (  # noqa: E402
    BATCH_ALERT_MIN_IRRAD,
    PEAK_PLANT_CAPACITY_KW,
    UNDERPERFORMANCE_THRESHOLD,
    evaluate_maintenance_alert,
    extract_alert_table,
    score_batch_dataframe,
    simulate_diurnal_profile,
    validate_uploaded_csv,
)
from src.model.predict import (  # noqa: E402
    SolarPowerPredictor,
    estimate_module_temperature,
    load_predictor,
)

PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
ASSETS_DIR = Path(__file__).resolve().parent / "assets"

TIME_SLOTS = [f"{m // 60:02d}:{m % 60:02d}" for m in range(0, 24 * 60, 15)]

NAV_ITEMS: list[tuple[str, str]] = [
    ("live_forecast", "Live Forecast"),
    ("real_data", "Test on Real Data"),
    ("model_accuracy", "Model Accuracy"),
    ("ai_assistant", "AI Assistant"),
]

# Preset tuples: (time_str, irrad, amb, use_noct, mod, actual_enabled, actual_kw)
PRESETS: dict[str, tuple[str, float, float, bool, float, bool, float]] = {
    "Clear Noon": ("12:30", 0.92, 31.0, True, 59.8, False, 24000.0),
    "High Heat": ("14:00", 0.95, 38.0, False, 69.0, False, 24500.0),
    "Night": ("02:15", 0.00, 24.0, True, 24.0, False, 0.0),
    "Dropout": ("12:45", 0.88, 31.5, True, 59.0, True, 16200.0),
}

QUICK_QUESTIONS: dict[str, tuple[str, str]] = {
    "KL Live 6-Hr Forecast": (
        "kl_forecast_atap",
        "Forecast solar PV output for Kuala Lumpur over the next 6 hours using live weather, "
        "estimate module temp, run SolarBrain ANN, and advise on daytime self-consumption "
        "under Malaysia Solar ATAP.",
    ),
    "Diagnose Inverter Fault": (
        "inverter_dropout_om",
        "At 13:30 with 0.87 kW/m² irradiation, 31°C ambient, and 57°C module temp, our plant "
        "only produced 1,900 kW instead of healthy output. Run our ANN health check and give "
        "cited O&M troubleshooting steps.",
    ),
    "High Heat Impact": (
        "thermal_derating_physics",
        "Compare predicted midday PV power at 0.95 kW/m² when module temperature rises from "
        "45°C to 68°C, and explain the thermal derating physics with sources.",
    ),
}

SOURCE_DISPLAY_NAMES: dict[str, str] = {
    "01_pv_inverter_om_troubleshooting.md": "PV Inverter Fault & Maintenance Guide",
    "02_thermal_derating_noct_physics.md": "Solar Panel Heat & NOCT Physics Guide",
    "03_malaysia_solar_atap_nem_dispatch.md": "Malaysia Solar ATAP & NEM Dispatch Guide",
}


def format_answer_for_display(text: str) -> str:
    """Replace raw knowledge-base markdown filenames with friendly titles for display only."""
    formatted = text
    for raw_name, friendly_title in SOURCE_DISPLAY_NAMES.items():
        formatted = formatted.replace(raw_name, friendly_title)
    return formatted

THEMES: dict[str, dict[str, Any]] = {
    "day": {
        "is_light": True,
        "canvas": "#FDF6E7",
        "card": "#FFFDF8",
        "card_alt": "#F5EAD4",
        "plot_bg": "#FAF2E1",
        "nav_bg": "#FFFDF8",
        "nav_btn_bg": "#F7EDD9",
        "nav_btn_active_bg": "#FEF3C7",
        "border": "#E5D3B3",
        "grid": "#EAE0C8",
        "shadow": "#DCC7A1",
        "text": "#1E293B",
        "muted": "#5B6472",
        "accent": "#D97706",
        "accent_text": "#B45309",
        "accent_soft": "rgba(217, 119, 6, 0.12)",
        "accent_glow": "rgba(217, 119, 6, 0.28)",
        "primary_btn_bg": "#D97706",
        "primary_btn_text": "#FFFDF8",
        "primary_btn_border": "#B45309",
        "primary_btn_hover": "#B45309",
        "secondary_btn_hover": "#EFE2C6",
        "secondary_line": "#0284C7",
        "secondary_soft": "rgba(2, 132, 199, 0.12)",
        "alert": "#EA580C",
        "alert_text": "#9A3412",
        "alert_soft": "rgba(234, 88, 12, 0.13)",
        "area_fill": "rgba(217, 119, 6, 0.18)",
        "ripple_bg": "radial-gradient(circle at 28% 45%, rgba(253, 224, 71, 0.55) 0%, rgba(253, 246, 231, 0.92) 55%, rgba(253, 246, 231, 0.0) 100%)",
    },
    "heat": {
        "is_light": True,
        "canvas": "#FFF1E6",
        "card": "#FFFBF7",
        "card_alt": "#FDE4D2",
        "plot_bg": "#FFF6EE",
        "nav_bg": "#FFFBF7",
        "nav_btn_bg": "#FDE6D5",
        "nav_btn_active_bg": "#FED7AA",
        "border": "#F1C6A8",
        "grid": "#F5D6BF",
        "shadow": "#E5B492",
        "text": "#271C19",
        "muted": "#6E564F",
        "accent": "#EA580C",
        "accent_text": "#C2410C",
        "accent_soft": "rgba(234, 88, 12, 0.12)",
        "accent_glow": "rgba(234, 88, 12, 0.28)",
        "primary_btn_bg": "#EA580C",
        "primary_btn_text": "#FFFBF7",
        "primary_btn_border": "#C2410C",
        "primary_btn_hover": "#C2410C",
        "secondary_btn_hover": "#FBD7BE",
        "secondary_line": "#0284C7",
        "secondary_soft": "rgba(2, 132, 199, 0.12)",
        "alert": "#DC2626",
        "alert_text": "#991B1B",
        "alert_soft": "rgba(220, 38, 38, 0.12)",
        "area_fill": "rgba(234, 88, 12, 0.18)",
        "ripple_bg": "radial-gradient(circle at 28% 45%, rgba(251, 146, 60, 0.55) 0%, rgba(255, 241, 230, 0.92) 55%, rgba(255, 241, 230, 0.0) 100%)",
    },
    "night": {
        "is_light": False,
        "canvas": "#111927",
        "card": "#1B2738",
        "card_alt": "#15202F",
        "plot_bg": "#111927",
        "nav_bg": "#172232",
        "nav_btn_bg": "#1B2738",
        "nav_btn_active_bg": "#24354C",
        "border": "#324660",
        "grid": "#223247",
        "shadow": "#090E17",
        "text": "#F4F6F8",
        "muted": "#9FB3C8",
        "accent": "#F5B041",
        "accent_text": "#F5B041",
        "accent_soft": "rgba(245, 176, 65, 0.14)",
        "accent_glow": "rgba(245, 176, 65, 0.42)",
        "primary_btn_bg": "#F5B041",
        "primary_btn_text": "#111927",
        "primary_btn_border": "#FDE68A",
        "primary_btn_hover": "#F8C466",
        "secondary_btn_hover": "#25364C",
        "secondary_line": "#60A5FA",
        "secondary_soft": "rgba(96, 165, 250, 0.15)",
        "alert": "#F97316",
        "alert_text": "#FDBA74",
        "alert_soft": "rgba(249, 115, 22, 0.16)",
        "area_fill": "rgba(245, 176, 65, 0.20)",
        "ripple_bg": "radial-gradient(circle at 28% 45%, rgba(50, 70, 96, 0.72) 0%, rgba(17, 25, 39, 0.94) 55%, rgba(17, 25, 39, 0.0) 100%)",
    },
    "dropout": {
        "is_light": False,
        "canvas": "#181C24",
        "card": "#222834",
        "card_alt": "#1B202A",
        "plot_bg": "#181C24",
        "nav_bg": "#1D222D",
        "nav_btn_bg": "#222834",
        "nav_btn_active_bg": "#2F2929",
        "border": "#3E3535",
        "grid": "#2B313E",
        "shadow": "#0D1016",
        "text": "#F4F6F8",
        "muted": "#A3B1C2",
        "accent": "#F97316",
        "accent_text": "#FB923C",
        "accent_soft": "rgba(249, 115, 22, 0.15)",
        "accent_glow": "rgba(249, 115, 22, 0.42)",
        "primary_btn_bg": "#F97316",
        "primary_btn_text": "#181C24",
        "primary_btn_border": "#FDBA74",
        "primary_btn_hover": "#FB923C",
        "secondary_btn_hover": "#2D3443",
        "secondary_line": "#60A5FA",
        "secondary_soft": "rgba(96, 165, 250, 0.15)",
        "alert": "#F97316",
        "alert_text": "#FDBA74",
        "alert_soft": "rgba(249, 115, 22, 0.18)",
        "area_fill": "rgba(249, 115, 22, 0.20)",
        "ripple_bg": "radial-gradient(circle at 28% 45%, rgba(249, 115, 22, 0.45) 0%, rgba(24, 28, 36, 0.94) 55%, rgba(24, 28, 36, 0.0) 100%)",
    },
}

WF_DEFAULTS: dict[str, Any] = {
    "wf_time": "12:30",
    "wf_irrad": 0.92,
    "wf_amb": 31.0,
    "wf_noct": True,
    "wf_mod": 59.8,
    "wf_actual_enabled": False,
    "wf_actual_kw": 16200.0,
    "wf_preset": "Clear Noon",
}


st.set_page_config(
    page_title="Solar Forecast · Plant 1",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _compact_html(markup: str) -> str:
    """Strip leading whitespace and empty lines so Markdown never treats HTML/SVG as code blocks."""
    return "\n".join(line.strip() for line in markup.splitlines() if line.strip())


def _render_html(markup: str) -> None:
    """Render raw HTML/SVG/CSS safely without CommonMark indented-code-block artifacts."""
    st.markdown(_compact_html(markup), unsafe_allow_html=True)


def _svg_data_uri(svg_markup: str) -> str:
    """Encode an inline SVG string as a base64 CSS data URI."""
    encoded = base64.b64encode(svg_markup.strip().encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def _logo_svg() -> str:
    """Minimalist 16x16 pixel solar-sun emblem using currentColor."""
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" width="22" height="22" '
        'shape-rendering="crispEdges">'
        '<rect x="6" y="5" width="4" height="6" fill="currentColor"/>'
        '<rect x="5" y="6" width="6" height="4" fill="currentColor"/>'
        '<rect x="7" y="1" width="2" height="2" fill="currentColor"/>'
        '<rect x="7" y="13" width="2" height="2" fill="currentColor"/>'
        '<rect x="1" y="7" width="2" height="2" fill="currentColor"/>'
        '<rect x="13" y="7" width="2" height="2" fill="currentColor"/>'
        '<rect x="3" y="3" width="2" height="2" fill="currentColor"/>'
        '<rect x="11" y="3" width="2" height="2" fill="currentColor"/>'
        '<rect x="3" y="11" width="2" height="2" fill="currentColor"/>'
        '<rect x="11" y="11" width="2" height="2" fill="currentColor"/>'
        "</svg>"
    )


def _nav_icon_svg(tab_id: str) -> str:
    """Return clean, uniform-weight 16x16 single-concept icons using currentColor."""
    if tab_id == "live_forecast":
        # Simple Sun
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" shape-rendering="crispEdges">'
            '<rect x="6" y="6" width="4" height="4" fill="currentColor"/>'
            '<rect x="7" y="1" width="2" height="2" fill="currentColor"/>'
            '<rect x="7" y="13" width="2" height="2" fill="currentColor"/>'
            '<rect x="1" y="7" width="2" height="2" fill="currentColor"/>'
            '<rect x="13" y="7" width="2" height="2" fill="currentColor"/>'
            '<rect x="3" y="3" width="2" height="2" fill="currentColor"/>'
            '<rect x="11" y="3" width="2" height="2" fill="currentColor"/>'
            '<rect x="3" y="11" width="2" height="2" fill="currentColor"/>'
            '<rect x="11" y="11" width="2" height="2" fill="currentColor"/>'
            "</svg>"
        )
    if tab_id == "real_data":
        # Simple 3-Bar Chart
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" shape-rendering="crispEdges">'
            '<rect x="1" y="13" width="14" height="2" fill="currentColor"/>'
            '<rect x="2" y="8" width="2" height="4" fill="currentColor"/>'
            '<rect x="7" y="5" width="2" height="7" fill="currentColor"/>'
            '<rect x="12" y="2" width="2" height="10" fill="currentColor"/>'
            "</svg>"
        )
    if tab_id == "model_accuracy":
        # Simple Microchip
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" shape-rendering="crispEdges">'
            '<rect x="5" y="1" width="2" height="2" fill="currentColor"/>'
            '<rect x="9" y="1" width="2" height="2" fill="currentColor"/>'
            '<rect x="5" y="13" width="2" height="2" fill="currentColor"/>'
            '<rect x="9" y="13" width="2" height="2" fill="currentColor"/>'
            '<rect x="1" y="5" width="2" height="2" fill="currentColor"/>'
            '<rect x="1" y="9" width="2" height="2" fill="currentColor"/>'
            '<rect x="13" y="5" width="2" height="2" fill="currentColor"/>'
            '<rect x="13" y="9" width="2" height="2" fill="currentColor"/>'
            '<rect x="4" y="4" width="8" height="2" fill="currentColor"/>'
            '<rect x="4" y="10" width="8" height="2" fill="currentColor"/>'
            '<rect x="4" y="6" width="2" height="4" fill="currentColor"/>'
            '<rect x="10" y="6" width="2" height="4" fill="currentColor"/>'
            "</svg>"
        )
    # ai_assistant: Simple Robot Head
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" shape-rendering="crispEdges">'
        '<rect x="7" y="1" width="2" height="3" fill="currentColor"/>'
        '<rect x="0" y="7" width="2" height="3" fill="currentColor"/>'
        '<rect x="14" y="7" width="2" height="3" fill="currentColor"/>'
        '<rect x="2" y="4" width="12" height="2" fill="currentColor"/>'
        '<rect x="2" y="12" width="12" height="2" fill="currentColor"/>'
        '<rect x="2" y="6" width="2" height="6" fill="currentColor"/>'
        '<rect x="12" y="6" width="2" height="6" fill="currentColor"/>'
        '<rect x="5" y="7" width="2" height="2" fill="currentColor"/>'
        '<rect x="9" y="7" width="2" height="2" fill="currentColor"/>'
        "</svg>"
    )


def _thermometer_svg(temp_c: float, theme: dict[str, Any], is_alert: bool) -> str:
    """Crisp pixel-art thermometer SVG adapted to the active light or dark theme."""
    fill_color = (
        theme["alert"]
        if (is_alert or temp_c >= 60.0)
        else (theme["accent"] if temp_c >= 42.0 else theme["secondary_line"])
    )
    frame_color = theme["muted"]
    tube_bg = theme["canvas"]
    tick_color = theme["border"]
    ratio = float(np.clip((temp_c - 15.0) / 60.0, 0.12, 1.0))
    bar_h = max(2, int(round(ratio * 11)))
    bar_y = 14 - bar_h
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 24" width="28" height="42" '
        'shape-rendering="crispEdges" style="flex-shrink:0;">'
        f'<rect x="6" y="1" width="4" height="2" fill="{frame_color}"/>'
        f'<rect x="5" y="2" width="1" height="13" fill="{frame_color}"/>'
        f'<rect x="10" y="2" width="1" height="13" fill="{frame_color}"/>'
        f'<rect x="6" y="3" width="4" height="12" fill="{tube_bg}"/>'
        f'<rect x="7" y="{bar_y}" width="2" height="{bar_h + 2}" fill="{fill_color}"/>'
        f'<rect x="4" y="15" width="8" height="6" fill="{frame_color}"/>'
        f'<rect x="5" y="14" width="6" height="8" fill="{frame_color}"/>'
        f'<rect x="5" y="16" width="6" height="4" fill="{fill_color}"/>'
        f'<rect x="6" y="15" width="4" height="6" fill="{fill_color}"/>'
        '<rect x="6" y="16" width="1" height="2" fill="#FEF3C7"/>'
        f'<rect x="12" y="4" width="2" height="1" fill="{tick_color}"/>'
        f'<rect x="12" y="7" width="3" height="1" fill="{tick_color}"/>'
        f'<rect x="12" y="10" width="2" height="1" fill="{tick_color}"/>'
        "</svg>"
    )


def _load_asset_data_uri(filename: str) -> str | None:
    """Return a PNG data URI if src/app/assets/<filename> exists, else None."""
    path = ASSETS_DIR / filename
    if not path.is_file():
        return None
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _build_pixel_solar_scene_svg(
    predicted_kw: float,
    irrad: float,
    amb_temp: float,
    mod_temp: float,
    is_night: bool,
    is_fault: bool,
    theme: dict[str, Any],
) -> str:
    """
    Build a crisp pixel-art SVG solar farm scene reflecting sunny day, high heat,
    cloudy sky, stormy dropout fault, and starry night.
    """
    if is_night:
        mode = "night"
        sky_bands = ["#0B1422", "#111F33", "#162A44", "#1D3554", "#244062"]
        hill_far = "#1C2E3F"
        hill_mid = "#1B3B3A"
        hill_near = "#142E2C"
        hill_stripe = "#1F443F"
        title_color = "#F4F6F8"
        subtitle_color = "#9FB3C8"
        panel_base = "#18283E"
        panel_glint = "#355C85"
        panel_frame = "#6E859E"
        line_color = "#9FB3C8"
    elif is_fault:
        mode = "dropout"
        sky_bands = ["#232D3F", "#313E54", "#41516B", "#556883", "#6B7E98"]
        hill_far = "#3F4B4E"
        hill_mid = "#39523F"
        hill_near = "#2A3E30"
        hill_stripe = "#4B664D"
        title_color = "#F4F6F8"
        subtitle_color = "#CBD5E1"
        panel_base = "#1B293E"
        panel_glint = "#4A6E94"
        panel_frame = "#CBD5E1"
        line_color = "#E2E8F0"
    elif amb_temp >= 35.0 or mod_temp >= 64.0:
        mode = "heat"
        sky_bands = ["#D97724", "#E68A2E", "#F5B041", "#F8C868", "#FDE09E"]
        hill_far = "#B7953B"
        hill_mid = "#6F8F3D"
        hill_near = "#4B6B2B"
        hill_stripe = "#85A349"
        title_color = "#1E1613"
        subtitle_color = "#4A3229"
        panel_base = "#1E3A5F"
        panel_glint = "#5DADE2"
        panel_frame = "#E2E8F0"
        line_color = "#1E293B"
    elif irrad < 0.45:
        mode = "cloudy"
        sky_bands = ["#527EA3", "#6B98BD", "#8BB4D4", "#AFCDE3", "#CFE1EE"]
        hill_far = "#5E8B63"
        hill_mid = "#4D8247"
        hill_near = "#376634"
        hill_stripe = "#649956"
        title_color = "#1E293B"
        subtitle_color = "#334155"
        panel_base = "#1C3554"
        panel_glint = "#5DADE2"
        panel_frame = "#CBD5E1"
        line_color = "#1E293B"
    else:
        mode = "sunny"
        sky_bands = ["#F5B041", "#F8C25C", "#FAD67E", "#FCE6A6", "#FEF3C7"]
        hill_far = "#D4A847"
        hill_mid = "#6FA342"
        hill_near = "#487B32"
        hill_stripe = "#84B84E"
        title_color = "#1E293B"
        subtitle_color = "#475569"
        panel_base = "#1D3B60"
        panel_glint = "#5DADE2"
        panel_frame = "#E2E8F0"
        line_color = "#1E293B"

    band_rects = []
    band_h = 44
    for idx, col in enumerate(sky_bands):
        band_rects.append(
            f'<rect x="0" y="{idx * band_h}" width="480" height="{band_h + 2}" fill="{col}"/>'
        )

    celestial = []
    if mode == "night":
        stars = [
            (38, 26, 4), (92, 50, 3), (156, 22, 4), (218, 42, 3), (264, 18, 4),
            (308, 56, 3), (344, 28, 4), (442, 36, 3), (420, 128, 3), (280, 96, 3),
            (188, 108, 3), (62, 122, 3), (332, 118, 4), (452, 92, 3),
        ]
        for sx, sy, sz in stars:
            celestial.append(
                f'<rect x="{sx}" y="{sy}" width="{sz}" height="{sz}" fill="#FDE68A" opacity="0.9"/>'
            )
        celestial.append('<rect x="372" y="34" width="38" height="38" fill="#FDE68A"/>')
        celestial.append('<rect x="366" y="40" width="50" height="26" fill="#FDE68A"/>')
        celestial.append('<rect x="378" y="28" width="26" height="50" fill="#FDE68A"/>')
        celestial.append('<rect x="384" y="32" width="32" height="32" fill="#111F33"/>')
        celestial.append('<rect x="388" y="28" width="28" height="30" fill="#111F33"/>')
    elif mode == "dropout":
        # Veiled sun + storm clouds + subtle lightning glint
        celestial.append('<rect x="366" y="42" width="44" height="44" fill="#F5B041" opacity="0.45"/>')
        celestial.append('<rect x="374" y="50" width="28" height="28" fill="#FDE68A" opacity="0.6"/>')
        celestial.append(
            '<rect x="284" y="66" width="118" height="24" fill="#364459"/>'
            '<rect x="304" y="50" width="68" height="20" fill="#4B5B73"/>'
            '<rect x="196" y="96" width="92" height="18" fill="#3E4D63"/>'
            '<rect x="216" y="84" width="50" height="14" fill="#556883"/>'
            '<polygon points="342,90 332,110 342,110 334,128 352,104 342,104" fill="#F97316" opacity="0.85"/>'
        )
    else:
        sun_core = "#FFFBEB" if mode == "sunny" else ("#FEF3C7" if mode == "hot" else "#F8FAFC")
        sun_halo = "#FDE68A" if mode == "sunny" else ("#F5B041" if mode == "hot" else "#E2E8F0")
        ray_opacity = "0.26" if mode != "cloudy" else "0.14"
        celestial.append(
            f'<polygon points="388,68 180,0 245,0" fill="{sun_core}" opacity="{ray_opacity}"/>'
            f'<polygon points="388,68 40,0 110,0" fill="{sun_core}" opacity="{ray_opacity}"/>'
            f'<polygon points="388,68 0,72 0,132" fill="{sun_core}" opacity="{ray_opacity}"/>'
            f'<polygon points="388,68 480,150 480,205" fill="{sun_core}" opacity="{ray_opacity}"/>'
        )
        celestial.append(f'<rect x="356" y="34" width="64" height="64" fill="{sun_halo}" opacity="0.45"/>')
        celestial.append(f'<rect x="364" y="42" width="48" height="48" fill="{sun_halo}"/>')
        celestial.append(f'<rect x="370" y="36" width="36" height="60" fill="{sun_halo}"/>')
        celestial.append(f'<rect x="358" y="48" width="60" height="36" fill="{sun_halo}"/>')
        celestial.append(f'<rect x="370" y="48" width="36" height="36" fill="{sun_core}"/>')
        celestial.append(f'<rect x="376" y="42" width="24" height="48" fill="{sun_core}"/>')
        celestial.append(f'<rect x="364" y="54" width="48" height="24" fill="{sun_core}"/>')
        if mode == "cloudy":
            celestial.append(
                '<rect x="290" y="64" width="96" height="22" fill="#E2E8F0"/>'
                '<rect x="306" y="50" width="56" height="18" fill="#F8FAFC"/>'
                '<rect x="192" y="102" width="76" height="16" fill="#E2E8F0" opacity="0.9"/>'
                '<rect x="208" y="92" width="40" height="12" fill="#F8FAFC" opacity="0.9"/>'
            )

    landscape = (
        f'<polygon points="0,208 60,188 140,192 220,210 310,190 400,178 480,194 480,430 0,430" fill="{hill_far}"/>'
        f'<polygon points="270,215 350,192 435,190 480,204 480,224 395,212 310,226" fill="{hill_stripe}" opacity="0.5"/>'
        f'<polygon points="0,220 90,198 185,204 285,228 380,222 480,242 480,430 0,430" fill="{hill_mid}"/>'
        f'<polygon points="0,236 100,216 210,228 315,250 480,262 480,280 300,268 180,246 70,242 0,254" fill="{hill_stripe}" opacity="0.65"/>'
        f'<polygon points="0,268 125,258 265,274 395,278 480,290 480,430 0,430" fill="{hill_near}"/>'
        f'<rect x="14" y="346" width="12" height="8" fill="{hill_mid}"/>'
        f'<rect x="26" y="354" width="16" height="10" fill="{hill_stripe}"/>'
        f'<rect x="444" y="362" width="14" height="8" fill="{hill_mid}"/>'
    )

    def _panel(x: int, y: int, w: int, h: int, skew: int, faulted: bool = False) -> str:
        p1 = f"{x},{y}"
        p2 = f"{x + w},{y - skew}"
        p3 = f"{x + w + 18},{y + h - skew}"
        p4 = f"{x + 18},{y + h}"
        ip1 = f"{x + 4},{y + 3}"
        ip2 = f"{x + w - 2},{y - skew + 3}"
        ip3 = f"{x + w + 14},{y + h - skew - 3}"
        ip4 = f"{x + 20},{y + h - 3}"
        sh = (
            f'<polygon points="{x + 12},{y + h + 10} {x + w + 14},{y + h - skew + 8} '
            f'{x + w + 22},{y + h - skew + 14} {x + 18},{y + h + 16}" fill="#0D141D" opacity="0.30"/>'
        )
        leg_x1 = x + 22
        leg_y1 = y + h - 1
        leg_x2 = x + w - 6
        leg_y2 = y + h - skew - 1
        legs = (
            f'<rect x="{leg_x1}" y="{leg_y1}" width="4" height="15" fill="#94A3B8"/>'
            f'<rect x="{leg_x2}" y="{leg_y2}" width="4" height="14" fill="#94A3B8"/>'
            f'<rect x="{leg_x1 - 3}" y="{leg_y1 + 13}" width="10" height="3" fill="#64748B"/>'
            f'<rect x="{leg_x2 - 3}" y="{leg_y2 + 12}" width="10" height="3" fill="#64748B"/>'
        )
        grids = []
        for frac in (0.25, 0.5, 0.75):
            gx1 = int(x + 4 + (w - 6) * frac)
            gy1 = int(y + 3 - skew * frac)
            gx2 = gx1 + 14
            gy2 = gy1 + h - 6
            grids.append(
                f'<line x1="{gx1}" y1="{gy1}" x2="{gx2}" y2="{gy2}" stroke="#9FB3C8" stroke-width="1.1" opacity="0.7"/>'
            )
        mid_y_l = int(y + h * 0.5)
        mid_y_r = int(y - skew + h * 0.5)
        grids.append(
            f'<line x1="{x + 11}" y1="{mid_y_l}" x2="{x + w + 7}" y2="{mid_y_r}" stroke="#9FB3C8" stroke-width="1.1" opacity="0.7"/>'
        )
        if faulted:
            cx = x + w // 2 + 6
            cy = y + h // 2 - skew // 2
            overlay = (
                f'<polygon points="{ip1} {ip2} {ip3} {ip4}" fill="#F97316" opacity="0.34"/>'
                f'<rect x="{cx - 7}" y="{cy - 7}" width="14" height="14" fill="#181C24" stroke="#F97316" stroke-width="2"/>'
                f'<rect x="{cx - 1}" y="{cy - 4}" width="2" height="5" fill="#FDBA74"/>'
                f'<rect x="{cx - 1}" y="{cy + 3}" width="2" height="2" fill="#FDBA74"/>'
            )
        else:
            overlay = (
                f'<polygon points="{x + 8},{y + 5} {x + 28},{y + 3} {x + 40},{y + h - 5} {x + 22},{y + h - 5}" '
                f'fill="{panel_glint}" opacity="0.38"/>'
            )
        return (
            sh
            + legs
            + f'<polygon points="{p1} {p2} {p3} {p4}" fill="{panel_frame}" stroke="#1F2D3D" stroke-width="1.5"/>'
            + f'<polygon points="{ip1} {ip2} {ip3} {ip4}" fill="{panel_base}"/>'
            + "".join(grids)
            + overlay
        )

    panels = [
        _panel(40, 258, 66, 26, 8, faulted=False),
        _panel(116, 248, 66, 26, 8, faulted=is_fault),
        _panel(192, 238, 66, 26, 8, faulted=False),
        _panel(62, 294, 80, 32, 10, faulted=False),
        _panel(154, 282, 80, 32, 10, faulted=is_fault),
        _panel(246, 270, 80, 32, 10, faulted=False),
        _panel(104, 336, 98, 40, 12, faulted=False),
        _panel(218, 322, 98, 40, 12, faulted=is_fault),
        _panel(332, 308, 92, 38, 12, faulted=False),
    ]

    out_label = f"Output: {predicted_kw:,.0f} kW"
    sun_label = f"Sunlight: {irrad:.2f} kW/m²"
    pill_bg = theme["card"]
    pill_out_border = theme["alert"] if is_fault else theme["accent"]
    pill_out_text = theme["alert_text"] if is_fault else theme["accent_text"]
    pill_sun_border = theme["secondary_line"]
    pill_sun_text = theme["text"]

    callouts = (
        f'<polyline points="154,262 178,204 200,204" fill="none" stroke="{line_color}" stroke-width="2"/>'
        f'<rect x="150" y="258" width="7" height="7" fill="{theme["accent"]}" stroke="{theme["canvas"]}" stroke-width="1.5"/>'
        f'<rect x="200" y="185" width="194" height="34" rx="5" fill="{pill_bg}" fill-opacity="0.95" stroke="{pill_out_border}" stroke-width="2"/>'
        f'<text x="212" y="207" fill="{pill_out_text}" font-family="\'JetBrains Mono\', monospace" font-size="13" font-weight="600">{out_label}</text>'
        f'<polyline points="274,344 292,391 302,391" fill="none" stroke="{line_color}" stroke-width="2"/>'
        f'<rect x="270" y="340" width="7" height="7" fill="{theme["secondary_line"]}" stroke="{theme["canvas"]}" stroke-width="1.5"/>'
        f'<rect x="302" y="373" width="170" height="34" rx="5" fill="{pill_bg}" fill-opacity="0.95" stroke="{pill_sun_border}" stroke-width="2"/>'
        f'<text x="313" y="395" fill="{pill_sun_text}" font-family="\'JetBrains Mono\', monospace" font-size="12.5" font-weight="600">{sun_label}</text>'
    )

    title_svg = (
        f'<text x="22" y="48" fill="{title_color}" font-family="\'Pixelify Sans\', sans-serif" font-size="27" font-weight="700" letter-spacing="0.5">SOLAR FORECAST</text>'
        f'<text x="22" y="72" fill="{subtitle_color}" font-family="\'JetBrains Mono\', monospace" font-size="14" font-weight="600" letter-spacing="1.6">PLANT 1</text>'
    )

    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 424" width="100%" '
        'style="display:block; width:100%; height:auto;" shape-rendering="crispEdges">'
        + "".join(band_rects)
        + "".join(celestial)
        + landscape
        + "".join(panels)
        + title_svg
        + callouts
        + "</svg>"
    )


def inject_dynamic_solar_css(
    active_tab: str,
    theme: dict[str, Any],
    emit_ripple: bool,
    ripple_id: int,
) -> None:
    """Inject typography, dynamic light/dark theme tokens, nav icons, and radial reveal."""
    nav_button_rules = []
    for tab_id, label in NAV_ITEMS:
        is_active = active_tab == tab_id
        icon_uri = _svg_data_uri(_nav_icon_svg(tab_id))
        border_col = theme["accent"] if is_active else theme["border"]
        bg_col = theme["nav_btn_active_bg"] if is_active else theme["nav_btn_bg"]
        icon_col = theme["accent"] if is_active else theme["muted"]
        shadow = (
            f"0 0 12px {theme['accent_glow']}, 0 2px 0 {theme['shadow']}"
            if is_active
            else f"0 2px 0 {theme['shadow']}"
        )
        nav_button_rules.append(
            f"""
            .stApp .st-key-nav_btn_{tab_id} button,
            .stApp .st-key-nav_btn_{tab_id} button[kind="secondary"] {{
                width: 44px !important;
                min-width: 44px !important;
                max-width: 44px !important;
                height: 44px !important;
                padding: 0 !important;
                margin: 0 auto !important;
                display: inline-flex !important;
                align-items: center !important;
                justify-content: center !important;
                color: {icon_col} !important;
                background-color: {bg_col} !important;
                border: 2px solid {border_col} !important;
                border-radius: 7px !important;
                box-shadow: {shadow} !important;
                position: relative !important;
                transition: transform 0.14s ease, color 0.18s ease, background-color 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease !important;
            }}
            .stApp .st-key-nav_btn_{tab_id} button::before {{
                content: "";
                position: absolute;
                top: 50%;
                left: 50%;
                transform: translate(-50%, -50%);
                width: 20px;
                height: 20px;
                background-color: currentColor;
                -webkit-mask-image: url("{icon_uri}");
                mask-image: url("{icon_uri}");
                -webkit-mask-repeat: no-repeat;
                mask-repeat: no-repeat;
                -webkit-mask-position: center;
                mask-position: center;
                -webkit-mask-size: 20px 20px;
                mask-size: 20px 20px;
                pointer-events: none;
            }}
            .stApp .st-key-nav_btn_{tab_id} button:hover,
            .stApp .st-key-nav_btn_{tab_id} button[kind="secondary"]:hover {{
                color: {theme["accent"]} !important;
                border-color: {theme["accent"]} !important;
                background-color: {theme["nav_btn_active_bg"]} !important;
                transform: translateY(-1px) !important;
            }}
            .stApp .st-key-nav_btn_{tab_id} button:focus,
            .stApp .st-key-nav_btn_{tab_id} button:focus-visible {{
                outline: none !important;
                box-shadow: {shadow} !important;
            }}
            .stApp .st-key-nav_btn_{tab_id} button > div,
            .stApp .st-key-nav_btn_{tab_id} button p,
            .stApp .st-key-nav_btn_{tab_id} button [data-testid="stMarkdownContainer"] {{
                position: absolute !important;
                width: 1px !important;
                height: 1px !important;
                padding: 0 !important;
                margin: -1px !important;
                overflow: hidden !important;
                clip: rect(0, 0, 0, 0) !important;
                white-space: nowrap !important;
                border: 0 !important;
            }}
            .stApp .st-key-nav_btn_{tab_id} button::after {{
                content: "{label}";
                position: absolute;
                top: calc(100% + 8px);
                left: 50%;
                transform: translateX(-50%) translateY(-2px);
                background: {theme["card"]};
                color: {theme["text"]};
                border: 2px solid {theme["border"]};
                border-radius: 5px;
                padding: 4px 9px;
                font-family: 'Inter', sans-serif;
                font-size: 11px;
                font-weight: 600;
                white-space: nowrap;
                opacity: 0;
                pointer-events: none;
                z-index: 9998;
                box-shadow: 0 2px 0 {theme["shadow"]};
                transition: opacity 0.15s ease, transform 0.15s ease;
            }}
            .stApp .st-key-nav_btn_{tab_id} button:hover::after {{
                opacity: 1;
                transform: translateX(-50%) translateY(0);
            }}
            """
        )

    ripple_css = ""
    if emit_ripple:
        ripple_css = f"""
        @keyframes solarRadialReveal_{ripple_id} {{
            0% {{
                clip-path: circle(0% at 28% 45%);
                opacity: 0.92;
            }}
            60% {{
                opacity: 0.48;
            }}
            100% {{
                clip-path: circle(155% at 28% 45%);
                opacity: 0;
            }}
        }}
        #solar-theme-ripple-{ripple_id} {{
            position: fixed;
            inset: 0;
            pointer-events: none;
            z-index: 9999;
            background: {theme["ripple_bg"]};
            animation: solarRadialReveal_{ripple_id} 0.65s cubic-bezier(0.22, 1, 0.36, 1) forwards;
        }}
        """

    track_bg = theme["border"]
    css = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&family=Oxanium:wght@600;700&family=Pixelify+Sans:wght@500;600;700&display=swap');

    /* Hide Default Streamlit Chrome */
    header[data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    #MainMenu,
    footer {{
        display: none !important;
        height: 0 !important;
    }}

    /* Global Canvas & Smooth Theme Transitions */
    html, body, [data-testid="stAppViewContainer"], [data-testid="stAppViewBlockContainer"], .stApp {{
        background-color: {theme["canvas"]} !important;
        color: {theme["text"]} !important;
        font-family: 'Inter', sans-serif !important;
        transition: background-color 0.5s ease, color 0.4s ease !important;
    }}
    section[data-testid="stMain"] [data-testid="stMainBlockContainer"],
    [data-testid="stMainBlockContainer"],
    .block-container {{
        padding-top: 0.9rem !important;
        padding-bottom: 1.5rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        max-width: 1320px !important;
        width: 100% !important;
        margin-left: auto !important;
        margin-right: auto !important;
        color: {theme["text"]} !important;
    }}

    /* Ensure Markdown, Labels, Captions, Alerts & Toggles Have Full Contrast in Light & Dark Modes */
    [data-testid="stMarkdownContainer"],
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] strong,
    [data-testid="stMarkdownContainer"] h1,
    [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMarkdownContainer"] h3,
    [data-testid="stMarkdownContainer"] h4,
    [data-testid="stWidgetLabel"] label,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stCheckbox"] label,
    [data-testid="stCheckbox"] p {{
        color: {theme["text"]} !important;
        font-family: 'Inter', sans-serif !important;
    }}
    [data-testid="stMarkdownContainer"] table {{
        width: 100%;
        border-collapse: collapse;
        color: {theme["text"]} !important;
        border: 1px solid {theme["border"]};
    }}
    [data-testid="stMarkdownContainer"] th {{
        background-color: {theme["card_alt"]} !important;
        color: {theme["text"]} !important;
        border: 1px solid {theme["border"]} !important;
        padding: 0.4rem 0.6rem;
    }}
    [data-testid="stMarkdownContainer"] td {{
        color: {theme["text"]} !important;
        border: 1px solid {theme["border"]} !important;
        padding: 0.4rem 0.6rem;
        font-family: 'JetBrains Mono', monospace;
    }}
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p {{
        color: {theme["muted"]} !important;
        font-family: 'Inter', sans-serif !important;
    }}
    [data-testid="stTooltipHoverTarget"] svg {{
        color: {theme["muted"]} !important;
        fill: {theme["muted"]} !important;
    }}
    [data-baseweb="tooltip"] > div,
    [data-testid="stTooltipContent"] {{
        background-color: {theme["card"]} !important;
        color: {theme["text"]} !important;
        border: 1px solid {theme["border"]} !important;
        box-shadow: 0 3px 10px rgba(0, 0, 0, 0.18) !important;
    }}
    [data-baseweb="tooltip"] p {{
        color: {theme["text"]} !important;
    }}
    [data-testid="stCheckbox"] label > div:first-of-type,
    label[data-baseweb="checkbox"] > div:first-of-type {{
        background-color: {theme["border"]} !important;
        border: 1.5px solid {theme["muted"]} !important;
    }}
    [data-testid="stCheckbox"] label:has(input:checked) > div:first-of-type,
    label[data-baseweb="checkbox"]:has(input:checked) > div:first-of-type {{
        background-color: {theme["accent"]} !important;
        border-color: {theme["primary_btn_border"]} !important;
    }}
    [data-testid="stCheckbox"] label > div:first-of-type > div,
    label[data-baseweb="checkbox"] > div:first-of-type > div {{
        background-color: {theme["card"]} !important;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.28) !important;
    }}
    [data-testid="stSpinner"] p,
    [data-testid="stAlert"] p,
    [data-testid="stAlert"] span {{
        color: {theme["text"]} !important;
    }}
    [data-testid="stAlert"] {{
        background-color: {theme["card_alt"]} !important;
        border: 1px solid {theme["border"]} !important;
        color: {theme["text"]} !important;
    }}

    /* Smooth Tab Morph-In Transition */
    @keyframes tabMorphIn {{
        0% {{
            opacity: 0;
            transform: translateY(6px) scale(0.992);
        }}
        100% {{
            opacity: 1;
            transform: translateY(0) scale(1);
        }}
    }}
    .st-key-tab_stage_live_forecast,
    .st-key-tab_stage_real_data,
    .st-key-tab_stage_model_accuracy,
    .st-key-tab_stage_ai_assistant {{
        animation: tabMorphIn 0.28s cubic-bezier(0.22, 1, 0.36, 1) both;
    }}

    {ripple_css}

    /* Minimal Top Navigation Bar */
    .st-key-top_nav_bar {{
        background-color: {theme["nav_bg"]} !important;
        border: 2px solid {theme["border"]} !important;
        border-radius: 8px !important;
        padding: 0.45rem 0.9rem !important;
        margin-bottom: 0.95rem !important;
        box-shadow: 0 3px 0 {theme["shadow"]} !important;
        transition: background-color 0.5s ease, border-color 0.4s ease !important;
    }}
    .st-key-top_nav_bar [data-testid="stHorizontalBlock"] {{
        display: flex !important;
        align-items: center !important;
    }}
    .st-key-top_nav_bar [data-testid="stColumn"] {{
        display: flex !important;
        flex-direction: column !important;
        justify-content: center !important;
    }}
    .st-key-top_nav_bar [data-testid="stVerticalBlock"],
    .st-key-top_nav_bar [data-testid="stElementContainer"],
    .st-key-top_nav_bar [data-testid="stMarkdown"],
    .st-key-top_nav_bar [data-testid="stMarkdownContainer"],
    .st-key-top_nav_bar [data-testid="stButton"] {{
        display: flex !important;
        align-items: center !important;
        margin-top: 0 !important;
        margin-bottom: 0 !important;
        padding-top: 0 !important;
        padding-bottom: 0 !important;
        gap: 0 !important;
    }}
    .st-key-top_nav_bar [data-testid="stButton"] {{
        justify-content: center !important;
    }}
    .nav-logo-box {{
        display: flex;
        align-items: center;
        justify-content: center;
        width: 42px;
        height: 42px;
        margin: 0 !important;
        line-height: 0;
        border-radius: 7px;
        border: 2px solid {theme["border"]};
        background-color: {theme["nav_btn_bg"]};
        color: {theme["accent"]};
        box-shadow: 0 2px 0 {theme["shadow"]};
        transition: background-color 0.5s ease, border-color 0.4s ease, color 0.4s ease;
    }}

    /* Top nav button rules placed cleanly before general button fallbacks avoided by higher specificity */

    /* Cards & Typography Hierarchy */
    .pixel-card {{
        background-color: {theme["card"]};
        border: 2px solid {theme["border"]};
        border-radius: 6px;
        padding: 0.85rem 1.0rem;
        box-shadow: 0 3px 0 {theme["shadow"]};
        box-sizing: border-box;
        transition: background-color 0.5s ease, color 0.4s ease, border-color 0.4s ease;
    }}
    .pixel-card-accent {{
        border-color: {theme["accent"]};
        box-shadow: 0 3px 0 {theme["shadow"]}, 0 0 12px {theme["accent_glow"]};
    }}
    .pixel-card-alert {{
        border-color: {theme["alert"]};
        box-shadow: 0 3px 0 {theme["shadow"]}, 0 0 12px {theme["alert_soft"]};
    }}
    .pixel-card-label {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: {theme["muted"]};
        margin-bottom: 0.25rem;
    }}
    .kpi-row {{
        display: flex;
        align-items: baseline;
        flex-wrap: nowrap;
        white-space: nowrap;
    }}
    .pixel-kpi-hero-num {{
        font-family: 'Oxanium', sans-serif;
        font-size: 30px;
        font-weight: 700;
        letter-spacing: 0.02em;
        font-variant-numeric: tabular-nums;
        font-synthesis: none;
        color: {theme["accent_text"]};
        line-height: 1.08;
    }}
    .pixel-kpi-num {{
        font-family: 'Oxanium', sans-serif;
        font-size: 26px;
        font-weight: 600;
        letter-spacing: 0.02em;
        font-variant-numeric: tabular-nums;
        font-synthesis: none;
        color: {theme["text"]};
        line-height: 1.1;
    }}
    .mono-unit {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.90rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        text-transform: none;
        margin-left: 0.30rem;
    }}
    .pixel-kpi-sub {{
        font-family: 'Inter', sans-serif;
        font-size: 0.80rem;
        color: {theme["muted"]};
        margin-top: 0.28rem;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }}
    .pixel-kpi-equal {{
        min-height: 114px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }}
    .pixel-status-badge {{
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        padding: 0.18rem 0.50rem;
        border-radius: 4px;
        margin-top: 0.2rem;
        white-space: nowrap;
    }}
    .badge-normal {{
        background: {theme["secondary_soft"]};
        color: {theme["secondary_line"]};
        border: 1px solid {theme["secondary_line"]};
    }}
    .badge-night {{
        background: {theme["card_alt"]};
        color: {theme["muted"]};
        border: 1px solid {theme["border"]};
    }}
    .badge-alert {{
        background: {theme["alert_soft"]};
        color: {theme["alert_text"]};
        border: 1px solid {theme["alert"]};
    }}

    /* Left Hero Solar Frame */
    .solar-scene-frame {{
        border: 2px solid {theme["border"]};
        border-radius: 6px;
        overflow: hidden;
        background-color: {theme["card"]};
        box-shadow: 0 3px 0 {theme["shadow"]};
        margin-bottom: 0.55rem;
        position: relative;
        transition: background-color 0.5s ease, border-color 0.4s ease;
    }}
    .solar-scene-overlay-title {{
        position: absolute;
        top: 16px;
        left: 18px;
        font-family: 'Pixelify Sans', sans-serif;
        font-size: 1.65rem;
        font-weight: 600;
        line-height: 1.15;
        z-index: 2;
    }}
    .solar-scene-overlay-sub {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85rem;
        font-weight: 600;
        letter-spacing: 0.08em;
    }}
    .solar-scene-pill-top {{
        position: absolute;
        top: 44%;
        right: 10%;
        background: {theme["card"]};
        border: 2px solid {theme["accent"]};
        border-radius: 5px;
        padding: 4px 10px;
        color: {theme["accent_text"]};
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.80rem;
        font-weight: 600;
        z-index: 2;
    }}
    .solar-scene-pill-bottom {{
        position: absolute;
        bottom: 14px;
        right: 14px;
        background: {theme["card"]};
        border: 2px solid {theme["secondary_line"]};
        border-radius: 5px;
        padding: 4px 10px;
        color: {theme["text"]};
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        font-weight: 600;
        z-index: 2;
    }}

    /* Keyed Card Containers Across Tabs 1-4 */
    .st-key-ctrl_time_card,
    .st-key-ctrl_sun_card,
    .st-key-ctrl_temp_card,
    .st-key-ctrl_mod_card,
    .st-key-cycle_curve_card,
    .st-key-real_top_card,
    .st-key-chart_card_1,
    .st-key-chart_card_2,
    .st-key-chart_card_3,
    .st-key-batch_chart_card,
    .st-key-agent_input_card,
    .st-key-agent_answer_card {{
        background-color: {theme["card"]} !important;
        border: 2px solid {theme["border"]} !important;
        border-radius: 6px !important;
        padding: 0.72rem 0.95rem !important;
        box-shadow: 0 3px 0 {theme["shadow"]} !important;
        margin-bottom: 0.55rem !important;
        transition: background-color 0.5s ease, border-color 0.4s ease !important;
    }}
    .st-key-agent_answer_card {{
        border-top: 3px solid {theme["accent"]} !important;
    }}
    .st-key-agent_answer_card [data-testid="stMarkdownContainer"] h2,
    .st-key-agent_answer_card h2 {{
        font-size: 1.15rem !important;
        font-weight: 700 !important;
        line-height: 1.3 !important;
        margin: 0.75rem 0 0.35rem 0 !important;
        padding: 0 !important;
    }}
    .st-key-agent_answer_card [data-testid="stMarkdownContainer"] h3,
    .st-key-agent_answer_card h3 {{
        font-size: 1.0rem !important;
        font-weight: 700 !important;
        line-height: 1.35 !important;
        margin: 0.65rem 0 0.30rem 0 !important;
        padding: 0 !important;
    }}
    .ctrl-header {{
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin-bottom: 0.15rem;
    }}
    .ctrl-title {{
        font-family: 'Inter', sans-serif;
        font-size: 0.84rem;
        font-weight: 600;
        color: {theme["muted"]};
    }}
    .ctrl-readout {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.90rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        text-transform: none;
        color: {theme["text"]};
        white-space: nowrap;
    }}

    /* Dynamic Scenario Sliders */
    [data-testid="stSlider"] [role="slider"] {{
        background-color: {theme["accent"]} !important;
        border: 2px solid {theme["primary_btn_border"]} !important;
        width: 18px !important;
        height: 18px !important;
        border-radius: 4px !important;
        box-shadow: 0 2px 0 {theme["shadow"]} !important;
    }}
    [data-testid="stSliderThumbValue"],
    [data-testid="stSlider"] [data-testid="stThumbValue"] {{
        display: none !important;
    }}
    [data-testid="stSlider"] div[data-baseweb="slider"] > div > div {{
        background-color: {track_bg} !important;
    }}
    [data-testid="stSlider"] div[data-baseweb="slider"] > div > div > div:first-child {{
        background: {theme["accent"]} !important;
    }}
    [data-testid="stSliderTickBar"] {{
        color: {theme["muted"]} !important;
    }}

    /* Theme-Synced Buttons */
    .stButton > button,
    .stDownloadButton > button {{
        border-radius: 5px !important;
        border: 2px solid {theme["border"]} !important;
        box-shadow: 0 2px 0 {theme["shadow"]} !important;
        font-family: 'Inter', sans-serif !important;
        font-weight: 600 !important;
        font-size: 0.84rem !important;
        transition: transform 0.12s ease, background-color 0.25s ease, border-color 0.25s ease, color 0.25s ease !important;
    }}
    .stButton > button[kind="secondary"],
    .stDownloadButton > button {{
        background-color: {theme["card"]} !important;
        color: {theme["text"]} !important;
    }}
    .stButton > button[kind="secondary"] p,
    .stDownloadButton > button p {{
        color: {theme["text"]} !important;
    }}
    .stButton > button[kind="secondary"]:hover,
    .stDownloadButton > button:hover {{
        border-color: {theme["accent"]} !important;
        background-color: {theme["secondary_btn_hover"]} !important;
        transform: translateY(-1px) !important;
    }}
    .stButton > button[kind="primary"] {{
        background-color: {theme["primary_btn_bg"]} !important;
        color: {theme["primary_btn_text"]} !important;
        border-color: {theme["primary_btn_border"]} !important;
        font-weight: 700 !important;
    }}
    .stButton > button[kind="primary"] p {{
        color: {theme["primary_btn_text"]} !important;
    }}
    .stButton > button[kind="primary"]:hover {{
        background-color: {theme["primary_btn_hover"]} !important;
        transform: translateY(-1px) !important;
    }}
    .st-key-preset_row [data-testid="stHorizontalBlock"] {{
        gap: 0.42rem !important;
    }}
    .st-key-preset_row .stButton > button {{
        font-size: 0.76rem !important;
        padding: 0.36rem 0.20rem !important;
        white-space: nowrap !important;
    }}

    /* Section Headings & Status Strips */
    .section-heading {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.84rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: {theme["text"]};
        margin: 0.25rem 0 0.65rem 0;
        padding-bottom: 0.35rem;
        border-bottom: 2px solid {theme["border"]};
    }}
    .quiet-summary {{
        font-family: 'Inter', sans-serif;
        font-size: 0.84rem;
        color: {theme["muted"]};
        background-color: {theme["card_alt"]};
        border: 1px solid {theme["border"]};
        border-radius: 5px;
        padding: 0.52rem 0.85rem;
        margin: 0.55rem 0 0.8rem 0;
        transition: background-color 0.5s ease, color 0.4s ease, border-color 0.4s ease;
    }}
    .quiet-summary b {{
        color: {theme["text"]};
        font-family: 'JetBrains Mono', monospace;
        font-weight: 600;
    }}
    .takeaway-strip {{
        background-color: {theme["accent_soft"]};
        border: 2px solid {theme["accent"]};
        border-radius: 6px;
        padding: 0.65rem 0.95rem;
        font-size: 0.88rem;
        color: {theme["text"]};
        margin: 0.65rem 0 1rem 0;
        line-height: 1.5;
    }}
    .alert-strip {{
        background-color: {theme["alert_soft"]};
        border: 2px solid {theme["alert"]};
        border-radius: 6px;
        padding: 0.55rem 0.85rem;
        margin-bottom: 0.55rem;
        font-size: 0.84rem;
        color: {theme["text"]};
        line-height: 1.45;
    }}
    .alert-strip-ok {{
        background-color: {theme["secondary_soft"]};
        border: 2px solid {theme["secondary_line"]};
    }}

    /* Model Comparison & Fault Alerts Tables (100% Theme-Synced) */
    .bench-wrap {{
        background-color: {theme["card"]};
        border: 2px solid {theme["border"]};
        border-radius: 6px;
        box-shadow: 0 3px 0 {theme["shadow"]};
        overflow: hidden;
        margin-bottom: 0.6rem;
        transition: background-color 0.5s ease, border-color 0.4s ease;
    }}
    .fault-table-wrap {{
        background-color: {theme["card"]};
        border: 2px solid {theme["border"]};
        border-radius: 6px;
        box-shadow: 0 3px 0 {theme["shadow"]};
        max-height: 330px;
        overflow-y: auto;
        overflow-x: auto;
        margin-bottom: 0.75rem;
        transition: background-color 0.5s ease, border-color 0.4s ease;
    }}
    .bench-table,
    .fault-table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 0.83rem;
        font-variant-numeric: tabular-nums;
    }}
    .bench-table th,
    .fault-table th {{
        text-align: right;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: none;
        letter-spacing: 0.03em;
        color: {theme["muted"]};
        background-color: {theme["card_alt"]};
        border-bottom: 2px solid {theme["border"]};
        padding: 0.60rem 0.56rem;
        white-space: nowrap;
    }}
    .fault-table thead th {{
        position: sticky;
        top: 0;
        z-index: 2;
    }}
    .bench-table th:first-child,
    .bench-table td:first-child,
    .fault-table th:first-child,
    .fault-table td:first-child {{
        text-align: left;
    }}
    .bench-table td:first-child {{
        font-family: 'Inter', sans-serif;
        font-weight: 500;
    }}
    .bench-table td:not(:first-child),
    .fault-table td {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.80rem;
    }}
    .bench-table td,
    .fault-table td {{
        text-align: right;
        color: {theme["text"]};
        border-bottom: 1px solid {theme["grid"]};
        padding: 0.56rem 0.56rem;
        white-space: nowrap;
    }}
    .bench-table tr:last-child td,
    .fault-table tr:last-child td {{
        border-bottom: none;
    }}
    .bench-table tr.bench-winner td {{
        background-color: {theme["accent_soft"]};
        color: {theme["text"]};
        font-weight: 600;
    }}
    .best-pill {{
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        background: {theme["primary_btn_bg"]};
        color: {theme["primary_btn_text"]};
        padding: 0.12rem 0.42rem;
        border-radius: 3px;
        margin-left: 0.45rem;
        vertical-align: middle;
    }}
    .drop-bar-cell {{
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        justify-content: flex-end;
    }}
    .drop-bar-track {{
        width: 58px;
        height: 8px;
        background-color: {theme["grid"]};
        border: 1px solid {theme["border"]};
        border-radius: 3px;
        overflow: hidden;
    }}
    .drop-bar-fill {{
        height: 100%;
        background-color: {theme["alert"]};
    }}

    /* Expanders, Text Inputs, Number Inputs & File Uploader */
    [data-testid="stExpander"] {{
        background-color: {theme["card"]} !important;
        border: 2px solid {theme["border"]} !important;
        border-radius: 6px !important;
        box-shadow: 0 2px 0 {theme["shadow"]} !important;
        margin-bottom: 0.6rem !important;
        transition: background-color 0.5s ease, border-color 0.4s ease !important;
    }}
    [data-testid="stExpander"] details,
    [data-testid="stExpander"] summary {{
        background-color: {theme["card"]} !important;
        color: {theme["text"]} !important;
    }}
    [data-testid="stExpander"] summary p {{
        font-family: 'Inter', sans-serif !important;
        font-weight: 600 !important;
        color: {theme["text"]} !important;
    }}
    [data-testid="stExpander"] summary svg {{
        color: {theme["text"]} !important;
        fill: {theme["text"]} !important;
    }}
    [data-testid="stExpander"] summary [data-testid="stIconMaterial"] {{
        color: {theme["text"]} !important;
    }}
    [data-baseweb="textarea"],
    [data-baseweb="input"],
    [data-baseweb="base-input"] {{
        background-color: {theme["plot_bg"]} !important;
        border-color: {theme["border"]} !important;
        color: {theme["text"]} !important;
    }}
    textarea, input[type="number"], input[type="text"] {{
        background-color: {theme["plot_bg"]} !important;
        color: {theme["text"]} !important;
        border: 2px solid {theme["border"]} !important;
        border-radius: 5px !important;
        caret-color: {theme["accent"]} !important;
    }}
    textarea::placeholder,
    input::placeholder {{
        color: {theme["muted"]} !important;
        opacity: 0.85 !important;
    }}
    [data-testid="stNumberInput"] button {{
        background-color: {theme["card_alt"]} !important;
        color: {theme["text"]} !important;
        border-color: {theme["border"]} !important;
    }}
    [data-testid="stNumberInput"] button svg {{
        fill: {theme["text"]} !important;
    }}
    [data-testid="stFileUploaderDropzone"] {{
        background-color: {theme["plot_bg"]} !important;
        border: 2px dashed {theme["border"]} !important;
        border-radius: 6px !important;
        color: {theme["text"]} !important;
    }}
    [data-testid="stFileUploaderDropzone"] span,
    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzone"] div {{
        color: {theme["muted"]} !important;
    }}
    [data-testid="stFileUploaderDropzone"] button {{
        background-color: {theme["card"]} !important;
        color: {theme["text"]} !important;
        border: 2px solid {theme["border"]} !important;
    }}
    [data-testid="stFileUploader"] [data-testid="stFileUploaderFileName"],
    [data-testid="stFileUploader"] [data-testid="stFileUploaderFileData"] {{
        color: {theme["text"]} !important;
    }}

    /* Code Blocks & Inline Code */
    [data-testid="stMarkdownContainer"] :not(pre) > code,
    [data-testid="stCaptionContainer"] :not(pre) > code {{
        background-color: {theme["card_alt"]} !important;
        color: {theme["accent_text"]} !important;
        border: 1px solid {theme["border"]} !important;
        border-radius: 4px !important;
        padding: 0.06rem 0.34rem !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.84em !important;
    }}
    [data-testid="stCode"] pre {{
        background-color: {theme["plot_bg"]} !important;
        border: 1px solid {theme["border"]} !important;
        color: {theme["text"]} !important;
        border-radius: 5px !important;
    }}
    [data-testid="stCode"] code,
    [data-testid="stCode"] pre span {{
        color: {theme["text"]} !important;
        font-family: 'JetBrains Mono', monospace !important;
    }}

    /* Compact Sources List on Tab 4 */
    .source-row {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.75rem;
        background-color: {theme["card"]};
        border: 2px solid {theme["border"]};
        border-radius: 5px;
        padding: 0.5rem 0.85rem;
        margin-bottom: 0.42rem;
        font-size: 0.84rem;
        transition: background-color 0.5s ease, border-color 0.4s ease;
    }}
    .source-title {{
        font-family: 'Inter', sans-serif;
        font-weight: 600;
        color: {theme["text"]};
    }}
    .source-sec {{
        font-family: 'Inter', sans-serif;
        color: {theme["muted"]};
        font-size: 0.80rem;
    }}
    .source-score {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.76rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        color: {theme["secondary_line"]};
        white-space: nowrap;
    }}
    /* Nav icon button rules (placed after general buttons so active accent wins) */
    {"".join(nav_button_rules)}
    </style>
    """
    ripple_html = (
        f'<div id="solar-theme-ripple-{ripple_id}" aria-hidden="true"></div>'
        if emit_ripple
        else ""
    )
    _render_html(css + ripple_html)


@st.cache_resource
def get_cached_predictor() -> SolarPowerPredictor:
    """Load the trained PyTorch ANN weights and StandardScalers once per process."""
    return load_predictor(MODELS_DIR)


@st.cache_data
def get_metadata() -> tuple[dict, dict]:
    """Load saved model_config.json and split_metadata.json."""
    model_cfg = json.loads(
        (MODELS_DIR / "model_config.json").read_text(encoding="utf-8")
    )
    split_meta = json.loads(
        (PROCESSED_DIR / "split_metadata.json").read_text(encoding="utf-8")
    )
    return model_cfg, split_meta


@st.cache_data
def load_demo_csv(filename: str) -> pd.DataFrame:
    """Read a processed CSV dataset from data/processed/."""
    return pd.read_csv(PROCESSED_DIR / filename)


@st.cache_resource(show_spinner=False)
def get_tab3_base_figures(_predictor: SolarPowerPredictor) -> dict[str, go.Figure]:
    """Build base diagnostic Plotly figures once using dark_figures.py."""
    test_scored, _ = score_batch_dataframe(_predictor, load_demo_csv("test_unseen.csv"))
    p2_scored, _ = score_batch_dataframe(_predictor, load_demo_csv("plant2_eval.csv"))
    histories = json.loads(
        (MODELS_DIR / "training_history.json").read_text(encoding="utf-8")
    )
    winner_key = get_metadata()[0]["winning_model_name"]
    return {
        "loss": loss_curves_fig(histories, winner_key),
        "forecast": forecast_fig(test_scored),
        "residuals": residuals_fig(test_scored, p2_scored),
    }


def apply_theme_to_plotly_figure(
    fig: go.Figure,
    theme: dict[str, Any],
    fig_kind: str = "generic",
) -> go.Figure:
    """Re-theme any Plotly figure (surfaces, axes, grids, fonts, colors) cleanly for light/dark themes."""
    themed = go.Figure(fig)
    themed.update_layout(
        paper_bgcolor=theme["card"],
        plot_bgcolor=theme["plot_bg"],
        font=dict(color=theme["text"], family="Inter, sans-serif", size=12),
        hoverlabel=dict(
            bgcolor=theme["card"],
            bordercolor=theme["border"],
            font=dict(color=theme["text"], size=11.5, family="Inter, sans-serif"),
        ),
        legend=dict(
            font=dict(color=theme["muted"], family="Inter, sans-serif", size=11.5),
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    if themed.layout.title and themed.layout.title.text:
        themed.update_layout(
            title=dict(font=dict(color=theme["text"], family="Inter, sans-serif", size=13.5))
        )

    axis_style = dict(
        gridcolor=theme["grid"],
        linecolor=theme["border"],
        tickcolor=theme["border"],
        zerolinecolor=theme["border"],
        tickfont=dict(color=theme["muted"], size=11, family="JetBrains Mono, monospace"),
        title_font=dict(color=theme["muted"], size=11.5, family="Inter, sans-serif"),
    )
    themed.update_xaxes(**axis_style)
    themed.update_yaxes(**axis_style)
    themed.update_annotations(font=dict(color=theme["text"], family="Inter, sans-serif", size=12))

    if fig_kind == "loss":
        for tr in themed.data:
            if tr.name == "Training Error":
                tr.line.color = theme["secondary_line"]
            elif tr.name == "Validation Error":
                tr.line.color = theme["accent"]
            elif tr.name == "Best Saved Checkpoint":
                tr.marker.color = theme["alert"]
                tr.marker.line.color = theme["card"]
    elif fig_kind == "forecast":
        for tr in themed.data:
            if tr.name == "Actual Power":
                tr.line.color = theme["secondary_line"]
            elif tr.name == "Predicted Power":
                tr.line.color = theme["accent"]
    elif fig_kind == "residuals":
        if len(themed.data) >= 1:
            themed.data[0].marker.colorscale = [
                [0.0, theme["secondary_line"]],
                [0.55, theme["accent"]],
                [1.0, theme["alert"]],
            ]
            themed.data[0].marker.line.color = theme["plot_bg"]
            themed.data[0].marker.colorbar.title.font.color = theme["muted"]
            themed.data[0].marker.colorbar.tickfont.color = theme["muted"]
        if len(themed.data) >= 2:
            themed.data[1].marker.color = theme["secondary_line"]
            themed.data[1].marker.line.color = theme["plot_bg"]
        if len(themed.data) >= 3:
            themed.data[2].marker.color = [
                theme["secondary_line"],
                theme["alert"],
                theme["accent"],
            ]
            themed.data[2].marker.line.color = theme["border"]
            themed.data[2].textfont = dict(
                color=theme["text"],
                size=11,
                family="JetBrains Mono, monospace",
            )
        night_tint = (
            "rgba(15, 23, 42, 0.06)"
            if theme["is_light"]
            else "rgba(96, 165, 250, 0.08)"
        )
        for shp in getattr(themed.layout, "shapes", []) or []:
            shp.fillcolor = night_tint

    return themed


@st.cache_resource(show_spinner=False)
def get_tab3_themed_figures(_predictor: SolarPowerPredictor, theme_key: str) -> dict[str, go.Figure]:
    """Return cached Tab 3 Plotly figures styled for the active scenario theme."""
    base = get_tab3_base_figures(_predictor)
    theme = THEMES[theme_key]
    return {
        "loss": apply_theme_to_plotly_figure(base["loss"], theme, fig_kind="loss"),
        "forecast": apply_theme_to_plotly_figure(base["forecast"], theme, fig_kind="forecast"),
        "residuals": apply_theme_to_plotly_figure(base["residuals"], theme, fig_kind="residuals"),
    }


def parse_time_to_fractional_hour(time_str: str) -> float:
    """Convert HH:MM string to fractional hour in [0, 24)."""
    hh, mm = time_str.split(":")
    return int(hh) + int(mm) / 60.0


def init_app_state() -> None:
    """Initialize and persist navigation, Live Forecast controls, theme ripple, and AI Assistant state."""
    if "active_tab" not in st.session_state:
        st.session_state["active_tab"] = "live_forecast"

    if "saved_wf" not in st.session_state:
        st.session_state["saved_wf"] = dict(WF_DEFAULTS)

    # Restore or sync Live Forecast control keys so switching tabs never drops scenario values
    for k in WF_DEFAULTS:
        if k in st.session_state:
            st.session_state["saved_wf"][k] = st.session_state[k]
        else:
            st.session_state[k] = st.session_state["saved_wf"][k]

    if "demo_dataset_choice" not in st.session_state:
        st.session_state["demo_dataset_choice"] = "plant1_test"

    default_q = QUICK_QUESTIONS["Diagnose Inverter Fault"][1]
    if "saved_agent_query" not in st.session_state:
        st.session_state["saved_agent_query"] = default_q
    if "agent_query" in st.session_state:
        st.session_state["saved_agent_query"] = st.session_state["agent_query"]
    else:
        st.session_state["agent_query"] = st.session_state["saved_agent_query"]

    if "agent_preset" not in st.session_state:
        st.session_state["agent_preset"] = "Diagnose Inverter Fault"
    if "agent_last_trace" not in st.session_state:
        st.session_state["agent_last_trace"] = None
    if "agent_handshake" not in st.session_state:
        st.session_state["agent_handshake"] = None


def set_active_tab(tab_id: str) -> None:
    """Callback to switch active top navigation tab."""
    st.session_state["active_tab"] = tab_id


def apply_whatif_preset(preset_name: str) -> None:
    """Apply one of the 4 scenario presets to the Live Forecast controls."""
    time_str, irrad, amb, use_noct, mod, actual_enabled, actual_kw = PRESETS[preset_name]
    updates = {
        "wf_time": time_str,
        "wf_irrad": irrad,
        "wf_amb": amb,
        "wf_noct": use_noct,
        "wf_mod": mod,
        "wf_actual_enabled": actual_enabled,
        "wf_actual_kw": actual_kw,
        "wf_preset": preset_name,
    }
    for k, v in updates.items():
        st.session_state[k] = v
        st.session_state["saved_wf"][k] = v


def clear_preset() -> None:
    """Deselect active preset when the user adjusts any slider manually."""
    st.session_state["wf_preset"] = None
    st.session_state["saved_wf"]["wf_preset"] = None


def apply_quick_question(label: str) -> None:
    """Populate the AI Assistant question box from a quick-question button."""
    q_text = QUICK_QUESTIONS[label][1]
    st.session_state["agent_preset"] = label
    st.session_state["agent_query"] = q_text
    st.session_state["saved_agent_query"] = q_text


def clear_agent_preset() -> None:
    """Clear active quick-question highlight when the user edits text manually."""
    st.session_state["agent_preset"] = None


def compute_live_operating_state(predictor: SolarPowerPredictor) -> dict[str, Any]:
    """Compute live PyTorch model prediction, alert state, and synced theme key."""
    time_str = str(st.session_state["wf_time"])
    irrad = float(st.session_state["wf_irrad"])
    amb_temp = float(st.session_state["wf_amb"])
    use_noct = bool(st.session_state["wf_noct"])
    effective_mod_temp = (
        float(estimate_module_temperature(amb_temp, irrad, noct_c=45.0))
        if use_noct
        else float(st.session_state["wf_mod"])
    )
    actual_enabled = bool(st.session_state["wf_actual_enabled"])
    observed_actual_kw = float(st.session_state["wf_actual_kw"]) if actual_enabled else None

    frac_hour = parse_time_to_fractional_hour(time_str)
    predicted_kw = predictor.predict_single(
        irradiation=irrad,
        ambient_temperature=amb_temp,
        module_temperature=effective_mod_temp,
        fractional_hour=frac_hour,
        apply_guard=True,
    )
    pct_capacity = (predicted_kw / PEAK_PLANT_CAPACITY_KW) * 100.0
    is_night = irrad <= predictor.irrad_threshold
    alert_info = evaluate_maintenance_alert(
        predicted_kw=predicted_kw,
        actual_kw=observed_actual_kw,
        irradiation_kw_m2=irrad,
    )
    is_fault = bool(alert_info["alert"])

    if is_night:
        theme_key = "night"
    elif is_fault:
        theme_key = "dropout"
    elif st.session_state.get("wf_preset") == "High Heat" or amb_temp >= 35.0 or effective_mod_temp >= 64.0:
        theme_key = "heat"
    else:
        theme_key = "day"

    return {
        "time_str": time_str,
        "irrad": irrad,
        "amb_temp": amb_temp,
        "use_noct": use_noct,
        "effective_mod_temp": effective_mod_temp,
        "actual_enabled": actual_enabled,
        "observed_actual_kw": observed_actual_kw,
        "predicted_kw": predicted_kw,
        "pct_capacity": pct_capacity,
        "is_night": is_night,
        "alert_info": alert_info,
        "is_fault": is_fault,
        "theme_key": theme_key,
    }


def render_top_navigation() -> str:
    """Render minimal top bar: 16x16 pixel sun badge left, 4 icon-only tabs center, empty right."""
    with st.container(key="top_nav_bar"):
        nav_left, nav_center, nav_right = st.columns([1.2, 1.8, 1.2], gap="small")
        with nav_left:
            _render_html(f'<div class="nav-logo-box">{_logo_svg()}</div>')
        with nav_center:
            spacer_l, b0, b1, b2, b3, spacer_r = st.columns(
                [0.8, 1, 1, 1, 1, 0.8], gap="small"
            )
            btn_cols = [b0, b1, b2, b3]
            for col, (tab_id, label) in zip(btn_cols, NAV_ITEMS):
                with col:
                    st.button(
                        label,
                        key=f"nav_btn_{tab_id}",
                        on_click=set_active_tab,
                        args=(tab_id,),
                    )
        with nav_right:
            st.empty()
    return str(st.session_state["active_tab"])


def render_kpi_card(
    label: str,
    number_str: str,
    unit_str: str,
    note: str,
    theme: dict[str, Any],
    variant: str = "default",
) -> None:
    """Render a pixel-bordered KPI card with Oxanium primary number and JetBrains Mono unit."""
    card_cls = "pixel-card pixel-kpi-equal"
    num_color = theme["text"]
    unit_color = theme["muted"]
    if variant == "accent":
        card_cls += " pixel-card-accent"
        num_color = theme["accent_text"]
        unit_color = theme["accent_text"]
    elif variant == "alert":
        card_cls += " pixel-card-alert"
        num_color = theme["alert_text"]
        unit_color = theme["alert_text"]

    unit_html = (
        f'<span class="mono-unit" style="color:{unit_color};">{html.escape(unit_str)}</span>'
        if unit_str
        else ""
    )
    _render_html(
        f"""
        <div class="{card_cls}">
            <div class="pixel-card-label">{html.escape(label)}</div>
            <div class="kpi-row">
                <span class="pixel-kpi-num" style="color:{num_color};">{html.escape(number_str)}</span>
                {unit_html}
            </div>
            <div class="pixel-kpi-sub">{html.escape(note)}</div>
        </div>
        """
    )


def render_tab1_live_forecast(
    predictor: SolarPowerPredictor,
    live: dict[str, Any],
    theme: dict[str, Any],
) -> None:
    """Render Tab 1: 2-column Live Solar Forecast matching the pixelated mockup."""
    time_str = live["time_str"]
    irrad = live["irrad"]
    amb_temp = live["amb_temp"]
    use_noct = live["use_noct"]
    effective_mod_temp = live["effective_mod_temp"]
    observed_actual_kw = live["observed_actual_kw"]
    predicted_kw = live["predicted_kw"]
    pct_capacity = live["pct_capacity"]
    is_night = live["is_night"]
    alert_info = live["alert_info"]
    is_fault = live["is_fault"]

    left_col, right_col = st.columns([0.96, 1.04], gap="medium")

    # ── LEFT COLUMN (~48%): Pixel Solar Scene + Floating Readouts + 4 Presets ──
    with left_col:
        asset_uri = _load_asset_data_uri("solar_night.png" if is_night else "solar_day.png")
        if asset_uri is not None:
            title_col = "#F4F6F8" if is_night else "#1E293B"
            sub_col = "#9FB3C8" if is_night else "#475569"
            _render_html(
                f"""
                <div class="solar-scene-frame">
                    <div class="solar-scene-overlay-title" style="color:{title_col};">
                        SOLAR FORECAST<br>
                        <span class="solar-scene-overlay-sub" style="color:{sub_col};">PLANT 1</span>
                    </div>
                    <img src="{asset_uri}" alt="Solar Forecast Plant 1" style="display:block; width:100%; height:auto; image-rendering:pixelated;" />
                    <div class="solar-scene-pill-top">Output: {predicted_kw:,.0f} kW</div>
                    <div class="solar-scene-pill-bottom">Sunlight: {irrad:.2f} kW/m²</div>
                </div>
                """
            )
        else:
            scene_svg = _build_pixel_solar_scene_svg(
                predicted_kw=predicted_kw,
                irrad=irrad,
                amb_temp=amb_temp,
                mod_temp=effective_mod_temp,
                is_night=is_night,
                is_fault=is_fault,
                theme=theme,
            )
            _render_html(f'<div class="solar-scene-frame">{scene_svg}</div>')

        with st.container(key="preset_row"):
            p_cols = st.columns(4, gap="small")
            active_preset = st.session_state.get("wf_preset")
            for col, preset_name in zip(p_cols, PRESETS.keys()):
                with col:
                    st.button(
                        preset_name,
                        key=f"preset_btn_{preset_name.lower().replace(' ', '_')}",
                        type="primary" if active_preset == preset_name else "secondary",
                        width="stretch",
                        on_click=apply_whatif_preset,
                        args=(preset_name,),
                    )

    # ── RIGHT COLUMN (~52%): 2 KPI Cards + Sliders + Toggle/Expander + 24h Curve ──
    with right_col:
        if is_fault:
            status_text = "Fault Alert"
            status_cls = "badge-alert"
            status_card_cls = "pixel-card pixel-card-alert"
        elif is_night:
            status_text = "Night Standby"
            status_cls = "badge-night"
            status_card_cls = "pixel-card"
        else:
            status_text = "Normal Daytime"
            status_cls = "badge-normal"
            status_card_cls = "pixel-card"

        kpi1, kpi2 = st.columns(2, gap="small")
        with kpi1:
            cap_note = f"+{pct_capacity:.1f}% capacity" if predicted_kw > 0 else "0.0% capacity (Night)"
            _render_html(
                f"""
                <div class="pixel-card pixel-card-accent pixel-kpi-equal">
                    <div class="pixel-card-label">Predicted Power</div>
                    <div class="kpi-row">
                        <span class="pixel-kpi-hero-num">{predicted_kw:,.1f}</span>
                        <span class="mono-unit" style="color:{theme['accent_text']};">kW</span>
                    </div>
                    <div class="pixel-kpi-sub">{cap_note}</div>
                </div>
                """
            )
        with kpi2:
            thermo = _thermometer_svg(effective_mod_temp, theme=theme, is_alert=is_fault)
            _render_html(
                f"""
                <div class="{status_card_cls}" style="min-height:114px; display:flex; justify-content:space-between; align-items:center; gap:0.45rem;">
                    <div style="min-width:0;">
                        <div class="pixel-card-label">Panel Temp</div>
                        <div class="kpi-row" style="margin-bottom:0.2rem;">
                            <span class="pixel-kpi-num">{effective_mod_temp:.1f}</span>
                            <span class="mono-unit" style="color:{theme['muted']};">°C</span>
                        </div>
                        <span class="pixel-status-badge {status_cls}">{status_text}</span>
                    </div>
                    {thermo}
                </div>
                """
            )

        st.markdown('<div style="height:0.45rem;"></div>', unsafe_allow_html=True)

        if alert_info["status"] == "maintenance_alert":
            _render_html(
                f"""
                <div class="alert-strip">
                    <b style="color:{theme['alert_text']};">Inverter Fault Alert ({alert_info['deficit_pct']:.1f}% drop):</b>
                    Actual output (<b>{observed_actual_kw:,.0f} kW</b>) is more than 15% below expected
                    (<b>{predicted_kw:,.0f} kW</b>) — ~<b>{alert_info['lost_capacity_kw']:,.0f} kW</b> lost
                    (est. <b>{alert_info['estimated_offline_inverters']} of 22</b> inverters affected).
                </div>
                """
            )
        elif alert_info["status"] == "healthy":
            _render_html(
                f"""
                <div class="alert-strip alert-strip-ok">
                    <b style="color:{theme['secondary_line']};">Inverter Check Passed:</b>
                    Actual output (<b>{observed_actual_kw:,.0f} kW</b>) is within normal range of expected
                    (<b>{predicted_kw:,.0f} kW</b>; {alert_info['deficit_pct']:.1f}% difference).
                </div>
                """
            )

        # Control Card 1: Time slider
        with st.container(key="ctrl_time_card"):
            _render_html(
                f'<div class="ctrl-header"><span class="ctrl-title">Time</span>'
                f'<span class="ctrl-readout">{time_str}</span></div>'
            )
            st.select_slider(
                "Time",
                options=TIME_SLOTS,
                key="wf_time",
                on_change=clear_preset,
                label_visibility="collapsed",
            )

        # Control Cards 2 & 3: Sunlight & Air Temp side by side
        c_sun, c_temp = st.columns(2, gap="small")
        with c_sun:
            with st.container(key="ctrl_sun_card"):
                _render_html(
                    f'<div class="ctrl-header"><span class="ctrl-title">Sunlight</span>'
                    f'<span class="ctrl-readout">{irrad:.2f} kW/m²</span></div>'
                )
                st.slider(
                    "Sunlight (kW/m²)",
                    min_value=0.00,
                    max_value=1.30,
                    step=0.01,
                    format="%.2f",
                    key="wf_irrad",
                    on_change=clear_preset,
                    label_visibility="collapsed",
                )
        with c_temp:
            with st.container(key="ctrl_temp_card"):
                _render_html(
                    f'<div class="ctrl-header"><span class="ctrl-title">Air Temp</span>'
                    f'<span class="ctrl-readout">{amb_temp:.1f} °C</span></div>'
                )
                st.slider(
                    "Air Temp (°C)",
                    min_value=15.0,
                    max_value=45.0,
                    step=0.5,
                    format="%.1f",
                    key="wf_amb",
                    on_change=clear_preset,
                    label_visibility="collapsed",
                )

        # Compact Auto-calculate panel temp toggle + manual slider when OFF
        st.toggle(
            "Auto-calculate panel temp",
            key="wf_noct",
            on_change=clear_preset,
            help="Automatically estimates panel temperature from sunlight and air temperature.",
        )
        if not use_noct:
            with st.container(key="ctrl_mod_card"):
                _render_html(
                    f'<div class="ctrl-header"><span class="ctrl-title">Manual Panel Temp</span>'
                    f'<span class="ctrl-readout">{float(st.session_state["wf_mod"]):.1f} °C</span></div>'
                )
                st.slider(
                    "Manual Panel Temp (°C)",
                    min_value=15.0,
                    max_value=75.0,
                    step=0.5,
                    format="%.1f",
                    key="wf_mod",
                    on_change=clear_preset,
                    label_visibility="collapsed",
                )

        # Collapsed Inverter Fault Check expander
        with st.expander("Check for Inverter Faults", expanded=False):
            st.toggle(
                "Compare with actual observed output",
                key="wf_actual_enabled",
                on_change=clear_preset,
                help="Triggers a Fault Alert when daytime actual power drops more than 15% below expected output.",
            )
            st.number_input(
                "Actual Observed Power (kW)",
                min_value=0.0,
                max_value=35000.0,
                step=100.0,
                format="%.1f",
                key="wf_actual_kw",
                on_change=clear_preset,
                disabled=not st.session_state["wf_actual_enabled"],
            )

        # Bottom Card: 24-Hour Cycle Curve
        diurnal_df = simulate_diurnal_profile(
            predictor=predictor,
            peak_irradiation_kw_m2=irrad if irrad > 0.0 else 0.0,
            ambient_temperature_c=amb_temp,
            module_temperature_c=effective_mod_temp,
            use_noct=use_noct,
        )

        with st.container(key="cycle_curve_card"):
            _render_html(
                '<div class="ctrl-header" style="margin-bottom:0.2rem;">'
                '<span class="pixel-card-label" style="margin:0;">24-Hour Cycle Curve</span>'
                f'<span class="ctrl-readout" style="font-size:0.76rem; color:{theme["muted"]};">Selected: {time_str}</span>'
                "</div>"
            )
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=diurnal_df["TIME_LABEL"],
                    y=diurnal_df["PREDICTED_AC_POWER_KW"],
                    mode="lines",
                    name="Expected Curve",
                    line=dict(color=theme["accent"], width=2.4, shape="hv"),
                    fill="tozeroy",
                    fillcolor=theme["area_fill"],
                    customdata=np.stack(
                        [
                            diurnal_df["IRRADIATION"],
                            diurnal_df["AMBIENT_TEMPERATURE"],
                            diurnal_df["MODULE_TEMPERATURE"],
                        ],
                        axis=-1,
                    ),
                    hovertemplate=(
                        "<b>%{x}</b><br>"
                        "Predicted: <b>%{y:,.1f} kW</b><br>"
                        "Sunlight: %{customdata[0]:.2f} kW/m²<br>"
                        "Air / Panel: %{customdata[1]:.1f}°C / %{customdata[2]:.1f}°C"
                        "<extra></extra>"
                    ),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[time_str, time_str],
                    y=[0.0, predicted_kw],
                    mode="lines",
                    line=dict(color=theme["alert"], width=1.6, dash="dot"),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[time_str],
                    y=[predicted_kw],
                    mode="markers",
                    name="Current Setting",
                    marker=dict(
                        color=theme["alert"],
                        size=11,
                        symbol="diamond",
                        line=dict(color=theme["card"], width=2),
                    ),
                    hovertemplate=(
                        f"<b>Selected ({time_str})</b><br>"
                        f"Predicted: <b>{predicted_kw:,.1f} kW</b><br>"
                        f"Sunlight: {irrad:.2f} kW/m² · Panel: {effective_mod_temp:.1f}°C"
                        "<extra></extra>"
                    ),
                )
            )
            if observed_actual_kw is not None:
                obs_col = theme["alert"] if is_fault else theme["secondary_line"]
                fig.add_trace(
                    go.Scatter(
                        x=[time_str],
                        y=[observed_actual_kw],
                        mode="markers",
                        name="Observed Actual",
                        marker=dict(
                            color=obs_col,
                            size=10,
                            symbol="x" if is_fault else "circle",
                            line=dict(color=theme["text"], width=1.2),
                        ),
                        hovertemplate=f"<b>Actual ({time_str})</b>: <b>{observed_actual_kw:,.1f} kW</b><extra></extra>",
                    )
                )

            fig.update_layout(
                paper_bgcolor=theme["card"],
                plot_bgcolor=theme["plot_bg"],
                font=dict(color=theme["text"], family="Inter, sans-serif", size=11),
                height=230,
                margin=dict(l=48, r=14, t=12, b=34),
                showlegend=False,
                hovermode="x unified",
                hoverlabel=dict(
                    bgcolor=theme["card"],
                    bordercolor=theme["border"],
                    font=dict(color=theme["text"], size=11),
                ),
            )
            fig.update_xaxes(
                showgrid=True,
                gridcolor=theme["grid"],
                linecolor=theme["border"],
                tickmode="array",
                tickvals=["00:00", "06:00", "12:00", "18:00", "23:45"],
                ticktext=["00:00", "06:00", "12:00", "18:00", "24:00"],
                tickfont=dict(color=theme["muted"], size=10.5, family="JetBrains Mono, monospace"),
            )
            fig.update_yaxes(
                showgrid=True,
                gridcolor=theme["grid"],
                linecolor=theme["border"],
                zeroline=True,
                zerolinecolor=theme["border"],
                tickfont=dict(color=theme["muted"], size=10.5, family="JetBrains Mono, monospace"),
                range=[-500, max(PEAK_PLANT_CAPACITY_KW * 1.08, predicted_kw * 1.12)],
            )
            if irrad <= 0.0:
                fig.add_annotation(
                    x=0.5,
                    y=0.5,
                    xref="paper",
                    yref="paper",
                    text="No sunlight simulated — Night Standby active",
                    showarrow=False,
                    font=dict(
                        size=12.5,
                        color=theme["muted"],
                        family="Inter, sans-serif",
                    ),
                    bgcolor=theme["card"],
                    bordercolor=theme["border"],
                    borderwidth=1,
                    borderpad=8,
                    opacity=0.92,
                )
            st.plotly_chart(fig, theme=None, config={"displayModeBar": False})


def render_fault_alerts_html_table(alert_table: pd.DataFrame, max_rows: int = 250) -> None:
    """Render a fully theme-synced scrollable HTML Fault Alerts table."""
    display_df = alert_table.head(max_rows)
    has_inv = "ACTIVE_INVERTERS" in display_df.columns
    inv_header = "<th>Inv. (/22)</th>" if has_inv else ""
    rows_html = []
    for row in display_df.itertuples(index=False):
        ts_str = row.DATE_TIME.strftime("%Y-%m-%d %H:%M")
        inv_cell = f"<td>{int(row.ACTIVE_INVERTERS)}</td>" if has_inv else ""
        pct = float(np.clip(row.DEFICIT_PCT, 0.0, 100.0))
        rows_html.append(
            "<tr>"
            f"<td>{ts_str}</td>"
            f"<td>{row.IRRADIATION:.2f}</td>"
            f"<td>{row.AMBIENT_TEMPERATURE:.1f}</td>"
            f"<td>{row.MODULE_TEMPERATURE:.1f}</td>"
            f"{inv_cell}"
            f"<td>{row.AC_POWER:,.1f}</td>"
            f"<td>{row.PREDICTED_AC_POWER_KW:,.1f}</td>"
            f"<td>{row.LOST_CAPACITY_KW:,.1f}</td>"
            f'<td><div class="drop-bar-cell"><div class="drop-bar-track"><div class="drop-bar-fill" style="width:{pct:.1f}%;"></div></div><span>{pct:.1f}%</span></div></td>'
            "</tr>"
        )

    _render_html(
        f"""
        <div class="fault-table-wrap">
            <table class="fault-table">
                <thead>
                    <tr>
                        <th>Time</th>
                        <th>Sun (kW/m²)</th>
                        <th>Air (°C)</th>
                        <th>Panel (°C)</th>
                        {inv_header}
                        <th>Actual (kW)</th>
                        <th>Expected (kW)</th>
                        <th>Lost (kW)</th>
                        <th>Drop (%)</th>
                    </tr>
                </thead>
                <tbody>
                    {"".join(rows_html)}
                </tbody>
            </table>
        </div>
        """
    )


def render_tab2_real_data(predictor: SolarPowerPredictor, theme: dict[str, Any]) -> None:
    """Render Tab 2: Test on Real Data (Theme-Synced Full-Width Layout)."""
    with st.container(key="real_top_card"):
        up_col, btn_col = st.columns([1.25, 1.35], gap="medium")
        with up_col:
            uploaded_file = st.file_uploader(
                "Upload Solar Weather & Power CSV",
                type=["csv"],
                help="Required columns: DATE_TIME, IRRADIATION, AMBIENT_TEMPERATURE, MODULE_TEMPERATURE. Optional: AC_POWER.",
            )
        with btn_col:
            _render_html(
                '<div class="pixel-card-label" style="margin-bottom:0.45rem;">Sample Datasets &amp; Export</div>'
            )
            b1, b2 = st.columns(2, gap="small")
            is_p1 = uploaded_file is None and st.session_state["demo_dataset_choice"] == "plant1_test"
            is_p2 = uploaded_file is None and st.session_state["demo_dataset_choice"] == "plant2_stress"
            if b1.button(
                "Load Plant 1 Test Days",
                key="sample_p1_btn",
                type="primary" if is_p1 else "secondary",
                width="stretch",
            ):
                st.session_state["demo_dataset_choice"] = "plant1_test"
                st.rerun()
            if b2.button(
                "Load Plant 2 Fault Test",
                key="sample_p2_btn",
                type="primary" if is_p2 else "secondary",
                width="stretch",
            ):
                st.session_state["demo_dataset_choice"] = "plant2_stress"
                st.rerun()

    if uploaded_file is not None:
        try:
            raw_df = pd.read_csv(uploaded_file)
        except Exception as exc:
            st.error(f"Could not read uploaded CSV: {exc}")
            return
        source_name = f"Uploaded file: {uploaded_file.name}"
        download_stem = Path(uploaded_file.name).stem
    elif st.session_state["demo_dataset_choice"] == "plant2_stress":
        raw_df = load_demo_csv("plant2_eval.csv")
        source_name = "Plant 2 Fault Test (34 days with real inverter outages)"
        download_stem = "plant2_fault_test"
    else:
        raw_df = load_demo_csv("test_unseen.csv")
        source_name = "Plant 1 Held-Out Test Days (5 unseen days)"
        download_stem = "plant1_test_days"

    is_valid, err_msg = validate_uploaded_csv(raw_df)
    if not is_valid:
        st.error(err_msg)
        return

    scored_df, summary = score_batch_dataframe(predictor, raw_df)

    info_col, dl_col = st.columns([2.6, 0.85], gap="small")
    with info_col:
        _render_html(
            f'<div style="font-size:0.86rem; color:{theme["muted"]}; padding-top:0.35rem;">'
            f'Showing <b style="color:{theme["text"]};">{html.escape(source_name)}</b> · '
            f'{summary["total_rows"]:,} readings ({summary["daytime_rows"]:,} daytime, {summary["nighttime_rows"]:,} night)'
            f"</div>"
        )
    with dl_col:
        csv_bytes = scored_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Results",
            data=csv_bytes,
            file_name=f"{download_stem}_results.csv",
            mime="text/csv",
            width="stretch",
            key="download_batch_csv_btn",
        )

    st.markdown('<div style="height:0.35rem;"></div>', unsafe_allow_html=True)

    if summary["has_actual"]:
        fd = summary["full_day_metrics"]
        dt_m = summary["daytime_metrics"]
        hero = dt_m if dt_m is not None else fd
        k1, k2, k3, k4 = st.columns(4, gap="small")
        with k1:
            render_kpi_card(
                "Daytime Error (RMSE)",
                f"{hero['rmse_kw']:,.2f}",
                "kW",
                f"Across {summary['daytime_rows']:,} sunlit intervals",
                theme=theme,
            )
        with k2:
            render_kpi_card(
                "Accuracy Score (R²)",
                f"{hero['r2']:.4f}",
                "",
                f"{hero['r2'] * 100:.1f}% of power swing explained",
                theme=theme,
                variant="accent",
            )
        with k3:
            alert_cnt = int(summary["alert_count"])
            render_kpi_card(
                "Fault Alerts (>15% Drop)",
                f"{alert_cnt:,}",
                "alerts",
                f"Est. {summary['lost_energy_mwh']:,.2f} MWh energy lost",
                theme=theme,
                variant="alert" if alert_cnt > 0 else "default",
            )
        with k4:
            render_kpi_card(
                "Total Energy (MWh)",
                f"{summary['estimated_energy_mwh']:,.2f}",
                "MWh",
                f"Peak forecast: {summary['peak_predicted_kw']:,.0f} kW",
                theme=theme,
            )

        day_mae_txt = (
            f" · Daytime Avg Error: <b>{dt_m['mae_kw']:,.2f} kW</b>"
            if dt_m is not None
            else ""
        )
        _render_html(
            f'<div class="quiet-summary">'
            f'Full-day stats ({summary["total_rows"]:,} readings): '
            f'Avg Error <b>{fd["mae_kw"]:,.2f} kW</b> · '
            f'RMSE <b>{fd["rmse_kw"]:,.2f} kW</b> · '
            f'Accuracy (R²) <b>{fd["r2"]:.4f}</b>{day_mae_txt}'
            f"</div>"
        )
    else:
        k1, k2, k3, k4 = st.columns(4, gap="small")
        with k1:
            render_kpi_card("Readings", f"{summary['total_rows']:,}", "", "15-minute intervals", theme=theme)
        with k2:
            render_kpi_card("Daytime Readings", f"{summary['daytime_rows']:,}", "", "Active sunlight slots", theme=theme)
        with k3:
            render_kpi_card("Peak Forecast", f"{summary['peak_predicted_kw']:,.0f}", "kW", "Highest predicted output", theme=theme, variant="accent")
        with k4:
            render_kpi_card("Total Energy (MWh)", f"{summary['estimated_energy_mwh']:,.2f}", "MWh", "Estimated total yield", theme=theme)

    ts_fig = go.Figure()
    if summary["has_actual"]:
        ts_fig.add_trace(
            go.Scatter(
                x=scored_df["DATE_TIME"],
                y=scored_df["AC_POWER"],
                mode="lines",
                name="Actual Power",
                line=dict(color=theme["secondary_line"], width=1.8, dash="dash"),
                hovertemplate="Actual: <b>%{y:,.1f} kW</b><extra></extra>",
            )
        )

    ts_fig.add_trace(
        go.Scatter(
            x=scored_df["DATE_TIME"],
            y=scored_df["PREDICTED_AC_POWER_KW"],
            mode="lines",
            name="Predicted Power",
            line=dict(color=theme["accent"], width=2.2),
            customdata=np.stack(
                [scored_df["IRRADIATION"], scored_df["MODULE_TEMPERATURE"]],
                axis=-1,
            ),
            hovertemplate=(
                "Predicted: <b>%{y:,.1f} kW</b><br>"
                "Sunlight: %{customdata[0]:.2f} kW/m² · Panel Temp: %{customdata[1]:.1f}°C"
                "<extra></extra>"
            ),
        )
    )

    if summary["has_actual"] and summary["alert_count"] > 0:
        alert_pts = scored_df.loc[scored_df["MAINTENANCE_ALERT"]]
        ts_fig.add_trace(
            go.Scatter(
                x=alert_pts["DATE_TIME"],
                y=alert_pts["AC_POWER"],
                mode="markers",
                name="Fault Alert (>15% Drop)",
                marker=dict(color=theme["alert"], size=7, symbol="x"),
                customdata=np.stack(
                    [alert_pts["LOST_CAPACITY_KW"], alert_pts["DEFICIT_PCT"]],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>Fault Alert</b><br>"
                    "Power Lost: <b>%{customdata[0]:,.1f} kW</b> (-%{customdata[1]:.1f}%)"
                    "<extra></extra>"
                ),
            )
        )

    ts_fig.update_layout(
        title=dict(
            text="Actual vs. Predicted Plant Power",
            x=0.0,
            xanchor="left",
            y=0.97,
            yanchor="top",
            font=dict(size=13.5, color=theme["text"], family="Inter, sans-serif"),
        ),
        paper_bgcolor=theme["card"],
        plot_bgcolor=theme["plot_bg"],
        font=dict(color=theme["text"], family="Inter, sans-serif", size=12),
        height=430,
        margin=dict(l=56, r=20, t=92, b=46),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor=theme["card"],
            bordercolor=theme["border"],
            font=dict(color=theme["text"], size=11.5, family="Inter, sans-serif"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11.5, color=theme["muted"], family="Inter, sans-serif"),
        ),
    )
    ts_fig.update_xaxes(
        title_text="Date & Time",
        showgrid=True,
        gridcolor=theme["grid"],
        linecolor=theme["border"],
        tickcolor=theme["border"],
        tickfont=dict(color=theme["muted"], size=11, family="JetBrains Mono, monospace"),
        title_font=dict(color=theme["muted"], size=11.5, family="Inter, sans-serif"),
        rangeslider=dict(
            visible=True,
            thickness=0.045,
            bgcolor=theme["plot_bg"],
            bordercolor=theme["border"],
            borderwidth=1,
        ),
    )
    ts_fig.update_yaxes(
        title_text="Plant Power (kW)",
        showgrid=True,
        gridcolor=theme["grid"],
        linecolor=theme["border"],
        tickcolor=theme["border"],
        zeroline=True,
        zerolinecolor=theme["border"],
        tickfont=dict(color=theme["muted"], size=11, family="JetBrains Mono, monospace"),
        title_font=dict(color=theme["muted"], size=11.5, family="Inter, sans-serif"),
    )

    with st.container(key="batch_chart_card"):
        st.plotly_chart(ts_fig, theme=None)

    if summary["has_actual"]:
        _render_html(
            f'<div class="section-heading">Fault Alerts (More Than {int(UNDERPERFORMANCE_THRESHOLD * 100)}% Below Expected Power)</div>'
        )
        alert_table = extract_alert_table(scored_df)
        if alert_table.empty:
            _render_html(
                f'<div class="quiet-summary">No inverter fault alerts detected during bright daytime hours (sunlight above {BATCH_ALERT_MIN_IRRAD:.2f} kW/m²).</div>'
            )
        else:
            shown_cnt = min(len(alert_table), 250)
            prefix = (
                f"Showing top {shown_cnt:,} of {len(alert_table):,} flagged intervals"
                if len(alert_table) > 250
                else f"Showing {len(alert_table):,} flagged intervals"
            )
            st.caption(
                f"{prefix} sorted by highest power loss "
                f"(total estimated energy lost: {summary['lost_energy_mwh']:,.2f} MWh; Download Results exports all rows)."
            )
            render_fault_alerts_html_table(alert_table, max_rows=250)


def render_tab3_model_accuracy(
    predictor: SolarPowerPredictor,
    theme: dict[str, Any],
    theme_key: str,
) -> None:
    """Render Tab 3: Model Accuracy (Theme-Synced Full-Width Layout)."""
    model_cfg, split_meta = get_metadata()
    win = model_cfg["winning_architecture"]
    splits = {s["split"]: s for s in split_meta["splits"]}
    tr = splits["Train (70%)"]
    va = splits["Validation (15%)"]
    te = splits["Test Unseen (15%)"]

    _render_html(
        '<div class="section-heading">Model Comparison — Plant 1 Unseen Test Days</div>'
    )

    bench_rows = [
        ("Previous-Step Baseline", "1,218.70", "2,325.33", "0.9200", "2,196.45", "3,121.74", "0.8456", "—", "-238.6%", False),
        ("Linear Regression", "448.03", "686.68", "0.9930", "673.47", "905.79", "0.9870", "+70.5%", "—", False),
        ("Compact Neural Network", "232.76", "481.45", "0.9966", "419.49", "646.35", "0.9934", "+79.3%", "+29.9%", True),
        ("Wide Neural Network", "334.18", "620.95", "0.9943", "602.29", "833.61", "0.9890", "+73.3%", "+9.6%", False),
    ]
    trs = []
    for name, f_mae, f_rmse, f_r2, d_mae, d_rmse, d_r2, vs_p, vs_l, is_best in bench_rows:
        row_cls = ' class="bench-winner"' if is_best else ""
        label_html = f'{name}<span class="best-pill">BEST</span>' if is_best else name
        trs.append(
            f"<tr{row_cls}>"
            f"<td>{label_html}</td>"
            f"<td>{f_mae}</td><td>{f_rmse}</td><td>{f_r2}</td>"
            f"<td>{d_mae}</td><td>{d_rmse}</td><td>{d_r2}</td>"
            f"<td>{vs_p}</td><td>{vs_l}</td>"
            f"</tr>"
        )

    _render_html(
        f"""
        <div class="bench-wrap">
            <table class="bench-table">
                <thead>
                    <tr>
                        <th>Model</th>
                        <th>Full MAE</th>
                        <th>Full RMSE</th>
                        <th>Full R²</th>
                        <th>Day MAE</th>
                        <th>Day RMSE</th>
                        <th>Day R²</th>
                        <th>vs. Baseline</th>
                        <th>vs. Linear</th>
                    </tr>
                </thead>
                <tbody>
                    {"".join(trs)}
                </tbody>
            </table>
        </div>
        <div class="takeaway-strip">
            <b style="color:{theme['accent_text']};">Why the compact neural network won:</b>
            It captures curved sunlight-to-power and heat-loss patterns far more accurately than linear or previous-step baselines, while staying small enough to avoid the extra training noise seen in the wider network.
        </div>
        """
    )

    figs = get_tab3_themed_figures(predictor, theme_key)

    with st.container(key="chart_card_1"):
        st.plotly_chart(figs["loss"], theme=None)
        st.caption(
            "The compact network smoothly reaches its lowest validation error at epoch 217, while the wider network shows noisier error swings."
        )

    with st.container(key="chart_card_2"):
        st.plotly_chart(figs["forecast"], theme=None)
        st.caption(
            "Across five unseen days, predictions follow midday cloud dips closely and stay at exact zero power overnight."
        )

    with st.container(key="chart_card_3"):
        st.plotly_chart(figs["residuals"], theme=None)
        st.caption(
            "Most Plant 1 errors occur during rapid cloud spikes; on Plant 2, healthy 22-inverter intervals stay accurate while partial inverter outages stand out clearly."
        )

    with st.expander("Technical Verification & Zero-Leakage Details", expanded=False):
        t1, t2 = st.columns(2, gap="medium")
        with t1:
            st.markdown(
                f"""
                **Model Checkpoint & Architecture**
                - Saved checkpoint: `models/solar_ann_best.pt` (`{win['name']}`)
                - Architecture: `{win['architecture']}` ({win['trainable_params']} trainable parameters, ReLU)
                - Best validation epoch: `{win['best_epoch']}` of `{win['epochs_ran']}` (Val RMSE `{win['val_metrics']['rmse_kw']:.2f} kW`, seed `{model_cfg['seed']}`)
                - Feature scalers: `models/x_scaler.joblib` & `models/y_scaler.joblib` (fit strictly on `{model_cfg['scalers']['train_rows']:,}` training rows)
                - Nighttime zero guard: exact `0.0000 kW` max night test error (eliminated `{win['nighttime_max_abs_raw_kw']:.1f} kW` raw drift)
                """
            )
        with t2:
            st.markdown(
                f"""
                **Chronological Zero-Leakage Splits (Plant 1: 3,157 Rows)**
                - Train (70% · `{tr['rows']:,}` rows): `{tr['start_timestamp']}` to `{tr['end_timestamp']}`
                - Validation (15% · `{va['rows']:,}` rows): `{va['start_timestamp']}` to `{va['end_timestamp']}`
                - Unseen Test (15% · `{te['rows']:,}` rows): `{te['start_timestamp']}` to `{te['end_timestamp']}`
                - Model inputs (5): `IRRADIATION`, `AMBIENT_TEMPERATURE`, `MODULE_TEMPERATURE`, `hour_sin`, `hour_cos`
                - Automated test suite: `tests/test_app_integration.py` & `tests/test_agentic_pipeline.py`
                """
            )


def render_tab4_ai_assistant(theme: dict[str, Any]) -> None:
    """Render Tab 4: AI Assistant (Theme-Synced Full-Width Layout)."""
    load_dotenv(ROOT_DIR / ".env", override=False)
    has_gemini_key = bool(os.getenv("GEMINI_API_KEY", "").strip())
    if not has_gemini_key:
        try:
            has_gemini_key = bool(str(st.secrets.get("GEMINI_API_KEY", "")).strip())
        except Exception:
            has_gemini_key = False

    with st.container(key="agent_input_card"):
        _render_html(
            '<div class="pixel-card-label" style="margin-bottom:0.5rem;">Quick Questions</div>'
        )
        q_cols = st.columns(3, gap="small")
        active_q = st.session_state.get("agent_preset")
        for col, q_label in zip(q_cols, QUICK_QUESTIONS.keys()):
            with col:
                st.button(
                    q_label,
                    key=f"quick_q_{q_label.lower().replace(' ', '_').replace('-', '_')}",
                    type="primary" if active_q == q_label else "secondary",
                    width="stretch",
                    on_click=apply_quick_question,
                    args=(q_label,),
                )

        st.markdown('<div style="height:0.35rem;"></div>', unsafe_allow_html=True)

        query_text = st.text_area(
            "Ask a solar question",
            key="agent_query",
            height=96,
            on_change=clear_agent_preset,
            placeholder="Ask about Kuala Lumpur solar forecasts, diagnosing an inverter power drop, or how heat affects panel output...",
        )
        st.session_state["saved_agent_query"] = query_text

        ask_col, note_col = st.columns([1.0, 2.6], gap="small")
        with ask_col:
            ask_clicked = st.button(
                "Ask Assistant",
                type="primary",
                width="stretch",
                key="ask_assistant_btn",
            )
        with note_col:
            _render_html(
                f'<div style="font-size:0.83rem; color:{theme["muted"]}; padding-top:0.55rem;">'
                "Uses live weather data, our trained solar forecast model, and local engineering manuals to answer with citations."
                "</div>"
            )

    if ask_clicked:
        cleaned_query = (query_text or "").strip()
        if not cleaned_query:
            st.warning("Please type a question or pick one of the quick questions above.")
        else:
            preset_key = st.session_state.get("agent_preset")
            slug = QUICK_QUESTIONS[preset_key][0] if preset_key in QUICK_QUESTIONS else "custom_question"
            with st.spinner("Running live forecast tools and searching engineering guides..."):
                try:
                    trace_result = run_agent_sync(
                        query=cleaned_query,
                        max_steps=6,
                        save_trace_dir=DEFAULT_TRACES_DIR,
                        trace_slug=slug,
                    )
                    st.session_state["agent_last_trace"] = trace_result
                    st.session_state["agent_handshake"] = {
                        "status": "connected",
                        "protocol": trace_result.get("mcp_protocol", "stdio"),
                        "handshake_ms": trace_result.get("total_latency_ms", 0.0),
                        "tools": trace_result.get("mcp_tools_discovered", []),
                        "model_metadata": trace_result.get("mcp_model_metadata", {}),
                    }
                except Exception as exc:
                    st.error(f"Assistant could not complete the request: {exc}")

    trace = st.session_state.get("agent_last_trace")

    if trace is not None:
        with st.container(key="agent_answer_card"):
            mode_label = (
                f"Live AI ({trace.get('model_used')})"
                if trace.get("mode") == "gemini_agent"
                else "Verified Tool Planner"
            )
            _render_html(
                f'<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.65rem;">'
                f'<span class="pixel-card-label" style="margin:0; color:{theme["accent_text"]};">Assistant Answer</span>'
                f'<span style="font-family:\'JetBrains Mono\', monospace; font-size:0.78rem; color:{theme["muted"]};">'
                f'{mode_label} · {trace.get("step_count", 0)} tool checks · {trace.get("total_latency_ms", 0.0) / 1000.0:.2f}s'
                f"</span></div>"
            )
            st.markdown(
                format_answer_for_display(
                    trace.get("final_answer", "_No answer returned._")
                )
            )

        rag_sources = trace.get("rag_sources", [])
        if rag_sources:
            _render_html('<div class="section-heading">Sources Used</div>')
            rows_html = []
            for src in rag_sources:
                fname = str(src.get("source_file", ""))
                friendly = SOURCE_DISPLAY_NAMES.get(fname, fname)
                section = str(src.get("section", ""))
                score_pct = float(src.get("score", 0.0)) * 100.0
                rows_html.append(
                    f'<div class="source-row">'
                    f'<div><div class="source-title">{html.escape(friendly)}</div>'
                    f'<div class="source-sec">{html.escape(section)}</div></div>'
                    f'<div class="source-score">{score_pct:.0f}% match</div>'
                    f"</div>"
                )
            _render_html("".join(rows_html))

        steps_list = trace.get("steps", [])
        tr_hdr_col, dl_col = st.columns([3.2, 1.0], gap="small")
        with tr_hdr_col:
            _render_html(
                f'<div style="font-size:0.82rem; color:{theme["muted"]}; padding-top:0.5rem;">'
                f"Audit record: {len(steps_list)} verified tool calls · {trace.get('total_latency_ms', 0.0):,.0f} ms total"
                "</div>"
            )
        with dl_col:
            trace_json_bytes = json.dumps(trace, indent=2, ensure_ascii=False).encode("utf-8")
            st.download_button(
                label="Download Trace JSON",
                data=trace_json_bytes,
                file_name=f"solar_assistant_trace_{trace.get('mode', 'run')}.json",
                mime="application/json",
                width="stretch",
                key="agent_download_trace_btn",
            )

        with st.expander(
            f"View Agent Tool Steps & MCP Trace ({len(steps_list)} steps)",
            expanded=False,
        ):
            if trace.get("fallback_reason"):
                st.caption(f"Planner note: {trace['fallback_reason']}")
            meta = trace.get("mcp_model_metadata", {})
            if meta:
                st.caption(
                    f"Verified model metadata: `{meta.get('model_name')}` ({meta.get('architecture')}, "
                    f"Test RMSE `{meta.get('test_metrics', {}).get('rmse_kw', 0.0):.2f} kW`, "
                    f"Test R² `{meta.get('test_metrics', {}).get('r2', 0.0):.4f}`)"
                )
            if not steps_list:
                st.caption("No tool steps were recorded.")
            for st_item in steps_list:
                step_no = st_item.get("step", "?")
                t_name = st_item.get("tool_name", "unknown")
                lat_ms = st_item.get("latency_ms", 0.0)
                st.markdown(f"**Step {step_no:02d} — `{t_name}`** ({lat_ms:.1f} ms)")
                a_col, o_col = st.columns([1.0, 1.6], gap="medium")
                with a_col:
                    st.caption("Inputs")
                    st.code(json.dumps(st_item.get("arguments", {}), indent=2), language="json")
                with o_col:
                    st.caption("Output")
                    st.code(
                        json.dumps(st_item.get("output", {}), indent=2, ensure_ascii=False),
                        language="json",
                    )
                st.divider()

    with st.expander("How This Assistant Works (MCP + RAG)", expanded=False):
        c1, c2 = st.columns([1.6, 1.0], gap="medium")
        with c1:
            model_chain_desc = (
                f"`{PRIMARY_GEMINI_MODEL}` -> `{FALLBACK_GEMINI_MODEL}` -> verified deterministic tool planner"
                if has_gemini_key
                else "Verified deterministic tool planner (no Gemini API key set)"
            )
            st.markdown(
                f"""
                - **Live Tool Server (MCP):** Connects over standard MCP client-server sessions to 5 live tools: live weather forecast, panel temperature estimator, trained PyTorch solar power predictor, inverter fault checker, and local reference search.
                - **Engineering Knowledge Base (RAG):** Searches 3 local solar engineering guides (inverter maintenance & safety, thermal efficiency physics, and Malaysia Solar ATAP dispatch rules) using a local vector database so every recommendation cites its source.
                - **Automatic Model Fallback:** {model_chain_desc}.
                """
            )
        with c2:
            probe_clicked = st.button(
                "Verify MCP Handshake",
                type="secondary",
                width="stretch",
                key="agent_probe_btn",
            )
            if probe_clicked:
                with st.spinner("Testing live tool server connection..."):
                    try:
                        st.session_state["agent_handshake"] = probe_mcp_server_sync()
                    except Exception as exc:
                        st.error(f"Connection test failed: {exc}")

            handshake = st.session_state.get("agent_handshake")
            if handshake is not None:
                tools_list = handshake.get("tools", [])
                meta = handshake.get("model_metadata", {})
                st.success(
                    f"Connected ({handshake.get('handshake_ms', 0.0):.0f} ms) · "
                    f"{len(tools_list)} live tools discovered · "
                    f"Model `{meta.get('model_name', 'SolarBrain_v1_compact')}` verified."
                )
                st.caption("Tools: " + ", ".join(f"`{t}`" for t in tools_list))
            else:
                st.caption("Click Verify MCP Handshake to test live tool discovery and model metadata.")


def main() -> None:
    init_app_state()
    predictor = get_cached_predictor()
    live = compute_live_operating_state(predictor)
    theme_key = str(live["theme_key"])
    theme = THEMES[theme_key]

    if "prev_theme" not in st.session_state:
        st.session_state["prev_theme"] = theme_key
    if "theme_ripple_id" not in st.session_state:
        st.session_state["theme_ripple_id"] = 0

    emit_ripple = False
    if st.session_state["prev_theme"] != theme_key:
        st.session_state["prev_theme"] = theme_key
        st.session_state["theme_ripple_id"] = int(st.session_state["theme_ripple_id"]) + 1
        emit_ripple = True

    active_tab = str(st.session_state["active_tab"])
    inject_dynamic_solar_css(
        active_tab=active_tab,
        theme=theme,
        emit_ripple=emit_ripple,
        ripple_id=int(st.session_state["theme_ripple_id"]),
    )

    active_tab = render_top_navigation()

    with st.container(key=f"tab_stage_{active_tab}"):
        if active_tab == "live_forecast":
            render_tab1_live_forecast(predictor, live=live, theme=theme)
        elif active_tab == "real_data":
            render_tab2_real_data(predictor, theme=theme)
        elif active_tab == "model_accuracy":
            render_tab3_model_accuracy(predictor, theme=theme, theme_key=theme_key)
        else:
            render_tab4_ai_assistant(theme=theme)


if __name__ == "__main__":
    main()
