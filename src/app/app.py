"""
VoltCast — Solar PV Power Forecaster & AI Assistant (2-Tab Dashboard).

Visual design, SVG artwork, layout structure, and time-capped sunlight UX
merged with our real backend:
  - Single verified PyTorch SolarBrain ANN (5 -> 16 -> 16 -> 1, 385 params)
    loaded strictly via src.model.predict.SolarPowerPredictor
  - Digital-twin >15% inverter-dropout health monitor via src.app.logic
  - Genuine stdio MCP server + local ChromaDB RAG + zero-quota deterministic
    fallback via src.agent.orchestrator
"""

from __future__ import annotations

import base64
import concurrent.futures
import html
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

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
from src.app.logic import (  # noqa: E402
    PEAK_PLANT_CAPACITY_KW,
    evaluate_maintenance_alert,
)
from src.model.predict import (  # noqa: E402
    SolarPowerPredictor,
    compute_cyclical_time,
    estimate_module_temperature,
    load_predictor,
)

MODELS_DIR = ROOT_DIR / "models"

TIME_SLOTS = tuple(f"{m // 60:02d}:{m % 60:02d}" for m in range(0, 24 * 60, 15))

NAV_ITEMS: list[tuple[str, str]] = [
    ("live_forecast", "Live Forecast"),
    ("ai_assistant", "AI Assistant"),
]

QUICK_QUESTIONS: list[tuple[str, str, str, str]] = [
    (
        "Live 6-Hr Forecast (Any City / KL)",
        "quick_q_live_6_hr_forecast",
        "city_forecast_atap",
        "Forecast solar PV output for Kuala Lumpur over the next 6 hours using live weather, "
        "estimate module temp, run SolarBrain ANN, and advise on daytime self-consumption "
        "under Malaysia Solar ATAP.",
    ),
    (
        "Diagnose Inverter Fault",
        "quick_q_diagnose_inverter_fault",
        "inverter_dropout_om",
        "At 13:30 with 0.87 kW/m² irradiation, 31°C ambient, and 57°C module temp, our plant "
        "only produced 1,900 kW instead of healthy output. Run our ANN health check and give "
        "cited O&M troubleshooting steps.",
    ),
    (
        "High Heat Impact",
        "quick_q_high_heat_impact",
        "thermal_derating_physics",
        "Compare predicted midday PV power at 0.95 kW/m² when module temperature rises from "
        "45°C to 68°C, and explain the thermal derating physics with sources.",
    ),
    (
        "Analyze My Tab 1 Scenario",
        "quick_q_analyze_my_tab_1_scenario",
        "tab1_live_analysis",
        "Analyze my current Tab 1 reading using SolarBrain ANN and give cited engineering advice.",
    ),
]

SOURCE_DISPLAY_NAMES: dict[str, str] = {
    "01_pv_inverter_om_troubleshooting.md": "PV Inverter Fault & Maintenance Guide",
    "02_thermal_derating_noct_physics.md": "Solar Panel Heat & NOCT Physics Guide",
    "03_malaysia_solar_atap_nem_dispatch.md": "Malaysia Solar ATAP & NEM Dispatch Guide",
}

PERSISTED_TAB1_DEFAULTS: dict[str, Any] = {
    "saved_time_str": "12:30",
    "saved_irrad": 0.92,
    "saved_sky_ratio": 0.74,
    "saved_air_temp": 31.0,
    "saved_noct_auto": True,
    "saved_manual_panel_temp": 59.8,
    "saved_fault_check": False,
    "saved_actual_kw": 16200.0,
}

THEMES: dict[str, dict[str, Any]] = {
    "day": {
        "is_light": True,
        "status_label": "NORMAL DAYTIME",
        "status_cls": "badge-normal",
        "canvas": "#FDF6E7",
        "card": "#FFFDF8",
        "card_alt": "#F5EAD4",
        "plot_bg": "#FAF2E1",
        "nav_bg": "#FFFDF8",
        "nav_btn_bg": "#F7EDD9",
        "border": "#E5D3B3",
        "grid": "#EAE0C8",
        "shadow": "#DCC7A1",
        "text": "#1E293B",
        "muted": "#5B6472",
        "accent": "#D97706",
        "accent_text": "#B45309",
        "accent_soft": "rgba(217, 119, 6, 0.12)",
        "accent_glow": "rgba(217, 119, 6, 0.24)",
        "primary_btn_bg": "#D97706",
        "primary_btn_text": "#FFFDF8",
        "primary_border": "#B45309",
        "primary_btn_hover": "#B45309",
        "secondary_btn_hover": "#EFE2C6",
        "secondary": "#0284C7",
        "secondary_soft": "rgba(2, 132, 199, 0.12)",
        "alert": "#EA580C",
        "alert_text": "#9A3412",
        "alert_soft": "rgba(234, 88, 12, 0.13)",
        "ripple_bg": "radial-gradient(circle at 28% 45%, rgba(253, 224, 71, 0.48) 0%, rgba(253, 246, 231, 0.88) 55%, rgba(253, 246, 231, 0.0) 100%)",
    },
    "heat": {
        "is_light": True,
        "status_label": "HIGH HEAT",
        "status_cls": "badge-alert",
        "canvas": "#FFF1E6",
        "card": "#FFFBF7",
        "card_alt": "#FDE4D2",
        "plot_bg": "#FFF6EE",
        "nav_bg": "#FFFBF7",
        "nav_btn_bg": "#FDE6D5",
        "border": "#F1C6A8",
        "grid": "#F5D6BF",
        "shadow": "#E5B492",
        "text": "#271C19",
        "muted": "#6E564F",
        "accent": "#EA580C",
        "accent_text": "#C2410C",
        "accent_soft": "rgba(234, 88, 12, 0.12)",
        "accent_glow": "rgba(234, 88, 12, 0.24)",
        "primary_btn_bg": "#EA580C",
        "primary_btn_text": "#FFFBF7",
        "primary_border": "#C2410C",
        "primary_btn_hover": "#C2410C",
        "secondary_btn_hover": "#FBD7BE",
        "secondary": "#0284C7",
        "secondary_soft": "rgba(2, 132, 199, 0.12)",
        "alert": "#DC2626",
        "alert_text": "#991B1B",
        "alert_soft": "rgba(220, 38, 38, 0.12)",
        "ripple_bg": "radial-gradient(circle at 28% 45%, rgba(251, 146, 60, 0.48) 0%, rgba(255, 241, 230, 0.88) 55%, rgba(255, 241, 230, 0.0) 100%)",
    },
    "night": {
        "is_light": False,
        "status_label": "NIGHT STANDBY",
        "status_cls": "badge-night",
        "canvas": "#111927",
        "card": "#1B2738",
        "card_alt": "#15202F",
        "plot_bg": "#111927",
        "nav_bg": "#172232",
        "nav_btn_bg": "#1B2738",
        "border": "#324660",
        "grid": "#223247",
        "shadow": "#090E17",
        "text": "#F4F6F8",
        "muted": "#9FB3C8",
        "accent": "#F5B041",
        "accent_text": "#F5B041",
        "accent_soft": "rgba(245, 176, 65, 0.14)",
        "accent_glow": "rgba(245, 176, 65, 0.34)",
        "primary_btn_bg": "#F5B041",
        "primary_btn_text": "#111927",
        "primary_border": "#FDE68A",
        "primary_btn_hover": "#F8C466",
        "secondary_btn_hover": "#25364C",
        "secondary": "#60A5FA",
        "secondary_soft": "rgba(96, 165, 250, 0.15)",
        "alert": "#F97316",
        "alert_text": "#FDBA74",
        "alert_soft": "rgba(249, 115, 22, 0.16)",
        "ripple_bg": "radial-gradient(circle at 28% 45%, rgba(50, 70, 96, 0.65) 0%, rgba(17, 25, 39, 0.90) 55%, rgba(17, 25, 39, 0.0) 100%)",
    },
    "dropout": {
        "is_light": False,
        "status_label": "FAULT ALERT",
        "status_cls": "badge-alert",
        "canvas": "#181C24",
        "card": "#222834",
        "card_alt": "#1B202A",
        "plot_bg": "#181C24",
        "nav_bg": "#1D222D",
        "nav_btn_bg": "#222834",
        "border": "#3E3535",
        "grid": "#2B313E",
        "shadow": "#0D1016",
        "text": "#F4F6F8",
        "muted": "#A3B1C2",
        "accent": "#F97316",
        "accent_text": "#FB923C",
        "accent_soft": "rgba(249, 115, 22, 0.15)",
        "accent_glow": "rgba(249, 115, 22, 0.36)",
        "primary_btn_bg": "#F97316",
        "primary_btn_text": "#181C24",
        "primary_border": "#FDBA74",
        "primary_btn_hover": "#FB923C",
        "secondary_btn_hover": "#2D3443",
        "secondary": "#60A5FA",
        "secondary_soft": "rgba(96, 165, 250, 0.15)",
        "alert": "#F97316",
        "alert_text": "#FDBA74",
        "alert_soft": "rgba(249, 115, 22, 0.18)",
        "ripple_bg": "radial-gradient(circle at 28% 45%, rgba(249, 115, 22, 0.45) 0%, rgba(24, 28, 36, 0.92) 55%, rgba(24, 28, 36, 0.0) 100%)",
    },
}

st.set_page_config(
    page_title="VoltCast · Solar PV Power Forecaster",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def solar_clear_sky_limit(frac_hr: float) -> float:
    """Realistic hour-based maximum sunlight irradiance cap (kW/m²)."""
    if frac_hr <= 6.0 or frac_hr >= 18.5:
        return 0.0
    elev = math.sin(math.pi * (frac_hr - 6.0) / 12.5)
    return round(max(0.04, 1.25 * (elev ** 1.15)), 2)


def parse_time_to_fractional_hour(time_str: str) -> float:
    """Convert HH:MM string to fractional hour in [0, 24)."""
    hh, mm = time_str.split(":")
    return int(hh) + int(mm) / 60.0


def format_answer_for_display(text: str) -> str:
    """Replace raw knowledge-base markdown filenames with friendly titles for display."""
    formatted = text
    for raw_name, friendly_title in SOURCE_DISPLAY_NAMES.items():
        formatted = formatted.replace(raw_name, friendly_title)
    return formatted


def _compact_html(markup: str) -> str:
    """Strip leading whitespace and empty lines so Markdown never treats HTML/SVG as code blocks."""
    return "\n".join(line.strip() for line in markup.splitlines() if line.strip())


def render_html(markup: str) -> None:
    """Render raw HTML/SVG/CSS safely without CommonMark indented-code-block artifacts."""
    st.markdown(_compact_html(markup), unsafe_allow_html=True)


def _svg_data_uri(svg_markup: str) -> str:
    """Encode an inline SVG string as a base64 CSS data URI."""
    encoded = base64.b64encode(svg_markup.strip().encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


@st.cache_resource
def get_cached_predictor() -> SolarPowerPredictor:
    """Load our trained PyTorch SolarBrain weights and StandardScalers once per process."""
    return load_predictor(MODELS_DIR)


@st.cache_resource
def get_agent_executor() -> concurrent.futures.ThreadPoolExecutor:
    """Process-wide background worker pool for non-blocking Tab 2 MCP + RAG execution."""
    return concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="voltcast-ai")


def _run_agent_background_job(
    query: str,
    trace_slug: str,
    tab1_context: dict[str, Any],
) -> dict[str, Any]:
    """Pure-Python worker entrypoint (ZERO Streamlit calls inside the background thread)."""
    return run_agent_sync(
        query=str(query),
        max_steps=6,
        save_trace_dir=DEFAULT_TRACES_DIR,
        trace_slug=str(trace_slug),
        tab1_context=dict(tab1_context),
    )


# ──────────────────────────────────────────────────────────────────────────────
# Pixel SVG Artwork (copied visual style from VoltCast reference)
# ──────────────────────────────────────────────────────────────────────────────

def logo_svg(theme: dict[str, Any]) -> str:
    """Crisp 20x20 two-tone pixel-art Solar Panel + Sun icon."""
    sun_col = theme["accent"]
    panel_col = theme["secondary"]
    frame_col = theme["text"]
    grid_col = theme["card"] if theme["is_light"] else theme["canvas"]
    glint_col = "#FEF3C7" if theme["is_light"] else "#BAE6FD"
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" width="24" height="24" shape-rendering="crispEdges">'
        f'<rect x="14" y="2" width="4" height="4" fill="{sun_col}"/>'
        f'<rect x="15" y="1" width="2" height="6" fill="{sun_col}"/>'
        f'<rect x="13" y="3" width="6" height="2" fill="{sun_col}"/>'
        f'<rect x="12" y="5" width="1" height="1" fill="{sun_col}"/>'
        f'<rect x="1" y="7" width="13" height="9" fill="{frame_col}"/>'
        f'<rect x="2" y="8" width="11" height="7" fill="{grid_col}"/>'
        f'<rect x="2" y="8" width="3" height="3" fill="{panel_col}"/>'
        f'<rect x="6" y="8" width="3" height="3" fill="{panel_col}"/>'
        f'<rect x="10" y="8" width="3" height="3" fill="{panel_col}"/>'
        f'<rect x="11" y="8" width="2" height="1" fill="{glint_col}"/>'
        f'<rect x="2" y="12" width="3" height="3" fill="{panel_col}"/>'
        f'<rect x="6" y="12" width="3" height="3" fill="{panel_col}"/>'
        f'<rect x="10" y="12" width="3" height="3" fill="{panel_col}"/>'
        f'<rect x="6" y="16" width="3" height="1" fill="{frame_col}"/>'
        f'<rect x="7" y="17" width="1" height="1" fill="{frame_col}"/>'
        f'<rect x="4" y="18" width="7" height="1" fill="{frame_col}"/>'
        "</svg>"
    )


def ai_icon_svg(theme: dict[str, Any]) -> str:
    """Crisp 20x20 two-tone pixel-art Robot icon."""
    sun_col = theme["accent"]
    panel_col = theme["secondary"]
    frame_col = theme["text"]
    grid_col = theme["card"] if theme["is_light"] else theme["canvas"]
    glint_col = "#FEF3C7" if theme["is_light"] else "#BAE6FD"
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" width="24" height="24" shape-rendering="crispEdges">'
        f'<rect x="14" y="2" width="4" height="4" fill="{sun_col}"/>'
        f'<rect x="15" y="1" width="2" height="6" fill="{sun_col}"/>'
        f'<rect x="13" y="3" width="6" height="2" fill="{sun_col}"/>'
        f'<rect x="2" y="6" width="12" height="9" fill="{frame_col}"/>'
        f'<rect x="1" y="8" width="1" height="5" fill="{panel_col}"/>'
        f'<rect x="14" y="8" width="1" height="5" fill="{panel_col}"/>'
        f'<rect x="3" y="7" width="10" height="7" fill="{grid_col}"/>'
        f'<rect x="4" y="9" width="3" height="3" fill="{panel_col}"/>'
        f'<rect x="9" y="9" width="3" height="3" fill="{panel_col}"/>'
        f'<rect x="4" y="9" width="1" height="1" fill="{glint_col}"/>'
        f'<rect x="9" y="9" width="1" height="1" fill="{glint_col}"/>'
        f'<rect x="5" y="13" width="6" height="1" fill="{sun_col}"/>'
        f'<rect x="5" y="16" width="6" height="1" fill="{frame_col}"/>'
        f'<rect x="3" y="17" width="10" height="2" fill="{panel_col}"/>'
        "</svg>"
    )


def user_icon_svg(theme: dict[str, Any]) -> str:
    """Compact 20x20 pixel user avatar icon."""
    c_main = theme["accent"]
    c_frame = theme["text"]
    c_bg = theme["card"] if theme["is_light"] else theme["canvas"]
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" width="20" height="20" shape-rendering="crispEdges">'
        f'<rect x="2" y="2" width="16" height="16" fill="{c_bg}"/>'
        f'<rect x="7" y="4" width="6" height="6" fill="{c_main}"/>'
        f'<rect x="6" y="5" width="8" height="4" fill="{c_main}"/>'
        f'<rect x="4" y="12" width="12" height="5" fill="{c_frame}"/>'
        f'<rect x="5" y="11" width="10" height="6" fill="{c_main}"/>'
        "</svg>"
    )


def send_arrow_svg() -> str:
    """Minimal white right-arrow SVG for the chat send button."""
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" width="20" height="20" fill="none" '
        'stroke="#FFFFFF" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">'
        '<line x1="4" y1="10" x2="16" y2="10"/>'
        '<polyline points="11 5 16 10 11 15"/>'
        "</svg>"
    )


def thermometer_svg(temp_c: float, theme: dict[str, Any], is_alert: bool = False) -> str:
    """Crisp 16x24 pixel-art thermometer synced to active light/dark theme."""
    fill_color = (
        theme["alert"]
        if (is_alert or temp_c >= 60.0)
        else (theme["accent"] if temp_c >= 42.0 else theme["secondary"])
    )
    frame_color = theme["muted"]
    tube_bg = theme["canvas"]
    tick_color = theme["border"]
    ratio = min(1.0, max(0.12, (temp_c - 15.0) / 60.0))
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


def build_solar_scene_svg(
    predicted_kw: float,
    irrad: float,
    amb_temp: float,
    mod_temp: float,
    time_str: str,
    is_night: bool,
    is_fault: bool,
    theme: dict[str, Any],
) -> str:
    """
    Dynamic slider-driven pixel solar farm SVG (copied from VoltCast visual design
    with added stormy inverter-fault state for our digital-twin checker).
    """
    frac_hr = parse_time_to_fractional_hour(time_str)
    max_cap = solar_clear_sky_limit(frac_hr)
    sky_ratio = (irrad / max_cap) if max_cap > 0.0 else 0.0
    is_twilight = (not is_night) and (frac_hr < 7.25 or frac_hr > 17.25)

    if is_night:
        mode = "night"
        sky_bands = ("#0B1422", "#111F33", "#162A44", "#1D3554", "#244062")
        hill_far, hill_mid, hill_near, hill_stripe = "#1C2E3F", "#1B3B3A", "#142E2C", "#1F443F"
        title_col, sub_col = "#F4F6F8", "#9FB3C8"
        panel_base, panel_glint, panel_frame, line_col = "#18283E", "#355C85", "#6E859E", "#9FB3C8"
    elif is_fault:
        mode = "dropout"
        sky_bands = ("#232D3F", "#313E54", "#41516B", "#556883", "#6B7E98")
        hill_far, hill_mid, hill_near, hill_stripe = "#3F4B4E", "#39523F", "#2A3E30", "#4B664D"
        title_col, sub_col = "#F4F6F8", "#CBD5E1"
        panel_base, panel_glint, panel_frame, line_col = "#1B293E", "#4A6E94", "#CBD5E1", "#E2E8F0"
    elif sky_ratio < 0.42:
        mode = "cloudy"
        sky_bands = ("#527EA3", "#6B98BD", "#8BB4D4", "#AFCDE3", "#CFE1EE")
        hill_far, hill_mid, hill_near, hill_stripe = "#5E8B63", "#4D8247", "#376634", "#649956"
        title_col, sub_col = "#1E293B", "#334155"
        panel_base, panel_glint, panel_frame, line_col = "#1C3554", "#5DADE2", "#CBD5E1", "#1E293B"
    elif amb_temp >= 35.0 or mod_temp >= 60.0:
        mode = "heat"
        sky_bands = ("#D97724", "#E68A2E", "#F5B041", "#F8C868", "#FDE09E")
        hill_far, hill_mid, hill_near, hill_stripe = "#B7953B", "#6F8F3D", "#4B6B2B", "#85A349"
        title_col, sub_col = "#1E1613", "#4A3229"
        panel_base, panel_glint, panel_frame, line_col = "#1E3A5F", "#5DADE2", "#E2E8F0", "#1E293B"
    elif is_twilight:
        mode = "twilight"
        sky_bands = ("#3B5B8C", "#7C6E98", "#D98A5F", "#F4B974", "#FDE4A6")
        hill_far, hill_mid, hill_near, hill_stripe = "#8D7B4A", "#587F3E", "#3D622E", "#6C9448"
        title_col, sub_col = "#FFFFFF", "#F1F5F9"
        panel_base, panel_glint, panel_frame, line_col = "#1B3658", "#FBBF24", "#E2E8F0", "#1E293B"
    else:
        mode = "sunny"
        sky_bands = ("#F5B041", "#F8C25C", "#FAD67E", "#FCE6A6", "#FEF3C7")
        hill_far, hill_mid, hill_near, hill_stripe = "#D4A847", "#6FA342", "#487B32", "#84B84E"
        title_col, sub_col = "#1E293B", "#475569"
        panel_base, panel_glint, panel_frame, line_col = "#1D3B60", "#5DADE2", "#E2E8F0", "#1E293B"

    band_h = 68
    band_rects = "".join(
        f'<rect x="-200" y="{idx * band_h}" width="880" height="{band_h + 2}" fill="{col}"/>'
        for idx, col in enumerate(sky_bands)
    )

    if mode == "night":
        n_prog = min(1.0, max(0.0, ((frac_hr - 18.5) % 24.0) / 11.5))
        mx = int(round(92 + n_prog * 296))
        my = int(round(142 - math.sin(math.pi * n_prog) * 60))
        stars = (
            (46, 92, 3), (104, 112, 3), (164, 86, 4), (226, 108, 3),
            (284, 82, 4), (342, 118, 3), (416, 94, 3), (398, 168, 3),
            (296, 156, 3), (194, 152, 3), (74, 164, 3), (434, 138, 3),
        )
        celestial = "".join(
            f'<rect x="{sx}" y="{sy}" width="{sz}" height="{sz}" fill="#FDE68A" opacity="0.9"/>'
            for sx, sy, sz in stars
        ) + (
            f'<rect x="{mx}" y="{my}" width="34" height="34" fill="#FDE68A"/>'
            f'<rect x="{mx - 5}" y="{my + 5}" width="44" height="24" fill="#FDE68A"/>'
            f'<rect x="{mx + 5}" y="{my - 5}" width="24" height="44" fill="#FDE68A"/>'
            f'<rect x="{mx + 11}" y="{my - 2}" width="28" height="28" fill="#111F33"/>'
            f'<rect x="{mx + 15}" y="{my - 5}" width="24" height="26" fill="#111F33"/>'
        )
    elif mode == "dropout":
        d_prog = min(1.0, max(0.0, (frac_hr - 6.0) / 12.5))
        scx = int(round(84.0 + d_prog * 312.0))
        scy = int(round(212.0 - math.sin(math.pi * d_prog) * 124.0))
        celestial = (
            f'<rect x="{scx - 22}" y="{scy - 22}" width="44" height="44" fill="#F5B041" opacity="0.42"/>'
            f'<rect x="{scx - 14}" y="{scy - 14}" width="28" height="28" fill="#FDE68A" opacity="0.58"/>'
            f'<rect x="{scx - 64}" y="{scy + 2}" width="118" height="24" fill="#364459"/>'
            f'<rect x="{scx - 44}" y="{scy - 14}" width="68" height="20" fill="#4B5B73"/>'
            f'<rect x="{scx - 148}" y="{scy + 36}" width="92" height="18" fill="#3E4D63"/>'
            f'<rect x="{scx - 128}" y="{scy + 24}" width="50" height="14" fill="#556883"/>'
            f'<polygon points="{scx - 6},{scy + 26} {scx - 16},{scy + 46} {scx - 6},{scy + 46} '
            f'{scx - 14},{scy + 64} {scx + 4},{scy + 40} {scx - 6},{scy + 40}" fill="#F97316" opacity="0.90"/>'
        )
    else:
        d_prog = min(1.0, max(0.0, (frac_hr - 6.0) / 12.5))
        scx = int(round(84.0 + d_prog * 312.0))
        scy = int(round(212.0 - math.sin(math.pi * d_prog) * 124.0))
        sun_core = "#FFFBEB" if mode == "sunny" else ("#FEF3C7" if mode in ("heat", "twilight") else "#F8FAFC")
        sun_halo = "#FDE68A" if mode == "sunny" else ("#F59E0B" if mode in ("heat", "twilight") else "#E2E8F0")
        ray_op = "0.0" if irrad <= 1e-4 else ("0.22" if mode not in ("cloudy", "twilight") else "0.12")
        clouds = (
            f'<rect x="{scx - 58}" y="{scy + 12}" width="92" height="20" fill="#E2E8F0"/>'
            f'<rect x="{scx - 42}" y="{scy - 2}" width="54" height="16" fill="#F8FAFC"/>'
            '<rect x="188" y="142" width="74" height="15" fill="#E2E8F0" opacity="0.9"/>'
            if mode == "cloudy"
            else ""
        )
        celestial = (
            f'<polygon points="{scx},{scy} {scx - 180},0 {scx - 110},0" fill="{sun_core}" opacity="{ray_op}"/>'
            f'<polygon points="{scx},{scy} -120,{scy + 20} -120,{scy + 84}" fill="{sun_core}" opacity="{ray_op}"/>'
            f'<polygon points="{scx},{scy} 600,{scy + 40} 600,{scy + 104}" fill="{sun_core}" opacity="{ray_op}"/>'
            f'<rect x="{scx - 30}" y="{scy - 30}" width="60" height="60" fill="{sun_halo}" opacity="0.45"/>'
            f'<rect x="{scx - 22}" y="{scy - 22}" width="44" height="44" fill="{sun_halo}"/>'
            f'<rect x="{scx - 16}" y="{scy - 16}" width="32" height="32" fill="{sun_core}"/>'
            + clouds
        )

    landscape = (
        f'<polygon points="-200,312 64,284 144,290 224,312 312,286 402,272 680,296 680,900 -200,900" fill="{hill_far}"/>'
        f'<polygon points="270,318 350,290 435,288 680,310 680,336 395,314 310,332" fill="{hill_stripe}" opacity="0.5"/>'
        f'<polygon points="-200,334 92,304 186,310 286,340 382,332 680,362 680,900 -200,900" fill="{hill_mid}"/>'
        f'<polygon points="-200,356 100,328 212,344 316,372 680,390 680,414 300,394 180,366 70,360 -200,380" fill="{hill_stripe}" opacity="0.65"/>'
        f'<polygon points="-200,400 126,384 266,404 396,410 680,430 680,900 -200,900" fill="{hill_near}"/>'
        f'<rect x="28" y="546" width="14" height="9" fill="{hill_mid}"/>'
        f'<rect x="44" y="558" width="18" height="11" fill="{hill_stripe}"/>'
        f'<rect x="424" y="564" width="16" height="9" fill="{hill_mid}"/>'
    )

    def pv_panel(x: int, y: int, w: int, h: int, skew: int, faulted: bool = False) -> str:
        p1, p2 = f"{x},{y}", f"{x + w},{y - skew}"
        p3, p4 = f"{x + w + 16},{y + h - skew}", f"{x + 16},{y + h}"
        ip1, ip2 = f"{x + 4},{y + 3}", f"{x + w - 2},{y - skew + 3}"
        ip3, ip4 = f"{x + w + 12},{y + h - skew - 3}", f"{x + 18},{y + h - 3}"
        shadow = (
            f'<polygon points="{x + 10},{y + h + 10} {x + w + 12},{y + h - skew + 8} '
            f'{x + w + 20},{y + h - skew + 14} {x + 16},{y + h + 16}" fill="#0D141D" opacity="0.30"/>'
        )
        lx1, ly1 = x + 20, y + h - 1
        lx2, ly2 = x + w - 6, y + h - skew - 1
        legs = (
            f'<rect x="{lx1}" y="{ly1}" width="4" height="15" fill="#94A3B8"/>'
            f'<rect x="{lx2}" y="{ly2}" width="4" height="14" fill="#94A3B8"/>'
            f'<rect x="{lx1 - 3}" y="{ly1 + 13}" width="10" height="3" fill="#64748B"/>'
            f'<rect x="{lx2 - 3}" y="{ly2 + 12}" width="10" height="3" fill="#64748B"/>'
        )
        grids = "".join(
            f'<line x1="{int(x + 4 + (w - 6) * fr)}" y1="{int(y + 3 - skew * fr)}" '
            f'x2="{int(x + 4 + (w - 6) * fr) + 12}" y2="{int(y + 3 - skew * fr) + h - 6}" '
            'stroke="#9FB3C8" stroke-width="1.1" opacity="0.7"/>'
            for fr in (0.25, 0.5, 0.75)
        )
        mid_line = (
            f'<line x1="{x + 10}" y1="{int(y + h * 0.5)}" x2="{x + w + 6}" '
            f'y2="{int(y - skew + h * 0.5)}" stroke="#9FB3C8" stroke-width="1.1" opacity="0.7"/>'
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
                f'<polygon points="{x + 8},{y + 5} {x + 26},{y + 3} {x + 38},{y + h - 5} '
                f'{x + 20},{y + h - 5}" fill="{panel_glint}" opacity="0.38"/>'
            )
        return (
            shadow
            + legs
            + f'<polygon points="{p1} {p2} {p3} {p4}" fill="{panel_frame}" stroke="#1F2D3D" stroke-width="1.5"/>'
            + f'<polygon points="{ip1} {ip2} {ip3} {ip4}" fill="{panel_base}"/>'
            + grids
            + mid_line
            + overlay
        )

    panels = "".join((
        pv_panel(46, 396, 66, 27, 8, False),
        pv_panel(124, 384, 66, 27, 8, is_fault),
        pv_panel(202, 372, 66, 27, 8, False),
        pv_panel(64, 448, 80, 33, 10, False),
        pv_panel(158, 434, 80, 33, 10, is_fault),
        pv_panel(252, 420, 80, 33, 10, False),
        pv_panel(98, 508, 96, 40, 11, False),
        pv_panel(210, 492, 96, 40, 11, is_fault),
        pv_panel(322, 476, 92, 38, 11, False),
    ))

    out_label = f"Output: {predicted_kw:,.1f} kW"
    sun_label = f"Sunlight: {irrad:.2f} kW/m²"
    pill_bg = theme["card"]
    out_border = theme["alert"] if is_fault else theme["accent"]
    out_text = theme["alert_text"] if is_fault else theme["accent_text"]
    callouts = (
        f'<polyline points="160,398 182,326 206,326" fill="none" stroke="{line_col}" stroke-width="1.8"/>'
        f'<rect x="156" y="394" width="7" height="7" fill="{out_border}" stroke="{theme["canvas"]}" stroke-width="1.5"/>'
        f'<rect x="206" y="309" width="186" height="32" rx="5" fill="{pill_bg}" fill-opacity="0.96" stroke="{out_border}" stroke-width="1.8"/>'
        f'<text x="218" y="329" fill="{out_text}" font-family="JetBrains Mono, monospace" font-size="11.5" font-weight="700">{out_label}</text>'
        f'<polyline points="268,518 282,576 294,576" fill="none" stroke="{line_col}" stroke-width="1.8"/>'
        f'<rect x="264" y="514" width="7" height="7" fill="{theme["secondary"]}" stroke="{theme["canvas"]}" stroke-width="1.5"/>'
        f'<rect x="294" y="560" width="154" height="32" rx="5" fill="{pill_bg}" fill-opacity="0.96" stroke="{theme["secondary"]}" stroke-width="1.8"/>'
        f'<text x="305" y="580" fill="{theme["text"]}" font-family="JetBrains Mono, monospace" font-size="11" font-weight="600">{sun_label}</text>'
    )
    header_svg = (
        f'<text x="28" y="42" fill="{title_col}" font-family="Plus Jakarta Sans, sans-serif" font-size="18.5" font-weight="800" letter-spacing="0.3">VOLTCAST TELEMETRY</text>'
        f'<text x="28" y="62" fill="{sub_col}" font-family="JetBrains Mono, monospace" font-size="10.8" font-weight="600" letter-spacing="0.9">PLANT 1 · {time_str} HRS · {amb_temp:.1f}°C AIR</text>'
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 640" width="100%" height="100%" '
        f'preserveAspectRatio="xMidYMin meet" style="display:block; width:100%; height:100%; background:{hill_near};" shape-rendering="crispEdges">'
        + band_rects
        + celestial
        + landscape
        + panels
        + header_svg
        + callouts
        + "</svg>"
    )


def build_cycle_curve_svg(
    curve_kw: list[float],
    active_idx: int,
    time_str: str,
    active_kw: float,
    irrad: float,
    theme: dict[str, Any],
    is_night: bool = False,
    observed_actual_kw: float | None = None,
    is_fault: bool = False,
) -> str:
    """Inline stepped SVG 24-hour power curve with operating-point marker and night annotation."""
    w, h = 560, 212
    pad_l, pad_r, pad_t, pad_b = 50, 18, 14, 30
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    y_max = max(PEAK_PLANT_CAPACITY_KW * 1.08, max(curve_kw) * 1.12, 5000.0)

    def sx(idx: int) -> float:
        return pad_l + (idx / 95.0) * plot_w

    def sy(val: float) -> float:
        return pad_t + plot_h - (min(max(val, 0.0), y_max) / y_max) * plot_h

    step_pts: list[str] = []
    for idx, val in enumerate(curve_kw):
        px, py = sx(idx), sy(val)
        if idx > 0:
            step_pts.append(f"{px:.1f},{sy(curve_kw[idx - 1]):.1f}")
        step_pts.append(f"{px:.1f},{py:.1f}")
    poly = " ".join(step_pts)
    area = f"{sx(0):.1f},{sy(0):.1f} {poly} {sx(95):.1f},{sy(0):.1f}"

    grid = ""
    for tick_v in (0, 10000, 20000, 30000):
        gy = sy(tick_v)
        lbl = f"{tick_v // 1000}k" if tick_v > 0 else "0"
        grid += (
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{w - pad_r}" y2="{gy:.1f}" stroke="{theme["grid"]}" stroke-width="1"/>'
            f'<text x="{pad_l - 8}" y="{gy + 3.5:.1f}" text-anchor="end" fill="{theme["muted"]}" '
            f'font-family="JetBrains Mono, monospace" font-size="10">{lbl}</text>'
        )

    xt = ""
    for tick_idx, tick_lbl in ((0, "00:00"), (24, "06:00"), (48, "12:00"), (72, "18:00"), (95, "24:00")):
        gx = sx(tick_idx)
        xt += (
            f'<line x1="{gx:.1f}" y1="{pad_t}" x2="{gx:.1f}" y2="{pad_t + plot_h}" stroke="{theme["grid"]}"/>'
            f'<text x="{gx:.1f}" y="{h - 8}" text-anchor="middle" fill="{theme["muted"]}" '
            f'font-family="JetBrains Mono, monospace" font-size="10">{tick_lbl}</text>'
        )

    ax, ay = sx(active_idx), sy(active_kw)
    diamond = f"{ax:.1f},{ay - 6.5:.1f} {ax + 6.5:.1f},{ay:.1f} {ax:.1f},{ay + 6.5:.1f} {ax - 6.5:.1f},{ay:.1f}"

    actual_marker = ""
    if observed_actual_kw is not None:
        oy = sy(observed_actual_kw)
        ocol = theme["alert"] if is_fault else theme["secondary"]
        actual_marker = (
            f'<circle cx="{ax:.1f}" cy="{oy:.1f}" r="5.5" fill="{ocol}" stroke="{theme["card"]}" stroke-width="1.6">'
            f"<title>Observed Actual ({time_str}) — {observed_actual_kw:,.1f} kW</title></circle>"
        )

    zero_annot = ""
    if irrad <= 1e-4:
        bx, by = pad_l + plot_w * 0.5, pad_t + plot_h * 0.48
        zero_msg = (
            "No sunlight simulated — Night Standby active"
            if is_night
            else "Zero irradiance — Heavy Overcast Daytime"
        )
        zero_annot = (
            f'<rect x="{bx - 146:.1f}" y="{by - 15:.1f}" width="292" height="30" rx="5" '
            f'fill="{theme["card"]}" fill-opacity="0.94" stroke="{theme["border"]}"/>'
            f'<text x="{bx:.1f}" y="{by + 4:.1f}" text-anchor="middle" fill="{theme["muted"]}" '
            f'font-family="Inter, sans-serif" font-size="11.2" font-weight="500">{zero_msg}</text>'
        )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" style="display:block;">'
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="{theme["plot_bg"]}" stroke="{theme["border"]}"/>'
        f'{grid}{xt}'
        f'<polygon points="{area}" fill="{theme["accent"]}" fill-opacity="0.18"/>'
        f'<polyline points="{poly}" fill="none" stroke="{theme["accent"]}" stroke-width="2.3"/>'
        f'<line x1="{ax:.1f}" y1="{sy(0):.1f}" x2="{ax:.1f}" y2="{ay:.1f}" stroke="{theme["alert"]}" stroke-dasharray="3 3"/>'
        f'<polygon points="{diamond}" fill="{theme["alert"]}" stroke="{theme["card"]}" stroke-width="1.2">'
        f'<title>Selected ({time_str}) — {active_kw:,.1f} kW</title></polygon>'
        f'{actual_marker}{zero_annot}</svg>'
    )


def build_hero_robot_svg(theme: dict[str, Any], theme_key: str) -> str:
    """Standalone animated pixel-art VoltCast robot synced to active Day/Heat/Night/Fault theme."""
    if not theme["is_light"]:
        bot_shell, bot_shade, bot_frame = "#273B59", "#1B2A40", "#B6C8DC"
        visor_bg, eye_col = "#09111E", "#60A5FA"
        core_col = "#F97316" if theme_key == "dropout" else "#F5B041"
        shadow_col = "rgba(2, 6, 23, 0.55)"
        glint_col = "#BAE6FD"
    elif theme_key == "heat":
        bot_shell, bot_shade, bot_frame = "#FFFFFF", "#F4DFD0", "#271C19"
        visor_bg, eye_col, core_col = "#271C19", "#38BDF8", theme["accent"]
        shadow_col = "rgba(154, 52, 18, 0.18)"
        glint_col = "#FEF3C7"
    else:
        bot_shell, bot_shade, bot_frame = "#FFFFFF", "#E6ECF2", "#1E293B"
        visor_bg, eye_col, core_col = "#1E293B", "#38BDF8", theme["accent"]
        shadow_col = "rgba(30, 41, 59, 0.14)"
        glint_col = "#FEF3C7"

    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 220 190" width="186" height="160" '
        'class="vc-hero-bot-svg" shape-rendering="crispEdges" role="img" aria-label="VoltCast AI Robot">'
        f'<ellipse class="vc-bot-shadow" cx="110" cy="176" rx="44" ry="7" fill="{shadow_col}"/>'
        '<g class="vc-bot-body">'
        # Antenna stem + pulsing beacon
        f'<rect x="107" y="20" width="6" height="18" fill="{bot_frame}"/>'
        f'<rect class="vc-bot-beacon-halo" x="100" y="9" width="20" height="16" rx="3" fill="{core_col}" opacity="0.32"/>'
        f'<rect class="vc-bot-beacon" x="104" y="13" width="12" height="10" rx="2" fill="{core_col}" stroke="{bot_frame}" stroke-width="2"/>'
        # Ear modules
        f'<rect x="54" y="54" width="10" height="26" rx="2" fill="{theme["secondary"]}" stroke="{bot_frame}" stroke-width="2"/>'
        f'<rect x="156" y="54" width="10" height="26" rx="2" fill="{theme["secondary"]}" stroke="{bot_frame}" stroke-width="2"/>'
        # Head shell + visor
        f'<rect x="64" y="36" width="92" height="64" rx="8" fill="{bot_shell}" stroke="{bot_frame}" stroke-width="2.6"/>'
        f'<rect x="64" y="88" width="92" height="12" rx="4" fill="{bot_shade}" opacity="0.72"/>'
        f'<rect x="76" y="48" width="68" height="40" rx="5" fill="{visor_bg}" stroke="{bot_frame}" stroke-width="2"/>'
        # Blinking pixel eyes
        '<g class="vc-bot-eyes">'
        f'<rect x="87" y="58" width="14" height="14" rx="2" fill="{eye_col}"/>'
        f'<rect x="119" y="58" width="14" height="14" rx="2" fill="{eye_col}"/>'
        f'<rect x="89" y="60" width="4" height="4" fill="{glint_col}"/>'
        f'<rect x="121" y="60" width="4" height="4" fill="{glint_col}"/>'
        "</g>"
        # Pixel equalizer smile
        f'<rect x="97" y="78" width="6" height="3" fill="{core_col}"/>'
        f'<rect x="107" y="77" width="6" height="4" fill="{core_col}"/>'
        f'<rect x="117" y="78" width="6" height="3" fill="{core_col}"/>'
        # Neck
        f'<rect x="96" y="100" width="28" height="10" fill="{bot_shade}" stroke="{bot_frame}" stroke-width="2"/>'
        # Left arm (resting)
        f'<rect x="44" y="114" width="16" height="36" rx="4" fill="{bot_shade}" stroke="{bot_frame}" stroke-width="2.2"/>'
        f'<rect x="46" y="148" width="12" height="8" rx="2" fill="{theme["secondary"]}" stroke="{bot_frame}" stroke-width="2"/>'
        # Right arm (waves on hover)
        '<g class="vc-bot-arm-r">'
        f'<rect x="160" y="108" width="16" height="36" rx="4" fill="{bot_shade}" stroke="{bot_frame}" stroke-width="2.2"/>'
        f'<rect x="162" y="96" width="12" height="13" rx="3" fill="{core_col}" stroke="{bot_frame}" stroke-width="2"/>'
        "</g>"
        # Torso + solar-panel chest readout
        f'<rect x="62" y="110" width="96" height="54" rx="8" fill="{bot_shell}" stroke="{bot_frame}" stroke-width="2.6"/>'
        f'<rect x="78" y="121" width="64" height="32" rx="4" fill="{visor_bg}" stroke="{bot_frame}" stroke-width="2"/>'
        f'<rect x="86" y="128" width="13" height="12" fill="{theme["secondary"]}"/>'
        f'<rect x="103" y="128" width="13" height="12" fill="{theme["secondary"]}"/>'
        f'<rect x="120" y="128" width="13" height="12" fill="{core_col}"/>'
        f'<rect x="86" y="144" width="47" height="4" rx="1" fill="{core_col}" opacity="0.88"/>'
        # Subtle hovering feet pads
        f'<rect x="78" y="164" width="22" height="6" rx="2" fill="{bot_shade}" stroke="{bot_frame}" stroke-width="2"/>'
        f'<rect x="120" y="164" width="22" height="6" rx="2" fill="{bot_shade}" stroke="{bot_frame}" stroke-width="2"/>'
        "</g></svg>"
    )


def mini_robot_svg(theme: dict[str, Any]) -> str:
    """Compact 22x22 animated pixel robot avatar for bot chat headers."""
    sun_col = theme["accent"]
    panel_col = theme["secondary"]
    frame_col = theme["text"]
    grid_col = theme["card"] if theme["is_light"] else theme["canvas"]
    glint_col = "#FEF3C7" if theme["is_light"] else "#BAE6FD"
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" width="22" height="22" '
        'class="vc-mini-bot-svg" shape-rendering="crispEdges">'
        f'<rect class="vc-mini-beacon" x="9" y="1" width="2" height="3" fill="{sun_col}"/>'
        f'<rect x="8" y="0" width="4" height="2" fill="{sun_col}" class="vc-mini-beacon"/>'
        f'<rect x="3" y="4" width="14" height="11" fill="{frame_col}"/>'
        f'<rect x="1" y="7" width="2" height="5" fill="{panel_col}"/>'
        f'<rect x="17" y="7" width="2" height="5" fill="{panel_col}"/>'
        f'<rect x="4" y="5" width="12" height="9" fill="{grid_col}"/>'
        '<g class="vc-mini-eyes">'
        f'<rect x="5" y="7" width="3" height="3" fill="{panel_col}"/>'
        f'<rect x="12" y="7" width="3" height="3" fill="{panel_col}"/>'
        f'<rect x="5" y="7" width="1" height="1" fill="{glint_col}"/>'
        f'<rect x="12" y="7" width="1" height="1" fill="{glint_col}"/>'
        "</g>"
        f'<rect x="7" y="12" width="6" height="1" fill="{sun_col}"/>'
        f'<rect x="6" y="16" width="8" height="3" fill="{panel_col}"/>'
        "</svg>"
    )


def _quick_icon_svg(kind: str, theme: dict[str, Any]) -> str:
    """Crisp 16x16 pixel icon for Tab 2 quick-question suggestion buttons."""
    acc = theme["accent"]
    sec = theme["secondary"]
    alr = theme["alert"]
    txt = theme["muted"]
    if kind == "forecast":
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" width="16" height="16" shape-rendering="crispEdges">'
            f'<rect x="4" y="2" width="4" height="4" fill="{acc}"/>'
            f'<rect x="5" y="1" width="2" height="6" fill="{acc}"/>'
            f'<rect x="3" y="3" width="6" height="2" fill="{acc}"/>'
            f'<rect x="2" y="11" width="3" height="4" fill="{sec}"/>'
            f'<rect x="6" y="9" width="3" height="6" fill="{sec}"/>'
            f'<rect x="10" y="7" width="3" height="8" fill="{acc}"/>'
            f'<rect x="1" y="15" width="14" height="1" fill="{txt}"/>'
            "</svg>"
        )
    if kind == "fault":
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" width="16" height="16" shape-rendering="crispEdges">'
            f'<rect x="8" y="1" width="4" height="2" fill="{alr}"/>'
            f'<rect x="6" y="3" width="5" height="2" fill="{alr}"/>'
            f'<rect x="4" y="5" width="6" height="2" fill="{alr}"/>'
            f'<rect x="3" y="7" width="10" height="2" fill="{alr}"/>'
            f'<rect x="7" y="9" width="5" height="2" fill="{acc}"/>'
            f'<rect x="6" y="11" width="4" height="2" fill="{acc}"/>'
            f'<rect x="5" y="13" width="3" height="2" fill="{acc}"/>'
            "</svg>"
        )
    if kind == "tab1":
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" width="16" height="16" shape-rendering="crispEdges">'
            f'<rect x="1" y="3" width="14" height="9" fill="{txt}"/>'
            f'<rect x="2" y="4" width="3" height="3" fill="{sec}"/>'
            f'<rect x="6" y="4" width="4" height="3" fill="{sec}"/>'
            f'<rect x="11" y="4" width="3" height="3" fill="{acc}"/>'
            f'<rect x="2" y="8" width="3" height="3" fill="{sec}"/>'
            f'<rect x="6" y="8" width="4" height="3" fill="{acc}"/>'
            f'<rect x="11" y="8" width="3" height="3" fill="{sec}"/>'
            f'<rect x="6" y="12" width="4" height="1" fill="{txt}"/>'
            f'<rect x="4" y="13" width="8" height="2" fill="{txt}"/>'
            "</svg>"
        )
    # heat
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" width="16" height="16" shape-rendering="crispEdges">'
        f'<rect x="6" y="1" width="4" height="1" fill="{txt}"/>'
        f'<rect x="5" y="2" width="1" height="8" fill="{txt}"/>'
        f'<rect x="10" y="2" width="1" height="8" fill="{txt}"/>'
        f'<rect x="7" y="4" width="2" height="7" fill="{alr}"/>'
        f'<rect x="4" y="10" width="8" height="4" fill="{txt}"/>'
        f'<rect x="5" y="9" width="6" height="6" fill="{txt}"/>'
        f'<rect x="5" y="10" width="6" height="4" fill="{alr}"/>'
        f'<rect x="6" y="11" width="2" height="2" fill="{acc}"/>'
        "</svg>"
    )


# ──────────────────────────────────────────────────────────────────────────────
# Dynamic Theme CSS (VoltCast Branding + Solar-Amber Sliders + Animations)
# ──────────────────────────────────────────────────────────────────────────────

def inject_theme_css(
    active_tab: str,
    theme: dict[str, Any],
    emit_ripple: bool,
    ripple_id: int,
    ai_running: bool = False,
    ai_unread: bool = False,
) -> None:
    """Inject typography, VOLTCAST header/footer, amber sliders, nav icons, and animations."""
    render_html(
        '<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
        '<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700'
        '&family=JetBrains+Mono:wght@500;600;700'
        '&family=Outfit:wght@600;700;800'
        '&family=Oxanium:wght@600;700'
        '&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap" rel="stylesheet">'
    )

    ripple_css = ""
    ripple_div = ""
    if emit_ripple:
        rid = str(ripple_id)
        ripple_css = (
            f"@keyframes vcRipple_{rid}{{"
            "0%{clip-path:circle(0% at 28% 45%);opacity:.9}"
            "60%{opacity:.45}"
            "100%{clip-path:circle(155% at 28% 45%);opacity:0}}"
            f"#vc-ripple-{rid}{{position:fixed;inset:0;pointer-events:none;z-index:9999;"
            f"background:{theme['ripple_bg']};"
            f"animation:vcRipple_{rid} .60s cubic-bezier(.22,1,.36,1) forwards}}"
        )
        ripple_div = f'<div id="vc-ripple-{rid}" aria-hidden="true"></div>'

    nav_btn_rules: list[str] = []
    for tab_id, label in NAV_ITEMS:
        is_active = active_tab == tab_id
        icon_markup = logo_svg(theme) if tab_id == "live_forecast" else ai_icon_svg(theme)
        icon_uri = _svg_data_uri(icon_markup)
        border_col = theme["accent"] if is_active else theme["border"]
        bg_col = theme["card"] if is_active else theme["nav_btn_bg"]
        shadow = (
            f"0 2px 0 {theme['shadow']}, 0 0 0 3px {theme['accent_soft']}"
            if is_active
            else f"0 2px 0 {theme['shadow']}"
        )
        nav_btn_rules.append(
            f"""
            .stApp .st-key-nav_btn_{tab_id} button,
            .stApp .st-key-nav_btn_{tab_id} button[kind="secondary"] {{
                width: 44px !important;
                min-width: 44px !important;
                max-width: 44px !important;
                height: 44px !important;
                padding: 0 !important;
                margin: 0 !important;
                border-radius: 8px !important;
                border: 2px solid {border_col} !important;
                background-color: {bg_col} !important;
                background-image: url("{icon_uri}") !important;
                background-repeat: no-repeat !important;
                background-position: center !important;
                background-size: 24px 24px !important;
                box-shadow: {shadow} !important;
                position: relative !important;
                transition: transform .16s cubic-bezier(.22,1,.36,1), border-color .18s ease, box-shadow .18s ease, background-color .18s ease !important;
            }}
            .stApp .st-key-nav_btn_{tab_id} button:hover {{
                border-color: {theme["accent"]} !important;
                background-color: {theme["card"]} !important;
                transform: translateY(-1px) !important;
            }}
            .stApp .st-key-nav_btn_{tab_id} button:disabled,
            .stApp .st-key-nav_btn_{tab_id} button:disabled:hover {{
                opacity: 0.45 !important;
                cursor: not-allowed !important;
                transform: none !important;
                border-color: {theme["border"]} !important;
                box-shadow: none !important;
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
                transition: opacity .15s ease, transform .15s ease;
            }}
            .stApp .st-key-nav_btn_{tab_id} button:hover::after {{
                opacity: 1;
                transform: translateX(-50%) translateY(0);
            }}
            """
        )

    send_uri = _svg_data_uri(send_arrow_svg())
    q_forecast_uri = _svg_data_uri(_quick_icon_svg("forecast", theme))
    q_fault_uri = _svg_data_uri(_quick_icon_svg("fault", theme))
    q_heat_uri = _svg_data_uri(_quick_icon_svg("heat", theme))
    q_tab1_uri = _svg_data_uri(_quick_icon_svg("tab1", theme))
    track_col = "#D4C19C" if theme["is_light"] else "#2D4059"
    chat_scroll_bg = theme["plot_bg"]

    ai_nav_dot_css = ""
    if ai_running or ai_unread:
        dot_color = theme["accent"] if ai_running else theme["secondary"]
        dot_anim = "animation: vcNavDotPulse 1.15s ease-in-out infinite;" if ai_running else ""
        ai_nav_dot_css = f"""
        @keyframes vcNavDotPulse {{
            0%, 100% {{ transform: scale(1); opacity: 0.92; }}
            50% {{ transform: scale(1.28); opacity: 1; }}
        }}
        .stApp .st-key-nav_btn_ai_assistant button::before {{
            content: "";
            position: absolute;
            top: -4px;
            right: -4px;
            width: 10px;
            height: 10px;
            border-radius: 999px;
            background: {dot_color};
            border: 2px solid {theme["nav_bg"]};
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.25);
            z-index: 10;
            pointer-events: none;
            {dot_anim}
        }}
        """

    tooltip_shadow = (
        "0 6px 18px rgba(15, 23, 42, 0.16)"
        if theme["is_light"]
        else "0 8px 22px rgba(0, 0, 0, 0.45)"
    )
    tooltip_css = f"""
    [data-testid="stTooltipContent"],
    [data-baseweb="tooltip"] > div,
    [data-baseweb="tooltip"] [role="tooltip"] {{
        background-color: {theme["card"]} !important;
        color: {theme["text"]} !important;
        border: 1.5px solid {theme["border"]} !important;
        border-radius: 7px !important;
        box-shadow: {tooltip_shadow} !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 0.76rem !important;
        font-weight: 500 !important;
    }}
    [data-testid="stTooltipContent"] *,
    [data-baseweb="tooltip"] > div *,
    [data-baseweb="tooltip"] [role="tooltip"] * {{
        color: {theme["text"]} !important;
        -webkit-text-fill-color: {theme["text"]} !important;
    }}
    """

    css = f"""
    <style>
    header[data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    #MainMenu,
    footer {{
        display: none !important;
        height: 0 !important;
    }}

    html, body, [data-testid="stAppViewContainer"], [data-testid="stAppViewBlockContainer"], .stApp {{
        background-color: {theme["canvas"]} !important;
        color: {theme["text"]} !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        transition: background-color 0.45s ease, color 0.35s ease !important;
    }}
    section[data-testid="stMain"] [data-testid="stMainBlockContainer"],
    [data-testid="stMainBlockContainer"],
    .block-container {{
        padding-top: 1.15rem !important;
        padding-bottom: 1.6rem !important;
        padding-left: 2.0rem !important;
        padding-right: 2.0rem !important;
        max-width: 1280px !important;
        width: 100% !important;
        margin: 0 auto !important;
    }}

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
    [data-testid="stMarkdownContainer"] p {{
        margin-bottom: 0.32rem !important;
    }}
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p {{
        color: {theme["muted"]} !important;
        font-family: 'Inter', sans-serif !important;
    }}
    [data-testid="stMarkdownContainer"] table {{
        width: 100%;
        border-collapse: collapse;
        color: {theme["text"]} !important;
        border: 1px solid {theme["border"]};
        margin: 0.45rem 0;
        font-size: 0.82rem;
    }}
    [data-testid="stMarkdownContainer"] th {{
        background-color: {theme["card_alt"]} !important;
        color: {theme["text"]} !important;
        border: 1px solid {theme["border"]} !important;
        padding: 0.35rem 0.5rem;
    }}
    [data-testid="stMarkdownContainer"] td {{
        color: {theme["text"]} !important;
        border: 1px solid {theme["border"]} !important;
        padding: 0.35rem 0.5rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
    }}
    [data-testid="stMarkdownContainer"] :not(pre) > code,
    [data-testid="stCaptionContainer"] :not(pre) > code {{
        background-color: {theme["card_alt"]} !important;
        color: {theme["accent_text"]} !important;
        border: 1px solid {theme["border"]} !important;
        border-radius: 4px !important;
        padding: 0.05rem 0.30rem !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.82em !important;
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
        font-size: 0.76rem !important;
    }}
    [data-testid="stVerticalBlock"] {{
        gap: 0.82rem !important;
    }}
    [data-testid="stHorizontalBlock"] {{
        gap: 0.85rem !important;
    }}
    .st-key-ctrl_time_card [data-testid="stVerticalBlock"],
    .st-key-ctrl_sun_card [data-testid="stVerticalBlock"],
    .st-key-ctrl_temp_card [data-testid="stVerticalBlock"],
    .st-key-ctrl_noct_card [data-testid="stVerticalBlock"],
    .st-key-cycle_curve_card [data-testid="stVerticalBlock"],
    .st-key-top_nav_bar [data-testid="stVerticalBlock"] {{
        gap: 0.18rem !important;
    }}
    [data-testid="stElementContainer"]:has(iframe[height="0"]) {{
        display: none !important;
        height: 0 !important;
        margin: 0 !important;
    }}

    /* Smooth Tab Morph-In Transition */
    @keyframes tabMorphIn {{
        0% {{ opacity: 0; transform: translateY(6px) scale(0.993); }}
        100% {{ opacity: 1; transform: translateY(0) scale(1); }}
    }}
    .st-key-tab_stage_live_forecast,
    .st-key-tab_stage_ai_assistant {{
        animation: tabMorphIn 0.28s cubic-bezier(0.22, 1, 0.36, 1) both;
    }}

    {ripple_css}

    /* Top VOLTCAST Navigation Bar */
    .st-key-top_nav_bar {{
        background-color: {theme["nav_bg"]} !important;
        border: 2px solid {theme["border"]} !important;
        border-radius: 8px !important;
        padding: 1.05rem 1.4rem !important;
        margin-bottom: 1.05rem !important;
        box-shadow: 0 3px 0 {theme["shadow"]} !important;
        transition: background-color 0.45s ease, border-color 0.35s ease !important;
    }}
    .st-key-top_nav_bar [data-testid="stHorizontalBlock"] {{
        align-items: center !important;
    }}
    .st-key-nav_tabs_row [data-testid="stHorizontalBlock"] {{
        display: flex !important;
        flex-direction: row !important;
        align-items: center !important;
        justify-content: flex-start !important;
        gap: 0.62rem !important;
    }}
    .st-key-nav_tabs_row [data-testid="stColumn"] {{
        width: auto !important;
        flex: 0 0 auto !important;
        min-width: 44px !important;
    }}
    .st-key-nav_tabs_row [data-testid="stButton"] {{
        margin: 0 !important;
        width: 44px !important;
    }}
    .nav-center {{
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        gap: 0.56rem;
        margin: 0 auto;
    }}
    .nav-title {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        gap: 0.62rem;
        font-family: 'Outfit', 'Plus Jakarta Sans', sans-serif;
        font-size: 1.36rem;
        line-height: 1.12;
        text-transform: uppercase;
        white-space: nowrap;
    }}
    .nav-title-accent {{
        font-weight: 800;
        letter-spacing: 0.14em;
        color: {theme["accent_text"]};
    }}
    .nav-title-pipe {{
        color: {theme["border"]};
        font-weight: 400;
        font-size: 1.24rem;
        line-height: 1;
    }}
    .nav-title-main {{
        font-weight: 600;
        letter-spacing: 0.10em;
        color: {theme["text"]};
    }}
    .nav-rule {{
        width: 340px;
        max-width: 100%;
        height: 1.5px;
        background: {theme["border"]};
        border-radius: 2px;
        opacity: 0.92;
    }}
    .nav-members {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        gap: 0.58rem;
        font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: {theme["muted"]};
        line-height: 1.2;
        white-space: nowrap;
    }}
    .nav-pipe {{
        color: {theme["accent_text"]};
        font-weight: 700;
        opacity: 0.85;
    }}
    .nav-right-status {{
        display: flex;
        justify-content: flex-end;
        align-items: center;
        width: 100%;
    }}
    .pixel-status-badge {{
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        padding: 0.28rem 0.68rem;
        border-radius: 5px;
        white-space: nowrap;
        box-shadow: 0 2px 0 {theme["shadow"]};
    }}
    .badge-normal {{
        background: {theme["secondary_soft"]};
        color: {theme["secondary"]};
        border: 1.5px solid {theme["secondary"]};
    }}
    .badge-night {{
        background: {theme["card_alt"]};
        color: {theme["muted"]};
        border: 1.5px solid {theme["border"]};
    }}
    .badge-alert {{
        background: {theme["alert_soft"]};
        color: {theme["alert_text"]};
        border: 1.5px solid {theme["alert"]};
    }}

    /* Tab 1 Layout & Cards */
    .st-key-main_grid [data-testid="stHorizontalBlock"]:first-of-type {{
        align-items: stretch !important;
        gap: 1.15rem !important;
    }}
    .solar-scene-frame {{
        position: relative;
        width: 100%;
        height: 820px;
        min-height: 680px;
        border: 2px solid {theme["border"]};
        border-radius: 8px;
        overflow: hidden;
        background: {theme["card"]};
        box-shadow: 0 3px 0 {theme["shadow"]};
        box-sizing: border-box;
    }}
    .solar-scene-frame svg {{
        position: absolute !important;
        inset: 0 !important;
        width: 100% !important;
        height: 100% !important;
        display: block !important;
    }}
    .st-key-ctrl_kpi1,
    .st-key-ctrl_kpi2,
    .st-key-ctrl_time_card,
    .st-key-ctrl_sun_card,
    .st-key-ctrl_temp_card,
    .st-key-ctrl_noct_card,
    .st-key-cycle_curve_card {{
        background: {theme["card"]} !important;
        border: 2px solid {theme["border"]} !important;
        border-radius: 8px !important;
        padding: 0.80rem 1.05rem !important;
        box-shadow: 0 3px 0 {theme["shadow"]} !important;
        margin: 0 !important;
        box-sizing: border-box !important;
    }}
    .st-key-ctrl_kpi1 {{
        border-color: {theme["accent"]} !important;
        box-shadow: 0 3px 0 {theme["shadow"]}, 0 0 12px {theme["accent_glow"]} !important;
    }}
    .kpi-inner {{
        height: 86px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }}
    .kpi-inner-row {{
        height: 86px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.55rem;
    }}
    .pixel-card-label {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.70rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        color: {theme["muted"]};
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }}
    .kpi-row {{
        display: flex;
        align-items: baseline;
        white-space: nowrap;
    }}
    .kpi-hero-num {{
        font-family: 'Oxanium', sans-serif;
        font-size: 1.98rem;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
        letter-spacing: 0.02em;
        color: {theme["accent_text"]};
        line-height: 1.06;
    }}
    .kpi-num {{
        font-family: 'Oxanium', sans-serif;
        font-size: 1.76rem;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
        letter-spacing: 0.02em;
        color: {theme["text"]};
        line-height: 1.08;
    }}
    .mono-unit {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.88rem;
        font-weight: 600;
        margin-left: 0.30rem;
    }}
    .pixel-kpi-sub {{
        font-family: 'Inter', sans-serif;
        font-size: 0.78rem;
        color: {theme["muted"]};
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }}
    .ctrl-header {{
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin-bottom: 0.08rem;
    }}
    .ctrl-title {{
        font-family: 'Inter', sans-serif;
        font-size: 0.83rem;
        font-weight: 600;
        color: {theme["muted"]};
    }}
    .ctrl-readout {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.86rem;
        font-weight: 600;
        color: {theme["text"]};
        white-space: nowrap;
    }}
    .slider-bounds {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-top: -0.14rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.70rem;
        font-weight: 600;
        color: {theme["muted"]};
        opacity: 0.92;
    }}
    .dim-lock {{
        opacity: 0.42;
        transition: opacity 0.2s ease;
    }}
    .alert-strip {{
        background-color: {theme["alert_soft"]};
        border: 2px solid {theme["alert"]};
        border-radius: 7px;
        padding: 0.55rem 0.85rem;
        font-size: 0.82rem;
        color: {theme["text"]};
        line-height: 1.42;
    }}
    .st-key-fault_banner_slot:not(:has(.alert-strip)) {{
        display: none !important;
        margin: 0 !important;
        padding: 0 !important;
    }}
    .alert-strip-ok {{
        background-color: {theme["secondary_soft"]};
        border-color: {theme["secondary"]};
    }}
    .alert-strip-success {{
        background-color: {"rgba(22, 163, 74, 0.13)" if theme["is_light"] else "rgba(34, 197, 94, 0.16)"};
        border-color: {"#16A34A" if theme["is_light"] else "#22C55E"};
        color: {"#14532D" if theme["is_light"] else "#DCFCE7"};
    }}
    .alert-strip-success code {{
        background-color: {"rgba(22, 163, 74, 0.12)" if theme["is_light"] else "rgba(34, 197, 94, 0.22)"} !important;
        color: {"#14532D" if theme["is_light"] else "#F0FDF4"} !important;
        border: 1px solid {"rgba(22, 163, 74, 0.35)" if theme["is_light"] else "rgba(74, 222, 128, 0.45)"} !important;
        border-radius: 4px !important;
        padding: 0.05rem 0.28rem !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.80em !important;
    }}
    [data-testid="stAlert"] {{
        border-radius: 7px !important;
        border: 1.5px solid {theme["border"]} !important;
    }}
    [data-testid="stAlert"] [data-testid="stMarkdownContainer"],
    [data-testid="stAlert"] [data-testid="stMarkdownContainer"] p {{
        color: inherit !important;
    }}

    /* Solar-Amber Sliders (Streamlit 1.68 React Aria + BaseWeb fallback) */
    [data-testid="stSliderThumbValue"],
    [data-testid="stSlider"] [data-testid="stThumbValue"],
    [data-testid="stSliderTickBar"],
    [data-testid="stTickBar"] {{
        display: none !important;
    }}
    [data-testid="stSlider"] [data-baseweb="slider"] > div > div {{
        height: 7px !important;
        border-radius: 999px !important;
        background-color: {track_col} !important;
    }}
    [data-testid="stSlider"] [data-baseweb="slider"] > div > div > div:first-child {{
        height: 7px !important;
        border-radius: 999px !important;
        background: {theme["accent"]} !important;
    }}
    [data-testid="stSlider"] [role="slider"],
    [data-testid="stSlider"] div[data-rac][style*="left:"] {{
        background: {theme["accent"]} !important;
        background-color: {theme["accent"]} !important;
        border: 2px solid {theme["primary_border"]} !important;
        width: 18px !important;
        height: 18px !important;
        border-radius: 4px !important;
        box-shadow: 0 2px 0 {theme["shadow"]} !important;
    }}
    [data-testid="stSlider"] div[data-rac][data-orientation="horizontal"] > div[data-rac][data-orientation="horizontal"] > div:first-child {{
        height: 7px !important;
        border-radius: 999px !important;
        filter: saturate(1.15);
    }}
    [data-testid="stSlider"]:has(input:disabled),
    [data-testid="stSlider"]:has([aria-disabled="true"]),
    [data-testid="stSlider"]:has([data-disabled="true"]),
    [data-testid="stSlider"]:has([disabled]) {{
        opacity: 0.40 !important;
        filter: grayscale(100%) !important;
        pointer-events: none !important;
    }}
    [data-testid="stSlider"]:has(input:disabled) [role="slider"],
    [data-testid="stSlider"]:has([aria-disabled="true"]) [role="slider"],
    [data-testid="stSlider"]:has([data-disabled="true"]) div[data-rac][style*="left:"],
    [data-testid="stSlider"]:has(input:disabled) div[data-rac][style*="left:"] {{
        background: #94A3B8 !important;
        border-color: #64748B !important;
        box-shadow: none !important;
    }}

    /* Toggle & Checkbox Contrast */
    [data-testid="stCheckbox"] label > div:first-of-type,
    label[data-baseweb="checkbox"] > div:first-of-type {{
        background-color: {track_col} !important;
        border: 1.5px solid {theme["muted"]} !important;
    }}
    [data-testid="stCheckbox"] label:has(input:checked) > div:first-of-type,
    label[data-baseweb="checkbox"]:has(input:checked) > div:first-of-type {{
        background-color: {theme["accent"]} !important;
        border-color: {theme["primary_border"]} !important;
    }}
    [data-testid="stCheckbox"] label > div:first-of-type > div,
    label[data-baseweb="checkbox"] > div:first-of-type > div {{
        background-color: {theme["card"]} !important;
    }}
    [data-testid="stCheckbox"] label,
    [data-testid="stCheckbox"] p {{
        font-size: 0.82rem !important;
        font-weight: 500 !important;
    }}

    /* Expanders & Inputs */
    [data-testid="stExpander"] {{
        background-color: {theme["card"]} !important;
        border: 2px solid {theme["border"]} !important;
        border-radius: 7px !important;
        box-shadow: 0 2px 0 {theme["shadow"]} !important;
        margin: 0 !important;
    }}
    [data-testid="stExpander"] details,
    [data-testid="stExpander"] summary {{
        background-color: {theme["card"]} !important;
        color: {theme["text"]} !important;
        border-radius: 6px !important;
    }}
    [data-testid="stExpander"] summary p {{
        font-family: 'Inter', sans-serif !important;
        font-size: 0.84rem !important;
        font-weight: 600 !important;
        color: {theme["text"]} !important;
    }}
    [data-testid="stExpander"] summary svg,
    [data-testid="stExpander"] summary [data-testid="stIconMaterial"] {{
        color: {theme["text"]} !important;
        fill: {theme["text"]} !important;
    }}
    [data-baseweb="input"],
    [data-baseweb="base-input"],
    [data-baseweb="textarea"] {{
        background-color: {theme["plot_bg"]} !important;
        border-color: {theme["border"]} !important;
        color: {theme["text"]} !important;
        border-radius: 6px !important;
    }}
    input[type="text"],
    input[type="number"],
    textarea {{
        background-color: {theme["plot_bg"]} !important;
        color: {theme["text"]} !important;
        border: 2px solid {theme["border"]} !important;
        border-radius: 6px !important;
        caret-color: {theme["accent"]} !important;
    }}
    input[type="text"]:disabled,
    input[type="number"]:disabled,
    textarea:disabled {{
        background-color: {theme["card_alt"]} !important;
        color: {theme["muted"]} !important;
        -webkit-text-fill-color: {theme["muted"]} !important;
        opacity: 0.90 !important;
        border-color: {theme["border"]} !important;
        cursor: not-allowed !important;
    }}
    [data-testid="stNumberInput"]:has(input:disabled) [data-baseweb="input"],
    [data-testid="stNumberInput"]:has(input:disabled) [data-baseweb="base-input"] {{
        background-color: {theme["card_alt"]} !important;
        opacity: 0.95 !important;
    }}
    [data-testid="stNumberInput"]:has(input:disabled) button {{
        opacity: 0.55 !important;
    }}
    input::placeholder,
    textarea::placeholder {{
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

    /* General Buttons */
    .stButton > button,
    .stDownloadButton > button,
    .stFormSubmitButton > button {{
        border-radius: 6px !important;
        border: 2px solid {theme["border"]} !important;
        box-shadow: 0 2px 0 {theme["shadow"]} !important;
        font-family: 'Inter', sans-serif !important;
        font-weight: 600 !important;
        font-size: 0.82rem !important;
        transition: transform .12s ease, background-color .2s ease, border-color .2s ease !important;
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
    .stButton > button[kind="primary"],
    .stFormSubmitButton > button[kind="primary"],
    .stFormSubmitButton > button {{
        background-color: {theme["primary_btn_bg"]} !important;
        color: {theme["primary_btn_text"]} !important;
        border-color: {theme["primary_border"]} !important;
    }}
    .stButton > button[kind="primary"] p,
    .stFormSubmitButton > button p {{
        color: {theme["primary_btn_text"]} !important;
    }}
    .stButton > button[kind="primary"]:hover,
    .stFormSubmitButton > button:hover {{
        background-color: {theme["primary_btn_hover"]} !important;
        transform: translateY(-1px) !important;
    }}

    /* Tab 2 — Gemini-Inspired Landing -> Expanded Chat UI */
    .st-key-ai_corner_bar,
    .st-key-ai_corner_bar > [data-testid="stVerticalBlock"],
    .st-key-ai_corner_bar [data-testid="stHorizontalBlock"] {{
        display: flex !important;
        flex-direction: row !important;
        justify-content: flex-end !important;
        align-items: center !important;
        width: 100% !important;
        gap: 0.55rem !important;
    }}
    .st-key-ai_corner_bar {{
        padding: 6px 2px 6px 2px !important;
        margin-bottom: 0.35rem !important;
        min-height: 48px !important;
        overflow: visible !important;
    }}
    .st-key-ai_corner_bar [data-testid="stColumn"] {{
        flex: 0 0 auto !important;
        width: auto !important;
        min-width: 0 !important;
    }}
    .st-key-ai_corner_bar > [data-testid="stElementContainer"],
    .st-key-ai_corner_bar .st-key-how_it_works_popover {{
        display: flex !important;
        justify-content: flex-end !important;
        width: auto !important;
        margin-left: auto !important;
    }}
    .st-key-ai_corner_bar [data-testid="stPopover"] {{
        display: inline-flex !important;
        width: auto !important;
        margin-left: auto !important;
    }}
    .stApp .st-key-how_it_works_popover [data-testid="stPopover"] > button,
    .stApp .st-key-how_it_works_popover [data-testid="stPopover"] > div > button,
    .stApp .st-key-how_it_works_popover [data-testid="stPopoverButton"],
    .stApp .st-key-how_it_works_popover button[kind="secondary"],
    .stApp .st-key-new_chat_btn button {{
        height: 36px !important;
        min-height: 36px !important;
        padding: 0 0.96rem !important;
        border-radius: 999px !important;
        border: 1.5px solid {theme["border"]} !important;
        background: {theme["card"]} !important;
        background-color: {theme["card"]} !important;
        color: {theme["text"]} !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 0.80rem !important;
        font-weight: 600 !important;
        box-shadow: 0 2px 0 {theme["shadow"]} !important;
        white-space: nowrap !important;
        width: auto !important;
        transition: border-color 0.16s ease, background-color 0.16s ease, transform 0.14s ease !important;
    }}
    .stApp .st-key-how_it_works_popover [data-testid="stPopover"] > button p,
    .stApp .st-key-how_it_works_popover [data-testid="stPopover"] > button span,
    .stApp .st-key-how_it_works_popover [data-testid="stPopoverButton"] p,
    .stApp .st-key-how_it_works_popover [data-testid="stPopoverButton"] span,
    .stApp .st-key-new_chat_btn button p {{
        color: {theme["text"]} !important;
        font-size: 0.80rem !important;
        font-weight: 600 !important;
        margin: 0 !important;
    }}
    .stApp .st-key-how_it_works_popover [data-testid="stPopover"] > button svg,
    .stApp .st-key-how_it_works_popover [data-testid="stPopoverButton"] svg {{
        color: {theme["muted"]} !important;
        fill: {theme["muted"]} !important;
    }}
    .stApp .st-key-how_it_works_popover [data-testid="stPopover"] > button:hover,
    .stApp .st-key-how_it_works_popover [data-testid="stPopoverButton"]:hover,
    .stApp .st-key-new_chat_btn button:hover {{
        border-color: {theme["accent"]} !important;
        background: {theme["secondary_btn_hover"]} !important;
        background-color: {theme["secondary_btn_hover"]} !important;
        transform: translateY(-1px) !important;
    }}
    .stApp .st-key-new_chat_btn button:disabled,
    .stApp .st-key-new_chat_btn button:disabled:hover {{
        opacity: 0.45 !important;
        cursor: not-allowed !important;
        transform: none !important;
        border-color: {theme["border"]} !important;
        background-color: {theme["card"]} !important;
        box-shadow: none !important;
    }}
    [data-testid="stPopoverBody"],
    [data-baseweb="popover"] > div {{
        background-color: {theme["card"]} !important;
        border: 2px solid {theme["border"]} !important;
        color: {theme["text"]} !important;
        border-radius: 12px !important;
        box-shadow: 0 10px 28px rgba(0, 0, 0, {"0.14" if theme["is_light"] else "0.42"}) !important;
    }}
    [data-testid="stPopoverBody"] {{
        padding: 0.95rem 1.05rem !important;
        min-width: 320px !important;
        max-width: 390px !important;
    }}
    [data-testid="stPopoverBody"] [data-testid="stMarkdownContainer"],
    [data-testid="stPopoverBody"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stPopoverBody"] [data-testid="stMarkdownContainer"] li,
    [data-testid="stPopoverBody"] [data-testid="stMarkdownContainer"] strong {{
        color: {theme["text"]} !important;
        font-size: 0.82rem !important;
        line-height: 1.46 !important;
    }}
    [data-testid="stPopoverBody"] [data-testid="stCaptionContainer"],
    [data-testid="stPopoverBody"] [data-testid="stCaptionContainer"] p {{
        color: {theme["muted"]} !important;
        font-size: 0.76rem !important;
    }}

    /* Animations for Hero & Mini Robot + Landing/Expanded Transitions */
    @keyframes vcBotFloat {{
        0%, 100% {{ transform: translateY(0px); }}
        50% {{ transform: translateY(-5px); }}
    }}
    @keyframes vcBotShadow {{
        0%, 100% {{ transform: scaleX(1); opacity: 0.85; }}
        50% {{ transform: scaleX(0.86); opacity: 0.52; }}
    }}
    @keyframes vcBotBlink {{
        0%, 44%, 49%, 100% {{ transform: scaleY(1); }}
        46.5% {{ transform: scaleY(0.12); }}
    }}
    @keyframes vcAntennaGlow {{
        0%, 100% {{ opacity: 0.78; transform: scale(1); }}
        50% {{ opacity: 1; transform: scale(1.12); }}
    }}
    @keyframes vcBotWave {{
        0%, 100% {{ transform: rotate(0deg); }}
        25% {{ transform: rotate(-18deg); }}
        55% {{ transform: rotate(10deg); }}
        80% {{ transform: rotate(-14deg); }}
    }}
    @keyframes vcLandingIn {{
        0% {{ opacity: 0; transform: translateY(10px); }}
        100% {{ opacity: 1; transform: translateY(0); }}
    }}
    @keyframes vcChatExpand {{
        0% {{ opacity: 0; transform: translateY(12px) scale(0.985); }}
        100% {{ opacity: 1; transform: translateY(0) scale(1); }}
    }}

    /* State A — Centered Landing Stage */
    .st-key-ai_landing_stage {{
        max-width: 760px !important;
        margin: 0 auto !important;
        padding: 1.5rem 0 1.4rem 0 !important;
        animation: vcLandingIn 0.32s cubic-bezier(0.22, 1, 0.36, 1) both;
    }}
    .st-key-ai_landing_stage > [data-testid="stVerticalBlock"] {{
        gap: 1.0rem !important;
    }}
    .vc-hero-section {{
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        padding-top: 0.65rem;
        margin-bottom: 0.35rem;
    }}
    .vc-hero-bot-wrap {{
        position: relative;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        cursor: pointer;
        padding: 0.25rem 0.6rem 0.1rem 0.6rem;
        outline: none;
    }}
    .vc-hero-bot-svg {{
        display: block;
        width: 186px;
        height: 160px;
        overflow: visible;
    }}
    .vc-bot-body {{
        animation: vcBotFloat 3.2s ease-in-out infinite;
    }}
    .vc-bot-shadow {{
        transform-box: fill-box;
        transform-origin: center;
        animation: vcBotShadow 3.2s ease-in-out infinite;
    }}
    .vc-bot-eyes,
    .vc-mini-eyes {{
        transform-box: fill-box;
        transform-origin: center;
        animation: vcBotBlink 4.6s ease-in-out infinite;
    }}
    .vc-bot-beacon,
    .vc-bot-beacon-halo,
    .vc-mini-beacon {{
        transform-box: fill-box;
        transform-origin: center;
        animation: vcAntennaGlow 2.2s ease-in-out infinite;
    }}
    .vc-bot-arm-r {{
        transform-box: fill-box;
        transform-origin: 20% 80%;
        transition: transform 0.2s ease;
    }}
    .vc-hero-bot-wrap:hover .vc-bot-arm-r {{
        animation: vcBotWave 0.85s ease-in-out 2;
    }}
    .vc-bot-bubble {{
        position: absolute;
        left: calc(100% + 6px);
        top: 18px;
        width: 214px;
        background: {theme["card"]};
        color: {theme["text"]};
        border: 2px solid {theme["accent"]};
        border-radius: 10px 10px 10px 2px;
        padding: 0.50rem 0.72rem;
        font-family: 'Inter', sans-serif;
        font-size: 0.76rem;
        font-weight: 600;
        line-height: 1.38;
        text-align: left;
        box-shadow: 0 3px 0 {theme["shadow"]};
        opacity: 0;
        transform: translateX(-6px) translateY(4px);
        pointer-events: none;
        z-index: 20;
        transition: opacity 0.20s ease, transform 0.22s cubic-bezier(0.22, 1, 0.36, 1);
    }}
    .vc-bot-bubble::before {{
        content: "";
        position: absolute;
        left: -7px;
        bottom: 10px;
        width: 10px;
        height: 10px;
        background: {theme["card"]};
        border-left: 2px solid {theme["accent"]};
        border-bottom: 2px solid {theme["accent"]};
        transform: rotate(45deg);
    }}
    .vc-hero-bot-wrap:hover .vc-bot-bubble,
    .vc-hero-bot-wrap:focus-within .vc-bot-bubble {{
        opacity: 1;
        transform: translateX(0) translateY(0);
    }}
    .vc-hero-sub {{
        margin-top: 0.38rem;
        font-family: 'Inter', sans-serif;
        font-size: 0.90rem;
        font-weight: 500;
        color: {theme["muted"]};
        letter-spacing: 0.01em;
    }}
    .vc-hero-sub strong {{
        color: {theme["text"]};
        font-weight: 700;
    }}

    /* Unified Pill/Rounded Chat Input Bar (Shared by State A & State B) */
    .st-key-vc_chat_bar_wrap {{
        background: {theme["card"]} !important;
        border: 2px solid {theme["border"]} !important;
        border-radius: 28px !important;
        padding: 0.32rem 0.42rem 0.32rem 1.05rem !important;
        box-shadow: 0 3px 0 {theme["shadow"]} !important;
        transition: border-color 0.18s ease, box-shadow 0.18s ease !important;
    }}
    .st-key-vc_chat_bar_wrap:focus-within {{
        border-color: {theme["accent"]} !important;
        box-shadow: 0 3px 0 {theme["shadow"]}, 0 0 0 3px {theme["accent_soft"]} !important;
    }}
    .st-key-vc_chat_bar_wrap [data-testid="stForm"] {{
        padding: 0 !important;
        margin: 0 !important;
        border: none !important;
        background: transparent !important;
    }}
    .st-key-vc_chat_bar_wrap [data-testid="stHorizontalBlock"] {{
        display: flex !important;
        flex-direction: row !important;
        align-items: center !important;
        gap: 0.45rem !important;
    }}
    .st-key-vc_chat_bar_wrap [data-testid="stColumn"]:first-of-type {{
        flex: 1 1 auto !important;
        min-width: 0 !important;
    }}
    .st-key-vc_chat_bar_wrap [data-testid="stColumn"]:last-of-type {{
        flex: 0 0 42px !important;
        width: 42px !important;
        min-width: 42px !important;
    }}
    .stApp .st-key-vc_chat_bar_wrap [data-testid="stTextInput"],
    .stApp .st-key-vc_chat_bar_wrap [data-testid="stTextInput"] > div,
    .stApp .st-key-vc_chat_bar_wrap [data-testid="stTextInput"] [data-testid="stTextInputRootElement"],
    .stApp .st-key-vc_chat_bar_wrap [data-testid="stTextInput"] [data-baseweb="input"],
    .stApp .st-key-vc_chat_bar_wrap [data-testid="stTextInput"] [data-baseweb="base-input"],
    .stApp .st-key-vc_chat_bar_wrap [data-testid="stTextInput"] input,
    .stApp .st-key-vc_chat_bar_wrap [data-testid="stTextInput"] input[type="text"],
    .stApp .st-key-vc_chat_bar_wrap .st-key-chat_text_input div {{
        border: none !important;
        background: transparent !important;
        background-color: transparent !important;
        box-shadow: none !important;
        outline: none !important;
    }}
    .stApp .st-key-vc_chat_bar_wrap [data-testid="stTextInput"] input[type="text"] {{
        height: 44px !important;
        padding: 0 0.35rem !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 0.94rem !important;
        color: {theme["text"]} !important;
        -webkit-text-fill-color: {theme["text"]} !important;
        caret-color: {theme["accent"]} !important;
    }}
    .stApp .st-key-vc_chat_bar_wrap [data-testid="stTextInput"] input[type="text"]::placeholder {{
        color: {theme["muted"]} !important;
        -webkit-text-fill-color: {theme["muted"]} !important;
        opacity: 0.85 !important;
    }}
    .st-key-chat_send_btn button {{
        width: 40px !important;
        min-width: 40px !important;
        max-width: 40px !important;
        height: 40px !important;
        padding: 0 !important;
        background-color: {theme["accent"]} !important;
        background-image: url("{send_uri}") !important;
        background-repeat: no-repeat !important;
        background-position: center !important;
        background-size: 19px 19px !important;
        border: 2px solid {theme["primary_border"]} !important;
        border-radius: 999px !important;
        box-shadow: 0 2px 0 {theme["shadow"]} !important;
        position: relative !important;
    }}
    .st-key-chat_send_btn button:hover {{
        background-color: {theme["primary_btn_hover"]} !important;
        transform: translateY(-1px) !important;
    }}
    .st-key-chat_send_btn button > div,
    .st-key-chat_send_btn button p {{
        position: absolute !important;
        width: 1px !important;
        height: 1px !important;
        overflow: hidden !important;
        clip: rect(0, 0, 0, 0) !important;
    }}

    /* State A — Sleek Gemini-Style Quick Questions List */
    .st-key-vc_quick_list {{
        max-width: 680px !important;
        width: 100% !important;
        margin: 0.25rem auto 0 auto !important;
    }}
    .st-key-vc_quick_list > [data-testid="stVerticalBlock"] {{
        gap: 0.30rem !important;
    }}
    .st-key-vc_quick_list button,
    .st-key-vc_quick_list button[kind="secondary"] {{
        display: flex !important;
        justify-content: flex-start !important;
        align-items: center !important;
        text-align: left !important;
        padding: 0.62rem 1.05rem 0.62rem 2.75rem !important;
        border-radius: 12px !important;
        background-color: transparent !important;
        border: 1.5px solid transparent !important;
        box-shadow: none !important;
        background-repeat: no-repeat !important;
        background-position: 0.95rem center !important;
        background-size: 16px 16px !important;
        transition: background-color 0.16s ease, border-color 0.16s ease, transform 0.16s ease !important;
    }}
    .st-key-vc_quick_list button > div,
    .st-key-vc_quick_list button [data-testid="stMarkdownContainer"],
    .st-key-vc_quick_list button p {{
        width: auto !important;
        flex: 0 1 auto !important;
        justify-content: flex-start !important;
        text-align: left !important;
        color: {theme["muted"]} !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 0.89rem !important;
        font-weight: 500 !important;
        margin: 0 !important;
    }}
    .st-key-vc_quick_list button:hover {{
        background-color: {theme["card"]} !important;
        border-color: {theme["border"]} !important;
        box-shadow: 0 2px 0 {theme["shadow"]} !important;
        transform: translateX(3px) !important;
    }}
    .st-key-vc_quick_list button:hover p {{
        color: {theme["text"]} !important;
    }}
    .st-key-vc_quick_list button:disabled,
    .st-key-vc_quick_list button:disabled:hover {{
        opacity: 0.45 !important;
        cursor: not-allowed !important;
        transform: none !important;
        box-shadow: none !important;
    }}
    .st-key-quick_q_live_6_hr_forecast button {{
        background-image: url("{q_forecast_uri}") !important;
    }}
    .st-key-quick_q_diagnose_inverter_fault button {{
        background-image: url("{q_fault_uri}") !important;
    }}
    .st-key-quick_q_high_heat_impact button {{
        background-image: url("{q_heat_uri}") !important;
    }}
    .st-key-quick_q_analyze_my_tab_1_scenario button {{
        background-image: url("{q_tab1_uri}") !important;
    }}

    /* State B — Centered Expanded Chat Column */
    .st-key-ai_chat_expanded {{
        max-width: 860px !important;
        margin: 0 auto !important;
        animation: vcChatExpand 0.34s cubic-bezier(0.22, 1, 0.36, 1) both;
    }}
    .st-key-ai_chat_expanded > [data-testid="stVerticalBlock"] {{
        gap: 0.65rem !important;
    }}
    .st-key-chat_scroll_box {{
        background-color: {chat_scroll_bg} !important;
        border: 2px solid {theme["border"]} !important;
        border-radius: 14px !important;
        padding: 1.05rem 1.15rem !important;
        margin: 0 !important;
        box-shadow: 0 3px 0 {theme["shadow"]} !important;
    }}
    .st-key-chat_scroll_box > div,
    .st-key-chat_scroll_box [data-testid="stVerticalBlock"] {{
        gap: 16px !important;
    }}
    .st-key-chat_scroll_box [data-testid="stElementContainer"] {{
        margin: 0 !important;
        padding: 0 !important;
    }}
    .st-key-chat_scroll_box [data-testid="stMarkdownContainer"] {{
        margin: 0 !important;
        padding: 0 !important;
    }}
    .ai-msg-row {{
        display: flex;
        align-items: flex-end;
        gap: 0.62rem;
        width: 100%;
        margin: 0 !important;
        padding: 2px 0 !important;
        position: relative;
    }}
    .ai-msg-user {{
        justify-content: flex-end;
    }}
    .ai-av {{
        width: 30px;
        height: 30px;
        border-radius: 8px;
        border: 1.5px solid {theme["border"]};
        background: {theme["nav_btn_bg"]};
        box-shadow: 0 2px 0 {theme["shadow"]};
        display: inline-flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }}
    .ai-av-user {{
        border-color: {theme["accent"]};
        background: {theme["accent_soft"]};
    }}
    .ai-bubble-usr {{
        background: {theme["accent_soft"]};
        border: 2px solid {theme["accent"]};
        border-radius: 14px 14px 3px 14px;
        padding: 0.65rem 0.95rem;
        max-width: 78%;
        font-family: 'Inter', sans-serif;
        font-size: 0.88rem;
        line-height: 1.48;
        color: {theme["text"]};
        box-shadow: 0 2px 0 {theme["shadow"]};
        overflow-wrap: anywhere;
    }}
    [class*="st-key-bot_msg_"] {{
        background: {theme["card"]} !important;
        border: 2px solid {theme["border"]} !important;
        border-radius: 14px 14px 14px 3px !important;
        padding: 0.82rem 1.05rem !important;
        box-shadow: 0 2px 0 {theme["shadow"]} !important;
        width: 100% !important;
        overflow-wrap: anywhere !important;
        box-sizing: border-box !important;
    }}
    [class*="st-key-bot_msg_"] [data-testid="stVerticalBlock"] {{
        gap: 0.48rem !important;
    }}
    [class*="st-key-bot_msg_"] h2,
    [class*="st-key-bot_msg_"] h3 {{
        font-size: 0.97rem !important;
        font-weight: 700 !important;
        margin: 0.45rem 0 0.22rem 0 !important;
    }}
    [class*="st-key-bot_msg_"] p,
    [class*="st-key-bot_msg_"] li {{
        font-size: 0.86rem !important;
        line-height: 1.52 !important;
    }}
    .bot-msg-head {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.6rem;
        flex-wrap: wrap;
        margin-bottom: 0.16rem;
    }}
    .bot-head-left {{
        display: inline-flex;
        align-items: center;
        gap: 0.50rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        font-weight: 700;
        color: {theme["accent_text"]};
    }}
    .bot-mode-pill {{
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.69rem;
        font-weight: 600;
        color: {theme["muted"]};
        background: {theme["plot_bg"]};
        border: 1px solid {theme["border"]};
        border-radius: 999px;
        padding: 0.14rem 0.56rem;
        white-space: nowrap;
    }}
    .ai-typing-box {{
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        background: {theme["card"]};
        border: 2px solid {theme["border"]};
        border-radius: 12px 12px 12px 3px;
        padding: 0.62rem 0.95rem;
        font-size: 0.83rem;
        color: {theme["muted"]};
        box-shadow: 0 2px 0 {theme["shadow"]};
    }}
    @keyframes vcPulseDot {{
        from {{ opacity: 0.28; transform: translateY(0); }}
        to {{ opacity: 1; transform: translateY(-3px); }}
    }}
    .t-dot {{
        width: 7px;
        height: 7px;
        border-radius: 2px;
        background: {theme["secondary"]};
        display: inline-block;
        animation: vcPulseDot 0.55s ease-in-out infinite alternate;
    }}
    .t-dot.d2 {{ animation-delay: 0.18s; }}
    .t-dot.d3 {{ animation-delay: 0.36s; }}
    .source-row {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.7rem;
        background-color: {theme["plot_bg"]};
        border: 1.5px solid {theme["border"]};
        border-radius: 7px;
        padding: 0.44rem 0.74rem;
        margin-bottom: 0.35rem;
        font-size: 0.80rem;
    }}
    .source-title {{
        font-family: 'Inter', sans-serif;
        font-weight: 600;
        color: {theme["text"]};
    }}
    .source-sec {{
        font-family: 'Inter', sans-serif;
        color: {theme["muted"]};
        font-size: 0.75rem;
    }}
    .source-score {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
        color: {theme["secondary"]};
        white-space: nowrap;
    }}

    /* Footer */
    .page-footer {{
        margin-top: 1.15rem;
        padding: 0.72rem 1.25rem;
        background: {theme["nav_bg"]};
        border: 2px solid {theme["border"]};
        border-radius: 8px;
        box-shadow: 0 3px 0 {theme["shadow"]};
        text-align: center;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.76rem;
        font-weight: 600;
        color: {theme["muted"]};
        letter-spacing: 0.03em;
    }}

    @media (max-width: 820px) {{
        .nav-title {{ font-size: 1.05rem; flex-wrap: wrap; }}
        .nav-members {{ font-size: 0.65rem; flex-wrap: wrap; }}
        .solar-scene-frame {{ height: 480px; min-height: 460px; }}
    }}

    /* Nav button rules placed last so active accent overrides general buttons */
    {"".join(nav_btn_rules)}
    {ai_nav_dot_css}
    {tooltip_css}
    </style>
    """
    render_html(css + ripple_div)


# ──────────────────────────────────────────────────────────────────────────────
# Session State & Callbacks
# ──────────────────────────────────────────────────────────────────────────────

def init_app_state() -> None:
    """Initialize persistent navigation, non-widget Tab 1 values, theme ripple, and Tab 2 chat state."""
    valid_tabs = {tab_id for tab_id, _ in NAV_ITEMS}
    if st.session_state.get("active_tab") not in valid_tabs:
        st.session_state["active_tab"] = "live_forecast"
    if "last_rendered_tab" not in st.session_state:
        st.session_state["last_rendered_tab"] = None

    for k, default_val in PERSISTED_TAB1_DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = default_val

    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = []
    if "active_agent_job" not in st.session_state:
        st.session_state["active_agent_job"] = None
    if "ai_unread_reply" not in st.session_state:
        st.session_state["ai_unread_reply"] = False
    if "agent_handshake" not in st.session_state:
        st.session_state["agent_handshake"] = None
    if "prev_theme" not in st.session_state:
        st.session_state["prev_theme"] = None
    if "theme_ripple_id" not in st.session_state:
        st.session_state["theme_ripple_id"] = 0


def set_active_tab(tab_id: str) -> None:
    """Switch active top navigation tab seamlessly even while an AI query runs in background."""
    st.session_state["active_tab"] = tab_id
    if tab_id == "ai_assistant":
        st.session_state["ai_unread_reply"] = False


def start_agent_job(
    query: str,
    trace_slug: str,
    tab1_context: dict[str, Any],
) -> None:
    """Append the user message and launch MCP + RAG execution on the cached background pool."""
    if st.session_state.get("active_agent_job") is not None:
        return
    q_clean = str(query).strip()
    if not q_clean:
        return
    st.session_state["chat_messages"].append({"role": "user", "content": q_clean})
    st.session_state["ai_unread_reply"] = False
    future = get_agent_executor().submit(
        _run_agent_background_job,
        q_clean,
        str(trace_slug),
        dict(tab1_context),
    )
    st.session_state["active_agent_job"] = {
        "future": future,
        "query": q_clean,
        "trace_slug": str(trace_slug),
    }


def collect_completed_agent_job() -> bool:
    """Harvest a finished background AI job if done; return True when newly collected."""
    job = st.session_state.get("active_agent_job")
    if not isinstance(job, dict):
        return False
    future = job.get("future")
    if future is None or not future.done():
        return False
    try:
        trace_result = future.result()
        st.session_state["chat_messages"].append(
            {
                "role": "assistant",
                "content": trace_result.get("final_answer", "_No answer returned._"),
                "trace": trace_result,
            }
        )
        if trace_result.get("mcp_tools_discovered"):
            st.session_state["agent_handshake"] = {
                "status": "connected",
                "protocol": trace_result.get("mcp_protocol", "stdio"),
                "handshake_ms": trace_result.get("total_latency_ms", 0.0),
                "tools": trace_result.get("mcp_tools_discovered", []),
                "model_metadata": trace_result.get("mcp_model_metadata", {}),
            }
    except Exception as exc:
        st.session_state["chat_messages"].append(
            {
                "role": "assistant",
                "content": f"Sorry, I couldn't complete that request: `{exc}`",
                "trace": None,
            }
        )
    finally:
        st.session_state["active_agent_job"] = None
        if st.session_state.get("active_tab") != "ai_assistant":
            st.session_state["ai_unread_reply"] = True
    return True


def on_time_change() -> None:
    """Persist Time of Day and apply realistic clear-sky sunlight cap."""
    new_time = str(st.session_state["wf_time"])
    st.session_state["saved_time_str"] = new_time
    frac_hr = parse_time_to_fractional_hour(new_time)
    max_sun = solar_clear_sky_limit(frac_hr)
    if max_sun <= 0.0:
        new_irrad = 0.0
    else:
        ratio = float(st.session_state.get("saved_sky_ratio", 0.74))
        new_irrad = round(min(max_sun, max(0.0, max_sun * ratio)), 2)
    st.session_state["saved_irrad"] = new_irrad
    st.session_state["wf_irrad"] = new_irrad


def on_irrad_change() -> None:
    """Clamp sunlight irradiance to clear-sky cap and persist value + sky clarity ratio."""
    time_str = str(st.session_state.get("saved_time_str", "12:30"))
    frac_hr = parse_time_to_fractional_hour(time_str)
    max_sun = solar_clear_sky_limit(frac_hr)
    if max_sun > 0.0:
        clamped = round(min(max_sun, max(0.0, float(st.session_state["wf_irrad"]))), 2)
        st.session_state["saved_irrad"] = clamped
        st.session_state["saved_sky_ratio"] = min(1.0, max(0.0, clamped / max_sun))
        st.session_state["wf_irrad"] = clamped
    else:
        st.session_state["saved_irrad"] = 0.0
        st.session_state["wf_irrad"] = 0.0


def on_amb_change() -> None:
    """Persist Ambient Air Temperature."""
    st.session_state["saved_air_temp"] = float(st.session_state["wf_amb"])


def on_noct_change() -> None:
    """Persist NOCT auto panel temperature toggle."""
    st.session_state["saved_noct_auto"] = bool(st.session_state["wf_noct"])


def on_mod_change() -> None:
    """Persist Manual Panel Temperature."""
    st.session_state["saved_manual_panel_temp"] = float(st.session_state["wf_mod"])


def on_fault_toggle_change() -> None:
    """Persist inverter fault comparison toggle."""
    st.session_state["saved_fault_check"] = bool(st.session_state["wf_actual_enabled"])


def on_actual_kw_change() -> None:
    """Persist actual observed plant kW input."""
    st.session_state["saved_actual_kw"] = float(st.session_state["wf_actual_kw"])


def compute_live_operating_state(predictor: SolarPowerPredictor) -> dict[str, Any]:
    """Compute live SolarBrain PyTorch forecast from persistent non-widget Tab 1 state."""
    time_str = str(st.session_state.get("saved_time_str", "12:30"))
    if time_str not in TIME_SLOTS:
        time_str = "12:30"
        st.session_state["saved_time_str"] = time_str
    frac_hour = parse_time_to_fractional_hour(time_str)
    active_slot_idx = TIME_SLOTS.index(time_str)

    max_sun_cap = solar_clear_sky_limit(frac_hour)
    is_night_hour = max_sun_cap <= 0.0

    # Clamp sunlight from persistent state so switching tabs never resets daytime values
    if is_night_hour:
        irrad = 0.0
        st.session_state["saved_irrad"] = 0.0
    else:
        raw_irrad = float(st.session_state.get("saved_irrad", 0.92))
        if raw_irrad > max_sun_cap:
            irrad = max_sun_cap
        elif raw_irrad < 0.0:
            irrad = 0.0
        else:
            irrad = round(raw_irrad, 2)
        st.session_state["saved_irrad"] = irrad
        st.session_state["saved_sky_ratio"] = min(1.0, max(0.0, irrad / max_sun_cap))

    sky_clarity = float(st.session_state.get("saved_sky_ratio", 0.74))
    amb_temp = float(st.session_state.get("saved_air_temp", 31.0))
    use_noct = bool(st.session_state.get("saved_noct_auto", True))
    effective_mod_temp = (
        float(estimate_module_temperature(amb_temp, irrad, noct_c=45.0))
        if use_noct
        else float(st.session_state.get("saved_manual_panel_temp", 59.8))
    )
    if use_noct:
        st.session_state["saved_manual_panel_temp"] = min(
            75.0, max(15.0, round(effective_mod_temp * 2.0) / 2.0)
        )

    actual_enabled = bool(st.session_state.get("saved_fault_check", False))
    saved_actual_kw = float(st.session_state.get("saved_actual_kw", 16200.0))
    observed_actual_kw = saved_actual_kw if actual_enabled else None

    # Real PyTorch SolarBrain inference (zero mock/hardcoded outputs)
    predicted_kw = predictor.predict_single(
        irradiation=irrad,
        ambient_temperature=amb_temp,
        module_temperature=effective_mod_temp,
        fractional_hour=frac_hour,
        apply_guard=True,
    )
    pct_capacity = (predicted_kw / PEAK_PLANT_CAPACITY_KW) * 100.0
    is_night = is_night_hour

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
    elif irrad > 1e-4 and (amb_temp >= 35.0 or effective_mod_temp >= 60.0):
        theme_key = "heat"
    else:
        theme_key = "day"

    # Compute 96-slot 24-hour curve using SolarBrain batch inference
    # (keeps realistic daytime bell curve visible even when Time of Day is at night)
    eff_clarity = 0.0 if (not is_night_hour and irrad <= 1e-4) else sky_clarity
    curve_rows: list[tuple[float, float, float, float, float]] = []
    for idx in range(96):
        hr = idx * 0.25
        slot_cap = solar_clear_sky_limit(hr)
        if slot_cap > 0.0 and eff_clarity > 0.0:
            s_irr = slot_cap * eff_clarity
            sun_shape = math.sin(math.pi * (hr - 6.0) / 12.5)
            s_amb = amb_temp - 3.0 + 4.0 * sun_shape
            s_mod = (
                float(estimate_module_temperature(s_amb, s_irr, noct_c=45.0))
                if use_noct
                else effective_mod_temp
            )
        else:
            s_irr = 0.0
            s_amb = amb_temp - 3.0
            s_mod = s_amb
        h_sin, h_cos = compute_cyclical_time(hr)
        curve_rows.append((s_irr, s_amb, s_mod, float(h_sin), float(h_cos)))

    curve_arr = np.asarray(curve_rows, dtype=np.float64)
    curve_kw = predictor.predict_array(curve_arr, apply_guard=True).tolist()

    return {
        "time_str": time_str,
        "frac_hour": frac_hour,
        "active_slot_idx": active_slot_idx,
        "max_sun_cap": max_sun_cap,
        "is_night_hour": is_night_hour,
        "irrad": irrad,
        "amb_temp": amb_temp,
        "use_noct": use_noct,
        "effective_mod_temp": effective_mod_temp,
        "actual_enabled": actual_enabled,
        "observed_actual_kw": observed_actual_kw,
        "predicted_kw": predicted_kw,
        "pct_capacity": pct_capacity,
        "curve_kw": curve_kw,
        "is_night": is_night,
        "alert_info": alert_info,
        "is_fault": is_fault,
        "theme_key": theme_key,
    }


# ──────────────────────────────────────────────────────────────────────────────
# UI Renderers
# ──────────────────────────────────────────────────────────────────────────────

def render_top_navigation(theme: dict[str, Any]) -> None:
    """VOLTCAST top navigation bar: always-enabled pixel tab icons, brand center, status pill."""
    with st.container(key="top_nav_bar"):
        nav_left, nav_center, nav_right = st.columns(
            [1.0, 2.5, 1.0], gap="small", vertical_alignment="center"
        )
        with nav_left:
            with st.container(key="nav_tabs_row"):
                c1, c2 = st.columns(2, gap="small")
                for col, (tab_id, label) in zip((c1, c2), NAV_ITEMS):
                    with col:
                        st.button(
                            label,
                            key=f"nav_btn_{tab_id}",
                            on_click=set_active_tab,
                            args=(tab_id,),
                        )
        with nav_center:
            render_html(
                """
                <div class="nav-center">
                    <div class="nav-title">
                        <span class="nav-title-accent">VOLTCAST</span>
                        <span class="nav-title-pipe">|</span>
                        <span class="nav-title-main">SOLAR PV POWER FORECASTER</span>
                    </div>
                    <div class="nav-rule"></div>
                    <div class="nav-members">
                        <span>BOEY ZHONG HAN</span>
                        <span class="nav-pipe">|</span>
                        <span>KOK KAR LEONG</span>
                        <span class="nav-pipe">|</span>
                        <span>LOO JIA JUN</span>
                    </div>
                </div>
                """
            )
        with nav_right:
            render_html(
                f'<div class="nav-right-status">'
                f'<span class="pixel-status-badge {theme["status_cls"]}">'
                f'{html.escape(theme["status_label"])}</span></div>'
            )


def render_tab1_live_forecast(live: dict[str, Any], theme: dict[str, Any]) -> None:
    """Render Tab 1: slider-only Live Forecast with dynamic sky SVG & collapsed Fault Checker."""
    # Hydrate widget keys strictly from persistent non-widget session state before rendering
    st.session_state["wf_time"] = str(st.session_state.get("saved_time_str", "12:30"))
    st.session_state["wf_irrad"] = float(st.session_state.get("saved_irrad", 0.92))
    st.session_state["wf_amb"] = float(st.session_state.get("saved_air_temp", 31.0))
    st.session_state["wf_noct"] = bool(st.session_state.get("saved_noct_auto", True))
    st.session_state["wf_mod"] = float(st.session_state.get("saved_manual_panel_temp", 59.8))
    st.session_state["wf_actual_enabled"] = bool(st.session_state.get("saved_fault_check", False))
    st.session_state["wf_actual_kw"] = float(st.session_state.get("saved_actual_kw", 16200.0))

    time_str = live["time_str"]
    active_slot_idx = live["active_slot_idx"]
    max_sun_cap = live["max_sun_cap"]
    is_night_hour = live["is_night_hour"]
    irrad = live["irrad"]
    amb_temp = live["amb_temp"]
    use_noct = live["use_noct"]
    mod_temp = live["effective_mod_temp"]
    observed_actual_kw = live["observed_actual_kw"]
    predicted_kw = live["predicted_kw"]
    pct_capacity = live["pct_capacity"]
    curve_kw = live["curve_kw"]
    is_night = live["is_night"]
    alert_info = live["alert_info"]
    is_fault = live["is_fault"]

    with st.container(key="main_grid"):
        left_col, right_col = st.columns((1.0, 1.0), gap="medium")

        with left_col:
            with st.container(key="tab1_scene_wrap"):
                scene_svg = build_solar_scene_svg(
                    predicted_kw=predicted_kw,
                    irrad=irrad,
                    amb_temp=amb_temp,
                    mod_temp=mod_temp,
                    time_str=time_str,
                    is_night=is_night,
                    is_fault=is_fault,
                    theme=theme,
                )
                render_html(f'<div class="solar-scene-frame" data-vc-scene="1">{scene_svg}</div>')

        with right_col:
            # Top row: 2 KPI Cards
            kpi1, kpi2 = st.columns(2, gap="small")
            with kpi1:
                zero_cap_lbl = (
                    "0.0% capacity (Night Standby)"
                    if is_night
                    else "0.0% capacity (Heavy Overcast)"
                )
                cap_note = (
                    f"{pct_capacity:.1f}% of {PEAK_PLANT_CAPACITY_KW / 1000.0:.2f} MW capacity"
                    if predicted_kw > 0.0
                    else zero_cap_lbl
                )
                with st.container(key="ctrl_kpi1"):
                    render_html(
                        f'<div class="kpi-inner">'
                        f'<div class="pixel-card-label">Predicted Power Generated</div>'
                        f'<div class="kpi-row"><span class="kpi-hero-num">{predicted_kw:,.1f}</span>'
                        f'<span class="mono-unit" style="color:{theme["accent_text"]};">kW</span></div>'
                        f'<div class="pixel-kpi-sub">{html.escape(cap_note)}</div></div>'
                    )
            with kpi2:
                thermo = thermometer_svg(mod_temp, theme, is_alert=is_fault)
                temp_delta = max(0.0, mod_temp - amb_temp)
                temp_sub = (
                    f"+{temp_delta:.1f} °C above air temp"
                    if temp_delta > 0.05
                    else f"Ambient equilibrium ({amb_temp:.1f} °C)"
                )
                with st.container(key="ctrl_kpi2"):
                    render_html(
                        f"""
                        <div class="kpi-inner-row">
                            <div style="display:flex; flex-direction:column; justify-content:space-between; height:100%; min-width:0;">
                                <div class="pixel-card-label">Panel Temperature</div>
                                <div class="kpi-row">
                                    <span class="kpi-num">{mod_temp:.1f}</span>
                                    <span class="mono-unit" style="color:{theme['muted']};">&deg;C</span>
                                </div>
                                <div class="pixel-kpi-sub">{html.escape(temp_sub)}</div>
                            </div>
                            {thermo}
                        </div>
                        """
                    )

            # Always mount banner slot so toggling fault check never shifts sibling keys
            # (keeps the "Check for Inverter Faults" expander stably open across reruns)
            with st.container(key="fault_banner_slot"):
                if alert_info["status"] == "maintenance_alert":
                    render_html(
                        f"""
                        <div class="alert-strip">
                            <b style="color:{theme['alert_text']};">Inverter Fault Alert ({alert_info['deficit_pct']:.1f}% drop):</b>
                            Actual output (<b>{observed_actual_kw:,.0f} kW</b>) is &gt;15% below expected
                            (<b>{predicted_kw:,.0f} kW</b>) — ~<b>{alert_info['lost_capacity_kw']:,.0f} kW</b> lost
                            (est. <b>{alert_info['estimated_offline_inverters']}/22</b> inverters affected).
                        </div>
                        """
                    )
                elif alert_info["status"] == "healthy":
                    render_html(
                        f"""
                        <div class="alert-strip alert-strip-ok">
                            <b style="color:{theme['secondary']};">Inverter Check Passed:</b>
                            Actual output (<b>{observed_actual_kw:,.0f} kW</b>) is within normal range of expected
                            (<b>{predicted_kw:,.0f} kW</b>; {alert_info['deficit_pct']:.1f}% difference).
                        </div>
                        """
                    )

            # Time of Day slider card
            with st.container(key="ctrl_time_card"):
                render_html(
                    f'<div class="ctrl-header"><span class="ctrl-title">Time of Day</span>'
                    f'<span class="ctrl-readout">{time_str}</span></div>'
                )
                st.select_slider(
                    "Time of Day",
                    options=TIME_SLOTS,
                    key="wf_time",
                    on_change=on_time_change,
                    label_visibility="collapsed",
                )
                render_html('<div class="slider-bounds"><span>00:00</span><span>23:45</span></div>')

            # Time-capped Sunlight Irradiance & Ambient Air Temperature cards
            c_sun, c_temp = st.columns(2, gap="small")
            with c_sun:
                sun_dim = " dim-lock" if is_night_hour else ""
                s_max = float(max_sun_cap) if not is_night_hour else 1.25
                b_lbl = (
                    f"Max {max_sun_cap:.2f} kW/m²"
                    if not is_night_hour
                    else "Night Locked (0.00)"
                )
                with st.container(key="ctrl_sun_card"):
                    render_html(
                        f'<div class="ctrl-header{sun_dim}"><span class="ctrl-title">Sunlight Irradiance</span>'
                        f'<span class="ctrl-readout">{irrad:.2f} kW/m²</span></div>'
                    )
                    st.slider(
                        "Sunlight Irradiance",
                        min_value=0.00,
                        max_value=s_max,
                        step=0.01,
                        key="wf_irrad",
                        disabled=is_night_hour,
                        on_change=on_irrad_change,
                        label_visibility="collapsed",
                    )
                    render_html(
                        f'<div class="slider-bounds{sun_dim}"><span>0.00 kW/m²</span>'
                        f'<span>{html.escape(b_lbl)}</span></div>'
                    )
            with c_temp:
                with st.container(key="ctrl_temp_card"):
                    render_html(
                        f'<div class="ctrl-header"><span class="ctrl-title">Ambient Air Temperature</span>'
                        f'<span class="ctrl-readout">{amb_temp:.1f} °C</span></div>'
                    )
                    st.slider(
                        "Ambient Air Temperature",
                        min_value=15.0,
                        max_value=45.0,
                        step=0.5,
                        key="wf_amb",
                        on_change=on_amb_change,
                        label_visibility="collapsed",
                    )
                    render_html('<div class="slider-bounds"><span>15.0 °C</span><span>45.0 °C</span></div>')

            # Combined NOCT Toggle + Manual Panel Temperature card
            with st.container(key="ctrl_noct_card"):
                st.toggle(
                    "Auto-calculate panel temperature from sunlight and air temperature (NOCT physics)",
                    key="wf_noct",
                    on_change=on_noct_change,
                )
                dim_cls = " dim-lock" if use_noct else ""
                panel_slider_val = (
                    mod_temp if use_noct else float(st.session_state["saved_manual_panel_temp"])
                )
                render_html(
                    f'<div class="ctrl-header{dim_cls}" style="margin-top:0.20rem;">'
                    f'<span class="ctrl-title">Manual Panel Temperature</span>'
                    f'<span class="ctrl-readout">{panel_slider_val:.1f} °C</span></div>'
                )
                st.slider(
                    "Manual Panel Temperature",
                    min_value=15.0,
                    max_value=75.0,
                    step=0.5,
                    key="wf_mod",
                    on_change=on_mod_change,
                    disabled=use_noct,
                    label_visibility="collapsed",
                )
                render_html(
                    f'<div class="slider-bounds{dim_cls}"><span>15.0 °C</span><span>75.0 °C</span></div>'
                )

            # Collapsed Fault Checker right above the 24-hour curve
            with st.expander("Check for Inverter Faults", expanded=False):
                st.toggle(
                    "Compare with actual observed output",
                    key="wf_actual_enabled",
                    on_change=on_fault_toggle_change,
                    help="Triggers a Fault Alert when daytime actual power drops more than 15% below expected output.",
                )
                st.number_input(
                    "Actual Observed Power (kW)",
                    min_value=0.0,
                    max_value=35000.0,
                    step=100.0,
                    format="%.1f",
                    key="wf_actual_kw",
                    on_change=on_actual_kw_change,
                    disabled=not bool(st.session_state["saved_fault_check"]),
                )

            # 24-Hour Power Generation Curve card
            with st.container(key="cycle_curve_card"):
                render_html(
                    '<div class="ctrl-header" style="margin-bottom:0.35rem;">'
                    '<span class="pixel-card-label">24-Hour Power Generation Curve</span>'
                    f'<span class="ctrl-readout" style="font-size:0.78rem; color:{theme["muted"]};">'
                    f'Selected: {time_str} ({predicted_kw:,.1f} kW)</span></div>'
                    + build_cycle_curve_svg(
                        curve_kw=curve_kw,
                        active_idx=active_slot_idx,
                        time_str=time_str,
                        active_kw=predicted_kw,
                        irrad=irrad,
                        theme=theme,
                        is_night=is_night,
                        observed_actual_kw=observed_actual_kw,
                        is_fault=is_fault,
                    )
                )

    # Subtle desktop height lock so left solar farm card aligns cleanly with right column
    # Only touches Tab 1 scene frame; clears any stray inline height on Tab 2 robot card.
    components.html(
        """<script>
        (function(){
            const d = window.parent.document;
            function sync(){
                const r = d.querySelector('.ai-scene-card');
                if(r && r.style.height){ r.style.height = ''; }
                const s = d.querySelector('.solar-scene-frame[data-vc-scene="1"]');
                const c = d.querySelector('.st-key-cycle_curve_card');
                const k = d.querySelector('.st-key-ctrl_kpi1');
                if(s && c && k && window.parent.innerWidth > 820){
                    const h = Math.round(c.getBoundingClientRect().bottom - k.getBoundingClientRect().top);
                    if(h > 420 && Math.abs(s.offsetHeight - h) > 2){
                        s.style.height = h + 'px';
                    }
                }
            }
            sync(); setTimeout(sync, 80); setTimeout(sync, 260);
            if(!window.parent.__vcSceneSync){
                window.parent.addEventListener('resize', sync);
                window.parent.__vcSceneSync = true;
            }
        })();
        </script>""",
        height=0,
    )


def _render_bot_message_trace_drawers(
    msg_idx: int,
    trace: dict[str, Any],
    theme: dict[str, Any],
) -> None:
    """Render compact collapsed Sources Used & MCP Tool Steps drawers beneath a bot reply."""
    rag_sources = trace.get("rag_sources", []) or []
    with st.expander(f"Sources Used ({len(rag_sources)})", expanded=False):
        if not rag_sources:
            st.caption("No knowledge-base sources were retrieved for this reply.")
        else:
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
            render_html("".join(rows_html))

    steps_list = trace.get("steps", []) or []
    with st.expander(f"MCP Tool Steps & Trace ({len(steps_list)})", expanded=False):
        if trace.get("fallback_reason"):
            st.caption(f"Planner note: {trace['fallback_reason']}")
        meta = trace.get("mcp_model_metadata", {}) or {}
        if meta:
            st.caption(
                f"Verified model metadata: `{meta.get('model_name', 'SolarBrain')}` "
                f"({meta.get('architecture', '5 -> 16 -> 16 -> 1')}, "
                f"Test RMSE `{meta.get('test_metrics', {}).get('rmse_kw', 0.0):.2f} kW`, "
                f"Test R² `{meta.get('test_metrics', {}).get('r2', 0.0):.4f}`)"
            )
        trace_json_bytes = json.dumps(trace, indent=2, ensure_ascii=False).encode("utf-8")
        st.download_button(
            label="Download Trace JSON",
            data=trace_json_bytes,
            file_name=f"voltcast_trace_{msg_idx}_{trace.get('mode', 'run')}.json",
            mime="application/json",
            key=f"dl_trace_{msg_idx}",
        )
        for st_item in steps_list:
            step_no = st_item.get("step", "?")
            t_name = st_item.get("tool_name", "unknown")
            lat_ms = st_item.get("latency_ms", 0.0)
            st.markdown(f"**Step {step_no:02d} — `{t_name}`** ({lat_ms:.1f} ms)")
            a_col, o_col = st.columns([1.0, 1.5], gap="small")
            with a_col:
                st.caption("Inputs")
                st.code(json.dumps(st_item.get("arguments", {}), indent=2), language="json")
            with o_col:
                st.caption("Output")
                st.code(
                    json.dumps(st_item.get("output", {}), indent=2, ensure_ascii=False),
                    language="json",
                )


def _render_chat_input_bar(placeholder: str, disabled: bool = False) -> str | None:
    """Render the unified rounded pill chat input bar + circular amber send button."""
    with st.container(key="vc_chat_bar_wrap"):
        with st.form("chat_input_form", clear_on_submit=True, border=False):
            in_col, send_col = st.columns([0.92, 0.08], gap="small")
            with in_col:
                typed_prompt = st.text_input(
                    "Message VoltCast AI",
                    key="chat_text_input",
                    placeholder=placeholder,
                    disabled=disabled,
                    label_visibility="collapsed",
                )
            with send_col:
                send_clicked = st.form_submit_button(
                    "Send",
                    type="primary",
                    key="chat_send_btn",
                    disabled=disabled,
                )
    if (not disabled) and send_clicked and (typed_prompt or "").strip():
        return typed_prompt.strip()
    return None


def _render_how_it_works_popover(has_gemini_key: bool) -> None:
    """Render the compact corner 'How it works' popover with MCP + RAG explanation & handshake probe."""
    with st.container(key="how_it_works_popover"):
        with st.popover("How it works", width="content"):
            model_chain_desc = (
                f"`{PRIMARY_GEMINI_MODEL}` -> `{FALLBACK_GEMINI_MODEL}` -> Verified Tool Planner"
                if has_gemini_key
                else "Verified Tool Planner (0 Gemini API quota)"
            )
            st.markdown(
                f"""
                **VoltCast AI — MCP + ChromaDB RAG**

                - **Live Tool Server (MCP):** Connects over stdio to 5 real tools (KL live weather, NOCT panel temp, PyTorch `SolarBrain` predictor, inverter fault checker, and guide search).
                - **Local Guides (RAG):** Searches 3 local solar engineering guides in ChromaDB so replies include verified citations.
                - **Active Mode:** {model_chain_desc}.
                """
            )
            if st.button(
                "Verify MCP Handshake",
                key="agent_probe_btn",
                type="secondary",
                width="stretch",
            ):
                with st.spinner("Testing live MCP tool server..."):
                    try:
                        st.session_state["agent_handshake"] = probe_mcp_server_sync()
                    except Exception as exc:
                        st.error(f"Connection test failed: {exc}")

            handshake = st.session_state.get("agent_handshake")
            if handshake is not None:
                tools_list = handshake.get("tools", [])
                meta = handshake.get("model_metadata", {})
                ms_val = float(handshake.get("handshake_ms", 0.0))
                m_name = html.escape(str(meta.get("model_name", "SolarBrain")))
                render_html(
                    f'<div class="alert-strip alert-strip-success" style="margin-top:0.25rem;">'
                    f'Connected ({ms_val:.0f} ms) &middot; {len(tools_list)} tools &middot; '
                    f"<code>{m_name}</code></div>"
                )
                st.caption("Tools: " + ", ".join(f"`{t}`" for t in tools_list))


@st.fragment(run_every=0.6)
def _poll_active_agent_job() -> None:
    """Lightweight Tab 2 poller that reruns the app the instant the background thread finishes."""
    if collect_completed_agent_job():
        st.rerun(scope="app")


def render_tab2_ai_assistant(
    live: dict[str, Any],
    theme: dict[str, Any],
    theme_key: str,
    ai_running: bool = False,
) -> None:
    """Render Tab 2: Gemini-inspired Landing (State A) -> Expanded Chat (State B) powered by MCP + RAG."""
    load_dotenv(ROOT_DIR / ".env", override=False)
    has_gemini_key = bool(os.getenv("GEMINI_API_KEY", "").strip())
    if not has_gemini_key:
        try:
            has_gemini_key = bool(str(st.secrets.get("GEMINI_API_KEY", "")).strip())
        except Exception:
            has_gemini_key = False

    # Silent live Tab 1 bridge copied as plain Python values for the background worker
    tab1_context: dict[str, Any] = {
        "time_hhmm": str(live["time_str"]),
        "irradiation": round(float(live["irrad"]), 3),
        "ambient_temp": round(float(live["amb_temp"]), 1),
        "module_temp": round(float(live["effective_mod_temp"]), 1),
        "predicted_kw": round(float(live["predicted_kw"]), 1),
        "status": str(theme["status_label"]),
        "observed_actual_kw": (
            round(float(live["observed_actual_kw"]), 1)
            if live.get("observed_actual_kw") is not None
            else None
        ),
    }

    has_chat = any(m.get("role") == "user" for m in st.session_state["chat_messages"])

    # ── Top-Right Utility Row: optional 'New Chat' + 'How it works' popover ──
    with st.container(key="ai_corner_bar"):
        if has_chat:
            c_new, c_how = st.columns(2, gap="small")
            with c_new:
                if st.button(
                    "New Chat",
                    key="new_chat_btn",
                    type="secondary",
                    disabled=ai_running,
                ):
                    st.session_state["chat_messages"] = []
                    st.session_state["ai_unread_reply"] = False
                    st.rerun()
            with c_how:
                _render_how_it_works_popover(has_gemini_key)
        else:
            _render_how_it_works_popover(has_gemini_key)

    placeholder_txt = (
        "Ask VoltCast AI about solar forecasts for any city, inverter faults, or panel heat..."
    )

    # ── State A: Centered Landing View (Before First User Message) ──
    if not has_chat:
        with st.container(key="ai_landing_stage"):
            hero_svg = build_hero_robot_svg(theme, theme_key)
            render_html(
                f"""
                <div class="vc-hero-section">
                    <div class="vc-hero-bot-wrap" tabindex="0">
                        {hero_svg}
                        <div class="vc-bot-bubble">Ask me about any city's forecast, faults, or panel heat!</div>
                    </div>
                    <div class="vc-hero-sub">
                        <strong>VoltCast AI</strong> &middot; Powered by SolarBrain + Local Engineering Guides
                    </div>
                </div>
                """
            )

            typed_msg = _render_chat_input_bar(placeholder_txt, disabled=ai_running)
            if typed_msg is not None:
                start_agent_job(typed_msg, "chat_question", tab1_context)
                st.rerun()

            with st.container(key="vc_quick_list"):
                for q_label, btn_key, q_slug, q_text in QUICK_QUESTIONS:
                    if st.button(
                        q_label,
                        key=btn_key,
                        type="secondary",
                        width="stretch",
                        disabled=ai_running,
                    ):
                        start_agent_job(q_text, q_slug, tab1_context)
                        st.rerun()
        return

    # ── State B: Centered Expanded Chat View (After First Message Is Sent) ──
    with st.container(key="ai_chat_expanded"):
        chat_box = st.container(height=540, key="chat_scroll_box")

        follow_up = _render_chat_input_bar(placeholder_txt, disabled=ai_running)
        if follow_up is not None:
            start_agent_job(follow_up, "chat_question", tab1_context)
            st.rerun()

        bot_avatar_html = f'<div class="ai-av">{mini_robot_svg(theme)}</div>'
        usr_avatar_html = f'<div class="ai-av ai-av-user">{user_icon_svg(theme)}</div>'
        scroll_token = f"{len(st.session_state['chat_messages'])}_{1 if ai_running else 0}"

        with chat_box:
            for idx, msg in enumerate(st.session_state["chat_messages"]):
                if msg.get("role") == "user":
                    user_html = html.escape(str(msg.get("content", ""))).replace("\n", "<br>")
                    render_html(
                        f'<div class="ai-msg-row ai-msg-user">'
                        f'<div class="ai-bubble-usr">{user_html}</div>'
                        f"{usr_avatar_html}</div>"
                    )
                else:
                    trace = msg.get("trace")
                    is_guardrail = False
                    if trace is not None:
                        step_cnt = int(trace.get("step_count", 0))
                        rag_list = trace.get("rag_sources", []) or []
                        is_guardrail = (
                            trace.get("mode") == "scope_guardrail"
                            or (step_cnt == 0 and not rag_list)
                        )
                        if is_guardrail:
                            meta_txt = "Domain Guardrail · Solar & Energy Only"
                        else:
                            checks_lbl = "1 check" if step_cnt == 1 else f"{step_cnt} checks"
                            mode_label = (
                                f"Live AI ({trace.get('model_used')})"
                                if trace.get("mode") == "gemini_agent"
                                else "Verified Tool Planner"
                            )
                            meta_txt = (
                                f"{mode_label} · {checks_lbl} · "
                                f"{trace.get('total_latency_ms', 0.0) / 1000.0:.2f}s"
                            )
                    else:
                        meta_txt = "VoltCast AI"
                    with st.container(key=f"bot_msg_{idx}"):
                        render_html(
                            f'<div class="bot-msg-head">'
                            f'<span class="bot-head-left">{bot_avatar_html} VOLTCAST AI</span>'
                            f'<span class="bot-mode-pill">{html.escape(meta_txt)}</span>'
                            f"</div>"
                        )
                        st.markdown(
                            format_answer_for_display(str(msg.get("content", "")))
                        )
                        if trace is not None and not is_guardrail:
                            _render_bot_message_trace_drawers(idx, trace, theme)

            if ai_running:
                render_html(
                    f'<div class="ai-msg-row">{bot_avatar_html}'
                    '<div class="ai-typing-box">'
                    '<span class="t-dot"></span>'
                    '<span class="t-dot d2"></span>'
                    '<span class="t-dot d3"></span>'
                    "<span>Running MCP tools &amp; SolarBrain...</span>"
                    "</div></div>"
                )

            # Bottom anchor for smooth auto-scroll inside the chat container
            render_html('<div id="voltcast-chat-end" style="height:1px;width:100%;"></div>')

        # Lightweight smooth auto-scroll trigger (keyed via token comment so it runs per new msg/state)
        components.html(
            f"""<script>
            /* vc_scroll_token: {scroll_token} */
            (function(){{
                const d = window.parent.document;
                function scrollDown(){{
                    const box = d.querySelector('.st-key-chat_scroll_box');
                    const anchor = d.getElementById('voltcast-chat-end');
                    if (box) {{
                        const scroller = box.scrollHeight > box.clientHeight
                            ? box
                            : box.querySelector('[data-testid="stVerticalBlock"]');
                        if (scroller && scroller.scrollHeight > scroller.clientHeight) {{
                            scroller.scrollTo({{ top: scroller.scrollHeight, behavior: 'smooth' }});
                        }} else if (anchor) {{
                            anchor.scrollIntoView({{ behavior: 'smooth', block: 'end', inline: 'nearest' }});
                        }}
                    }} else if (anchor) {{
                        anchor.scrollIntoView({{ behavior: 'smooth', block: 'end', inline: 'nearest' }});
                    }}
                }}
                setTimeout(scrollDown, 60);
                setTimeout(scrollDown, 220);
            }})();
            </script>""",
            height=0,
        )

        # Mount fragment poller ONLY on Tab 2 while a background query is running
        if ai_running:
            _poll_active_agent_job()


def main() -> None:
    init_app_state()
    collect_completed_agent_job()

    active_tab = str(st.session_state["active_tab"])
    if active_tab == "ai_assistant":
        st.session_state["ai_unread_reply"] = False

    last_rendered_tab = st.session_state.get("last_rendered_tab")
    tab_just_switched = (last_rendered_tab is not None) and (active_tab != last_rendered_tab)

    ai_running = st.session_state.get("active_agent_job") is not None
    ai_unread = bool(st.session_state.get("ai_unread_reply", False))

    predictor = get_cached_predictor()
    live = compute_live_operating_state(predictor)
    theme_key = str(live["theme_key"])
    theme = THEMES[theme_key]

    emit_ripple = False
    if st.session_state["prev_theme"] is not None and st.session_state["prev_theme"] != theme_key:
        st.session_state["theme_ripple_id"] = int(st.session_state["theme_ripple_id"]) + 1
        emit_ripple = True
    st.session_state["prev_theme"] = theme_key

    inject_theme_css(
        active_tab=active_tab,
        theme=theme,
        emit_ripple=emit_ripple,
        ripple_id=int(st.session_state["theme_ripple_id"]),
        ai_running=ai_running,
        ai_unread=ai_unread,
    )

    render_top_navigation(theme)

    # Single-slot tab workspace isolation: clears stale DOM nodes when switching tabs
    workspace_slot = st.empty()
    if tab_just_switched:
        workspace_slot.empty()
    st.session_state["last_rendered_tab"] = active_tab

    with workspace_slot.container():
        with st.container(key=f"tab_stage_{active_tab}"):
            if active_tab == "live_forecast":
                render_tab1_live_forecast(live=live, theme=theme)
            else:
                render_tab2_ai_assistant(
                    live=live,
                    theme=theme,
                    theme_key=theme_key,
                    ai_running=ai_running,
                )

    render_html(
        '<div class="page-footer">'
        "SMJE 3203 Artificial Intelligence (MJIIT, UTM &middot; Sem I 2026/2027)"
        "</div>"
    )


if __name__ == "__main__":
    main()
