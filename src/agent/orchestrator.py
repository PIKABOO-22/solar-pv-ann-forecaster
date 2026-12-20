"""
Multi-Step Tool-Using Agent & Genuine MCP Client Orchestrator for SolarBrain.

Architecture (SMJE 3203 Category 2 Agentic AI Bonus):
  1. Spawns `src/mcp_server/solar_mcp_server.py` over stdio transport using `sys.executable`
     and connects via official `mcp.client.stdio` + `ClientSession`.
  2. Performs live MCP discovery (`session.list_tools()` and `session.read_resource("solar://model/metadata")`).
  3. Runs a bounded multi-step tool-calling loop (`max_steps = 6`) using `google-genai`
     (primary `gemini-4-hydrogen`, automatic fallback `gemini-3.8-flash`), translating
     discovered MCP tools into native Gemini FunctionDeclarations.
  4. Provides a Deterministic Safe-Fallback Planner (`mode: "deterministic_mcp_fallback"`)
     when `GEMINI_API_KEY` is absent or the API encounters quota/network errors—executing
     the EXACT same real MCP Client -> MCP Server stdio tool calls and ChromaDB RAG queries.
  5. Records a complete auditable trace object per run and persists verified traces to
     `docs/agent_traces/`.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types as genai_types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT_DIR = Path(__file__).resolve().parents[2]
MCP_SERVER_SCRIPT = ROOT_DIR / "src" / "mcp_server" / "solar_mcp_server.py"
DEFAULT_TRACES_DIR = ROOT_DIR / "docs" / "agent_traces"

PRIMARY_GEMINI_MODEL = "gemini-4-hydrogen"
FALLBACK_GEMINI_MODEL = "gemini-3.8-flash"
GEMINI_MODEL_CHAIN = [PRIMARY_GEMINI_MODEL, FALLBACK_GEMINI_MODEL]


def _build_gemini_config(
    sys_prompt: str,
    gemini_tools: list[genai_types.Tool] | None = None,
    use_thinking: bool = True,
) -> genai_types.GenerateContentConfig:
    """Build GenerateContentConfig, optionally including ThinkingConfig when supported."""
    kwargs: dict[str, Any] = {
        "system_instruction": sys_prompt,
        "temperature": 0.2,
    }
    if gemini_tools is not None:
        kwargs["tools"] = gemini_tools
        kwargs["automatic_function_calling"] = genai_types.AutomaticFunctionCallingConfig(
            disable=True
        )
    if use_thinking:
        kwargs["thinking_config"] = genai_types.ThinkingConfig(
            thinking_level=genai_types.ThinkingLevel.LOW
        )
    return genai_types.GenerateContentConfig(**kwargs)


def _is_thinking_config_error(exc: Exception) -> bool:
    """Detect invalid-argument errors caused by models that do not support thinking_level."""
    msg = str(exc).lower()
    return "thinking" in msg and ("not supported" in msg or "invalid" in msg or "400" in msg)


def _summarize_model_error(model_name: str, exc: Exception) -> str:
    """Create a short, readable error summary for fallback diagnostics."""
    msg = " ".join(str(exc).split())
    if len(msg) > 140:
        msg = msg[:137] + "..."
    return f"{model_name}: {msg}"

def _get_gemini_api_key() -> str:
    """Resolve GEMINI_API_KEY from environment/.env or Streamlit Cloud secrets safely."""
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        import streamlit as st

        return str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except Exception:
        return ""


SYSTEM_INSTRUCTION = """You are SolarBrain Agentic Advisor, an expert solar photovoltaic engineering assistant for Group 4 (SMJE 3203 Artificial Intelligence, MJIIT UTM).

You are connected via genuine Model Context Protocol (MCP) to live tools and our genuinely trained PyTorch SolarBrain ANN (`models/solar_ann_best.pt`, `5->16->16->1`, Test R² 0.9966, RMSE 481.45 kW).

Operational Rules:
1. NEVER fabricate weather numbers, module temperatures, PV power predictions, deficit percentages, or tariff rates. ALWAYS invoke the relevant MCP tools to compute them.
2. Execute tools in proper engineering sequence:
   - Live forecast queries: call `fetch_weather_forecast`, then `estimate_module_temp` and `predict_pv_power` for key forecast hours (you may call tools in parallel for multiple hours), then `search_solar_knowledge_base` for Malaysia Solar ATAP / dispatch guidance.
   - Inverter dropout / underperformance queries: call `predict_pv_power` (using `estimate_module_temp` first if module temperature is not given), then `check_inverter_health`, then `search_solar_knowledge_base` for O&M troubleshooting and LOTO procedures.
   - Thermal derating / physics comparison queries: call `predict_pv_power` at each temperature point to compare, and call `search_solar_knowledge_base` for c-Si temperature coefficient & NOCT physics.
3. ALWAYS cite retrieved engineering references inline using exact bracketed filenames, e.g. `[01_pv_inverter_om_troubleshooting.md]`, `[02_thermal_derating_noct_physics.md]`, `[03_malaysia_solar_atap_nem_dispatch.md]`.
4. Keep your final response concise, quantitative, well-structured (short headings / bullet points / compact table where helpful), and strictly grounded in tool outputs. Do not use emojis.
"""


def _parse_mcp_tool_result(result: Any) -> dict[str, Any]:
    """Extract a clean Python dict from an MCP CallToolResult across mcp 1.x and 2.x."""
    structured = getattr(result, "structuredContent", None)
    if isinstance(structured, dict) and structured:
        return structured

    content = getattr(result, "content", None) or []
    texts: list[str] = []
    for block in content:
        text = getattr(block, "text", None)
        if text is not None:
            texts.append(str(text))

    joined = "\n".join(texts).strip()
    if not joined:
        return {"raw_result": str(result)}

    try:
        parsed = json.loads(joined)
        if isinstance(parsed, dict):
            return parsed
        return {"result": parsed}
    except json.JSONDecodeError:
        return {"text": joined}


def _parse_mcp_resource_json(res: Any) -> dict[str, Any]:
    """Extract JSON dict from an MCP ReadResourceResult."""
    contents = getattr(res, "contents", None) or []
    for item in contents:
        text = getattr(item, "text", None)
        if text:
            try:
                parsed = json.loads(str(text))
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                return {"raw_text": str(text)}
    return {}


def _build_gemini_tools_from_mcp(mcp_tools: list[Any]) -> list[genai_types.Tool]:
    """Convert dynamically discovered MCP Tool schemas into native google-genai Tool declarations."""
    declarations: list[genai_types.FunctionDeclaration] = []
    for tool in mcp_tools:
        raw_schema = getattr(tool, "inputSchema", None) or {
            "type": "object",
            "properties": {},
        }
        declarations.append(
            genai_types.FunctionDeclaration(
                name=str(tool.name),
                description=str(getattr(tool, "description", "") or ""),
                parameters_json_schema=raw_schema,
            )
        )
    return [genai_types.Tool(function_declarations=declarations)]


async def _invoke_mcp_tool_traced(
    session: ClientSession,
    tool_name: str,
    arguments: dict[str, Any],
    steps: list[dict[str, Any]],
    rag_sources: list[dict[str, Any]],
) -> dict[str, Any]:
    """Execute one real MCP tool call over stdio and record latency, args, output, and RAG citations."""
    t0 = time.perf_counter()
    raw_res = await session.call_tool(tool_name, arguments=arguments)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    output = _parse_mcp_tool_result(raw_res)

    steps.append(
        {
            "step": len(steps) + 1,
            "tool_name": tool_name,
            "arguments": arguments,
            "output": output,
            "latency_ms": latency_ms,
        }
    )

    if tool_name == "search_solar_knowledge_base":
        for hit in output.get("results", []):
            if isinstance(hit, dict):
                rag_sources.append(
                    {
                        "source_file": str(hit.get("source_file", "")),
                        "section": str(hit.get("section", "")),
                        "score": float(hit.get("score", 0.0)),
                        "excerpt": str(hit.get("excerpt", "")),
                    }
                )

    return output


def _deduplicate_rag_sources(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep unique (source_file, section) entries preserving highest similarity score."""
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for src in sources:
        key = (src.get("source_file", ""), src.get("section", ""))
        if key not in best or src.get("score", 0.0) > best[key].get("score", 0.0):
            best[key] = src
    return sorted(best.values(), key=lambda x: x.get("score", 0.0), reverse=True)


async def _run_gemini_agent_loop(
    session: ClientSession,
    query: str,
    mcp_tools: list[Any],
    model_metadata: dict[str, Any],
    api_key: str,
    max_steps: int,
    steps: list[dict[str, Any]],
    rag_sources: list[dict[str, Any]],
) -> tuple[str, str]:
    """
    Run the native google-genai multi-step tool-calling loop over the active MCP session.
    Tries PRIMARY_GEMINI_MODEL first, then FALLBACK_GEMINI_MODEL on failure.
    Returns (model_used, final_answer). Raises RuntimeError if all models fail.
    """
    # Bound per-request HTTP timeout (15s) and disable long SDK retry backoff so
    # primary -> fallback model failover stays snappy during live Streamlit demos.
    client = genai.Client(
        api_key=api_key,
        http_options=genai_types.HttpOptions(
            timeout=15_000,
            retry_options=genai_types.HttpRetryOptions(attempts=1),
        ),
    )
    gemini_tools = _build_gemini_tools_from_mcp(mcp_tools)
    metadata_context = json.dumps(model_metadata, separators=(",", ":"))
    sys_prompt = (
        f"{SYSTEM_INSTRUCTION}\n\n"
        f"Verified MCP Resource `solar://model/metadata`: {metadata_context}"
    )

    model_errors: list[str] = []

    for model_name in GEMINI_MODEL_CHAIN:
        attempt_steps_start = len(steps)
        attempt_rag_start = len(rag_sources)
        use_thinking = True
        try:
            contents: list[Any] = [
                genai_types.Content(
                    role="user",
                    parts=[genai_types.Part.from_text(text=query)],
                )
            ]

            final_text = ""
            for _turn in range(max_steps):
                config = _build_gemini_config(
                    sys_prompt=sys_prompt,
                    gemini_tools=gemini_tools,
                    use_thinking=use_thinking,
                )
                try:
                    response = await asyncio.to_thread(
                        client.models.generate_content,
                        model=model_name,
                        contents=contents,
                        config=config,
                    )
                except Exception as turn_exc:
                    if use_thinking and _is_thinking_config_error(turn_exc):
                        use_thinking = False
                        config = _build_gemini_config(
                            sys_prompt=sys_prompt,
                            gemini_tools=gemini_tools,
                            use_thinking=False,
                        )
                        response = await asyncio.to_thread(
                            client.models.generate_content,
                            model=model_name,
                            contents=contents,
                            config=config,
                        )
                    else:
                        raise

                candidate_content = (
                    response.candidates[0].content
                    if getattr(response, "candidates", None)
                    else None
                )
                if candidate_content is not None:
                    contents.append(candidate_content)

                func_calls = getattr(response, "function_calls", None) or []
                if not func_calls:
                    final_text = (getattr(response, "text", None) or "").strip()
                    break

                response_parts: list[genai_types.Part] = []
                for fc in func_calls:
                    fc_name = str(fc.name)
                    fc_args = dict(fc.args) if getattr(fc, "args", None) else {}
                    tool_out = await _invoke_mcp_tool_traced(
                        session=session,
                        tool_name=fc_name,
                        arguments=fc_args,
                        steps=steps,
                        rag_sources=rag_sources,
                    )
                    fr_kwargs: dict[str, Any] = {
                        "name": fc_name,
                        "response": tool_out,
                    }
                    fc_id = getattr(fc, "id", None)
                    if fc_id:
                        fr_kwargs["id"] = fc_id
                    response_parts.append(
                        genai_types.Part.from_function_response(**fr_kwargs)
                    )

                contents.append(
                    genai_types.Content(role="user", parts=response_parts)
                )
            else:
                # Reached max_steps while model kept requesting tools; request final grounded synthesis
                contents.append(
                    genai_types.Content(
                        role="user",
                        parts=[
                            genai_types.Part.from_text(
                                text=(
                                    "You have reached the maximum tool-call budget. "
                                    "Synthesize your final concise engineering answer now using "
                                    "only the tool results already collected, with explicit [source_file] citations."
                                )
                            )
                        ],
                    )
                )
                wrap_resp = await asyncio.to_thread(
                    client.models.generate_content,
                    model=model_name,
                    contents=contents,
                    config=_build_gemini_config(
                        sys_prompt=sys_prompt,
                        gemini_tools=None,
                        use_thinking=use_thinking,
                    ),
                )
                final_text = (getattr(wrap_resp, "text", None) or "").strip()

            if final_text:
                return model_name, final_text
            raise RuntimeError(f"Model '{model_name}' returned an empty response.")

        except Exception as exc:
            model_errors.append(_summarize_model_error(model_name, exc))
            # Roll back partial steps from a failed model attempt before trying fallback model
            del steps[attempt_steps_start:]
            del rag_sources[attempt_rag_start:]
            continue

    raise RuntimeError(
        "All Gemini models failed (" + " -> ".join(model_errors) + ")"
    )


def _extract_first_float(pattern: str, text: str, default: float) -> float:
    m = re.search(pattern, text, flags=re.IGNORECASE)
    if not m:
        return default
    return float(m.group(1).replace(",", ""))


async def _run_deterministic_mcp_fallback(
    session: ClientSession,
    query: str,
    steps: list[dict[str, Any]],
    rag_sources: list[dict[str, Any]],
) -> str:
    """
    Deterministic Safe-Fallback Planner: executes the EXACT same real MCP Client -> MCP Server
    stdio tool calls and ChromaDB RAG retrieval in engineering sequence so the live demo
    remains 100% functional even without Gemini quota or internet access.
    """
    q_lower = query.lower()

    # Intent 1: Inverter Dropout / Health Check Diagnosis
    if any(
        kw in q_lower
        for kw in ("dropout", "health", "produced", "observed", "actual", "o&m", "fault", "offline")
    ):
        time_match = re.search(r"\b(\d{1,2}:\d{2})\b", query)
        time_hhmm = time_match.group(1) if time_match else "13:30"
        irrad = _extract_first_float(
            r"(\d+(?:\.\d+)?)\s*(?:kw/m|kw/m2|kw/m²)", query, default=0.87
        )
        amb = _extract_first_float(
            r"(\d+(?:\.\d+)?)\s*°?\s*c\s*ambient", query, default=31.0
        )
        mod_match = re.search(
            r"(\d+(?:\.\d+)?)\s*°?\s*c\s*module", query, flags=re.IGNORECASE
        )
        if mod_match:
            mod = float(mod_match.group(1))
        else:
            noct_out = await _invoke_mcp_tool_traced(
                session,
                "estimate_module_temp",
                {"ambient_temp_c": amb, "irradiation_kw_m2": irrad, "noct": 45.0},
                steps,
                rag_sources,
            )
            mod = float(noct_out["module_temp_c"])

        observed_kw = _extract_first_float(
            r"(?:produced|observed|actual|only|output(?:\s+of)?)\D{0,18}?(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*kw\b",
            query,
            default=1900.0,
        )

        pred_out = await _invoke_mcp_tool_traced(
            session,
            "predict_pv_power",
            {
                "irradiation_kw_m2": irrad,
                "ambient_temp_c": amb,
                "module_temp_c": mod,
                "time_hhmm": time_hhmm,
            },
            steps,
            rag_sources,
        )
        health_out = await _invoke_mcp_tool_traced(
            session,
            "check_inverter_health",
            {
                "predicted_kw": pred_out["predicted_ac_power_kw"],
                "observed_kw": observed_kw,
                "irradiation_kw_m2": irrad,
            },
            steps,
            rag_sources,
        )
        rag_out = await _invoke_mcp_tool_traced(
            session,
            "search_solar_knowledge_base",
            {
                "query": "inverter dropout >15% deficit DC combiner fuses string inspection LOTO troubleshooting",
                "top_k": 3,
            },
            steps,
            rag_sources,
        )

        cited_files = sorted(
            {h["source_file"] for h in rag_out.get("results", []) if h.get("source_file")}
        )
        cite_str = " ".join(f"[{f}]" for f in cited_files) or "[01_pv_inverter_om_troubleshooting.md]"

        status_line = (
            f"MAINTENANCE ALERT — {health_out['deficit_pct']:.2f}% deficit "
            f"(exceeds 15.0% digital-twin threshold; ~{health_out['estimated_offline_inverters']}/22 inverters potentially offline/derated)"
            if health_out["alert"]
            else f"NOMINAL — {health_out['deficit_pct']:.2f}% deficit (within 15.0% healthy operating envelope)"
        )

        return (
            f"### Inverter Health Assessment ({time_hhmm})\n"
            f"- **Operating Conditions:** `G = {irrad:.2f} kW/m²`, `T_amb = {amb:.1f} °C`, `T_mod = {mod:.1f} °C`.\n"
            f"- **SolarBrain ANN Expected Healthy Output:** **{pred_out['predicted_ac_power_kw']:,.2f} kW** "
            f"(`{pred_out['pct_peak_capacity']:.1f}%` of `29,150 kW` reference peak; guard: `{pred_out['nighttime_guard_status']}`).\n"
            f"- **Observed Actual Output:** **{observed_kw:,.2f} kW** -> **Lost Capacity: {health_out['lost_capacity_kw']:,.2f} kW**.\n"
            f"- **Digital-Twin Diagnosis:** **{status_line}** {cite_str}.\n\n"
            f"### Prioritized O&M Troubleshooting Checklist {cite_str}\n"
            f"1. **Verify SCADA & Reference Sensor:** Confirm pyranometer/reference-cell integrity and inspect per-inverter `SOURCE_KEY` fault registers (GFDI, grid over-voltage/frequency trips, over-temperature derating, MPPT stall) `[01_pv_inverter_om_troubleshooting.md]`.\n"
            f"2. **Inspect AC Switchgear & Feeder Breakers:** For a severe plant-wide drop (`{health_out['deficit_pct']:.1f}%`), immediately check main AC MCCBs, step-up transformer relays, and anti-islanding grid trip logs `[01_pv_inverter_om_troubleshooting.md]`.\n"
            f"3. **DC Combiner Box & String Diagnostics:** Inspect gPV DC string fuses (`15–30 A`), run IR thermography for `>10 °C` MC4/terminal hot spots, and compare string `V_oc` / `I_sc` and `R_iso` (`< 1 MΩ` ground fault) per IEC 62446-1 `[01_pv_inverter_om_troubleshooting.md]`.\n"
            f"4. **Mandatory Electrical Safety (LOTO):** Wear `1000/1500 V DC` PPE, open the **AC disconnect first**, then open **DC isolators** and apply padlocks/tags, wait **5–10 minutes** for DC-link capacitor discharge (`< 50 V DC`), and perform a Live-Dead-Live zero-energy check before servicing `[01_pv_inverter_om_troubleshooting.md]`."
        )

    # Intent 2: High-Temperature Thermal Derating Comparison
    if any(
        kw in q_lower
        for kw in ("thermal", "derating", "temperature rises", "compare", "noct", "45°c", "68°c")
    ):
        irrad = _extract_first_float(
            r"(\d+(?:\.\d+)?)\s*(?:kw/m|kw/m2|kw/m²)", query, default=0.95
        )
        temps = [
            float(m)
            for m in re.findall(r"(\d+(?:\.\d+)?)\s*°?\s*c\b", query, flags=re.IGNORECASE)
        ]
        t_low = temps[0] if len(temps) >= 1 else 45.0
        t_high = temps[1] if len(temps) >= 2 else 68.0
        if t_low > t_high:
            t_low, t_high = t_high, t_low
        amb = 30.0
        time_hhmm = "12:30"

        p_low = await _invoke_mcp_tool_traced(
            session,
            "predict_pv_power",
            {
                "irradiation_kw_m2": irrad,
                "ambient_temp_c": amb,
                "module_temp_c": t_low,
                "time_hhmm": time_hhmm,
            },
            steps,
            rag_sources,
        )
        p_high = await _invoke_mcp_tool_traced(
            session,
            "predict_pv_power",
            {
                "irradiation_kw_m2": irrad,
                "ambient_temp_c": amb,
                "module_temp_c": t_high,
                "time_hhmm": time_hhmm,
            },
            steps,
            rag_sources,
        )
        rag_out = await _invoke_mcp_tool_traced(
            session,
            "search_solar_knowledge_base",
            {
                "query": "crystalline silicon temperature coefficient thermal derating NOCT formula above 25C STC",
                "top_k": 3,
            },
            steps,
            rag_sources,
        )

        delta_t = t_high - t_low
        kw_diff = p_high["predicted_ac_power_kw"] - p_low["predicted_ac_power_kw"]
        pct_diff = (
            (kw_diff / p_low["predicted_ac_power_kw"]) * 100.0
            if p_low["predicted_ac_power_kw"] > 0
            else 0.0
        )
        pct_per_c = pct_diff / delta_t if delta_t > 0 else 0.0
        theo_low_pct = delta_t * -0.35
        theo_high_pct = delta_t * -0.45

        return (
            f"### Midday Thermal Derating Comparison (`G = {irrad:.2f} kW/m²`, `{time_hhmm}`)\n"
            f"| Scenario | Module Temp (`T_mod`) | Predicted AC Power | Peak Capacity Share |\n"
            f"|---|---:|---:|---:|\n"
            f"| Cooler Module | `{t_low:.1f} °C` | **{p_low['predicted_ac_power_kw']:,.2f} kW** | `{p_low['pct_peak_capacity']:.2f}%` |\n"
            f"| Heated Module | `{t_high:.1f} °C` | **{p_high['predicted_ac_power_kw']:,.2f} kW** | `{p_high['pct_peak_capacity']:.2f}%` |\n\n"
            f"- **ANN Predicted Thermal Impact (`ΔT = +{delta_t:.1f} °C`):** **{kw_diff:+,.2f} kW** "
            f"(**{pct_diff:+.2f}%**, empirical slope `{pct_per_c:+.3f}%/°C`).\n\n"
            f"### Semiconductor & NOCT Physics Explanation `[02_thermal_derating_noct_physics.md]`\n"
            f"- **c-Si Temperature Coefficient (`gamma_Pmp`):** Standard crystalline-silicon modules derate at **`-0.35%/°C` to `-0.45%/°C`** above `25 °C` STC `[02_thermal_derating_noct_physics.md]`. For `ΔT = +{delta_t:.1f} °C`, theoretical STC-referenced derating is **`{theo_low_pct:.2f}%` to `{theo_high_pct:.2f}%`**.\n"
            f"- **Bandgap & Voltage Drop:** Rising cell temperature slightly increases `I_sc` (`+0.04%/°C`) due to bandgap narrowing, but exponentially increases reverse saturation current, causing a steep drop in `V_oc` (`-0.27%` to `-0.32%/°C`) and fill factor `[02_thermal_derating_noct_physics.md]`.\n"
            f"- **NOCT Mounting Factor:** Under `T_mod = T_amb + ((NOCT - 20)/800) * G_wm2`, flush tropical roofs (`NOCT ≈ 48–52 °C`) run `4–9 °C` hotter than ventilated open racks (`NOCT ≈ 45 °C`), making rear-module ventilation critical for midday yield `[02_thermal_derating_noct_physics.md]`."
        )

    # Intent 3 (Default): Live Kuala Lumpur Weather Forecast + NOCT + ANN + Malaysia Solar ATAP Dispatch
    hours_match = re.search(r"next\s+(\d+)\s*hour", query, flags=re.IGNORECASE)
    hours_ahead = int(hours_match.group(1)) if hours_match else 6
    hours_ahead = max(1, min(hours_ahead, 12))

    weather_out = await _invoke_mcp_tool_traced(
        session,
        "fetch_weather_forecast",
        {
            "latitude": 3.173,
            "longitude": 101.721,
            "location_name": "Kuala Lumpur (UTM MJIIT)",
            "hours_ahead": hours_ahead,
        },
        steps,
        rag_sources,
    )

    hourly = weather_out.get("hourly_forecast", [])
    weather_note = ""
    if weather_out.get("status") != "ok" or not hourly:
        weather_note = (
            f"Note: Open-Meteo live API was unreachable (`{weather_out.get('error', 'offline')}`); "
            "evaluated a representative Kuala Lumpur midday telemetry slot (`12:00`, `0.85 kW/m²`, `31.0 °C`) "
            "through the real MCP NOCT and SolarBrain ANN tools."
        )
        hourly = [
            {
                "time_hhmm": "12:00",
                "shortwave_radiation_wm2": 850.0,
                "irradiation_kw_m2": 0.85,
                "ambient_temp_c": 31.0,
            }
        ]

    # Run NOCT + ANN through MCP for each hourly point (up to 6 points)
    forecast_rows: list[dict[str, Any]] = []
    for slot in hourly[:6]:
        noct_res = await _invoke_mcp_tool_traced(
            session,
            "estimate_module_temp",
            {
                "ambient_temp_c": float(slot["ambient_temp_c"]),
                "irradiation_kw_m2": float(slot["irradiation_kw_m2"]),
                "noct": 45.0,
            },
            steps,
            rag_sources,
        )
        pred_res = await _invoke_mcp_tool_traced(
            session,
            "predict_pv_power",
            {
                "irradiation_kw_m2": float(slot["irradiation_kw_m2"]),
                "ambient_temp_c": float(slot["ambient_temp_c"]),
                "module_temp_c": float(noct_res["module_temp_c"]),
                "time_hhmm": str(slot["time_hhmm"]),
            },
            steps,
            rag_sources,
        )
        forecast_rows.append(
            {
                "time_hhmm": slot["time_hhmm"],
                "irrad": float(slot["irradiation_kw_m2"]),
                "amb": float(slot["ambient_temp_c"]),
                "mod": float(noct_res["module_temp_c"]),
                "pred_kw": float(pred_res["predicted_ac_power_kw"]),
                "guard": bool(pred_res["nighttime_guard_active"]),
            }
        )

    await _invoke_mcp_tool_traced(
        session,
        "search_solar_knowledge_base",
        {
            "query": "Malaysia Solar ATAP 2026 self-consumption monthly credit expiry RM 0.27 RM 0.37 SMP daytime load shifting BESS",
            "top_k": 3,
        },
        steps,
        rag_sources,
    )

    total_kwh = sum(r["pred_kw"] for r in forecast_rows)
    peak_row = max(forecast_rows, key=lambda r: r["pred_kw"])
    daytime_slots = [r for r in forecast_rows if r["pred_kw"] > 0.0]

    table_lines = [
        "| Local Time | Irradiation (kW/m²) | Ambient (°C) | Est. Module Temp (°C) | SolarBrain ANN (kW) | Guard |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for r in forecast_rows:
        g_txt = "NIGHT 0 kW" if r["guard"] else "DAYTIME"
        table_lines.append(
            f"| `{r['time_hhmm']}` | `{r['irrad']:.3f}` | `{r['amb']:.1f}` | `{r['mod']:.1f}` | **{r['pred_kw']:,.1f}** | `{g_txt}` |"
        )

    window_summary = (
        f"Peak predicted output is **{peak_row['pred_kw']:,.1f} kW** at `{peak_row['time_hhmm']}` "
        f"(cumulative {len(forecast_rows)}-hour energy ≈ **{total_kwh:,.1f} kWh**)."
        if daytime_slots
        else (
            f"All {len(forecast_rows)} upcoming hours in Kuala Lumpur are nighttime/low-light (`G <= 1e-4 kW/m²`), "
            "so SolarBrain's physics guard clamps predicted generation to exact **0.0 kW** `[02_thermal_derating_noct_physics.md]`."
        )
    )

    note_block = f"> {weather_note}\n\n" if weather_note else ""
    return (
        f"### Kuala Lumpur (UTM MJIIT) {len(forecast_rows)}-Hour Solar PV Forecast\n"
        f"{note_block}"
        + "\n".join(table_lines)
        + f"\n\n- **Forecast Summary:** {window_summary} Module temperatures were bridged via the NOCT equation (`NOCT = 45 °C`) `[02_thermal_derating_noct_physics.md]`.\n\n"
        f"### Daytime Self-Consumption & Dispatch Advisory (Malaysia Solar ATAP 2026) `[03_malaysia_solar_atap_nem_dispatch.md]`\n"
        f"1. **Prioritize Behind-the-Meter Self-Consumption:** Effective **1 January 2026**, **Solar ATAP** replaced legacy NEM 3.0 (closed 30 June 2025). Unlike NEM 3.0's 12-month rollover, unused Solar ATAP export credits **expire monthly with no rollover** `[03_malaysia_solar_atap_nem_dispatch.md]`.\n"
        f"2. **Export Credit Economics:** Residential exports offset only the **TNB Energy Charge** (`RM 0.27/kWh` up to `1,500 kWh/month`; `RM 0.37/kWh` above `1,500 kWh/month`), while C&I exports are settled at the wholesale **System Marginal Price (SMP)**—both lower than avoiding full retail tariffs directly `[03_malaysia_solar_atap_nem_dispatch.md]`.\n"
        f"3. **Load Shifting & BESS Dispatch:** Shift controllable loads (HVAC pre-cooling, EV workplace charging, pumping, and batch processes) into peak midday solar hours (`10:00–15:30 MYT`), and charge on-site BESS from midday surplus for `18:00–22:00` peak shaving to avoid monthly credit forfeiture `[03_malaysia_solar_atap_nem_dispatch.md]`."
    )


async def run_agent_async(
    query: str,
    max_steps: int = 6,
    force_fallback: bool = False,
    save_trace_dir: Path | None = None,
    trace_slug: str | None = None,
) -> dict[str, Any]:
    """
    Execute a full end-to-end agentic advisory run over a genuine MCP stdio session.

    Returns an auditable trace dictionary containing discovered MCP tools, verified
    model metadata resource, step-by-step tool executions with latencies, RAG sources,
    active mode (`gemini_agent` vs. `deterministic_mcp_fallback`), and final cited answer.
    """
    load_dotenv(ROOT_DIR / ".env", override=False)
    t_start = time.perf_counter()
    timestamp = datetime.now(timezone.utc).isoformat()

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(MCP_SERVER_SCRIPT)],
        env=os.environ.copy(),
    )

    steps: list[dict[str, Any]] = []
    rag_sources: list[dict[str, Any]] = []
    mcp_tools_discovered: list[str] = []
    mcp_model_metadata: dict[str, Any] = {}
    mode = "deterministic_mcp_fallback"
    model_used = "deterministic_mcp_fallback"
    fallback_reason: str | None = None
    final_answer = ""

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            # Real MCP protocol discovery: tools + model metadata resource
            tools_resp = await session.list_tools()
            mcp_tools = list(getattr(tools_resp, "tools", []) or [])
            mcp_tools_discovered = [str(t.name) for t in mcp_tools]

            res_resp = await session.read_resource("solar://model/metadata")
            mcp_model_metadata = _parse_mcp_resource_json(res_resp)

            api_key = _get_gemini_api_key()
            if not force_fallback and api_key:
                try:
                    model_used, final_answer = await _run_gemini_agent_loop(
                        session=session,
                        query=query,
                        mcp_tools=mcp_tools,
                        model_metadata=mcp_model_metadata,
                        api_key=api_key,
                        max_steps=max_steps,
                        steps=steps,
                        rag_sources=rag_sources,
                    )
                    mode = "gemini_agent"
                except Exception as exc:
                    fallback_reason = str(exc)
                    mode = "deterministic_mcp_fallback"
                    model_used = "deterministic_mcp_fallback"
                    final_answer = await _run_deterministic_mcp_fallback(
                        session=session,
                        query=query,
                        steps=steps,
                        rag_sources=rag_sources,
                    )
            else:
                fallback_reason = (
                    "Deterministic fallback requested"
                    if force_fallback
                    else "GEMINI_API_KEY not configured in environment/.env"
                )
                final_answer = await _run_deterministic_mcp_fallback(
                    session=session,
                    query=query,
                    steps=steps,
                    rag_sources=rag_sources,
                )

    total_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    trace: dict[str, Any] = {
        "timestamp": timestamp,
        "query": query,
        "mode": mode,
        "model_used": model_used,
        "fallback_reason": fallback_reason,
        "mcp_protocol": "stdio (JSON-RPC 2.0)",
        "mcp_server_script": "src/mcp_server/solar_mcp_server.py",
        "mcp_tools_discovered": mcp_tools_discovered,
        "mcp_model_metadata": mcp_model_metadata,
        "step_count": len(steps),
        "steps": steps,
        "rag_sources": _deduplicate_rag_sources(rag_sources),
        "total_latency_ms": total_latency_ms,
        "final_answer": final_answer,
    }

    if save_trace_dir is not None:
        saved_path = save_trace(trace, output_dir=save_trace_dir, slug=trace_slug)
        trace["saved_trace_path"] = str(saved_path)

    return trace


def save_trace(
    trace: dict[str, Any],
    output_dir: Path | None = None,
    slug: str | None = None,
) -> Path:
    """Persist an auditable agent execution trace as pretty-printed JSON."""
    out_dir = Path(output_dir) if output_dir else DEFAULT_TRACES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", (slug or "agent_run")).strip("_")[:48]
    path = out_dir / f"{ts_tag}_{safe_slug}.json"
    path.write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _run_coroutine_in_proactor_loop(coro: Any) -> Any:
    """
    Execute an async coroutine inside a fresh Windows ProactorEventLoop so subprocess
    stdio MCP pipes work reliably inside Streamlit worker threads without event-loop conflicts.
    """
    if sys.platform == "win32":
        loop = asyncio.ProactorEventLoop()
    else:
        loop = asyncio.new_event_loop()
    try:
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(coro)
    finally:
        try:
            loop.run_until_complete(loop.shutdown_asyncgens())
        except Exception:
            pass
        asyncio.set_event_loop(None)
        loop.close()


def run_agent_sync(
    query: str,
    max_steps: int = 6,
    force_fallback: bool = False,
    save_trace_dir: Path | None = None,
    trace_slug: str | None = None,
) -> dict[str, Any]:
    """
    Thread-safe synchronous entry point (designed for Streamlit Tab 4 and CLI scripts).
    Always executes the async MCP client inside a dedicated worker thread with a clean
    ProactorEventLoop on Windows to avoid Streamlit event-loop clashes.
    """
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(
            _run_coroutine_in_proactor_loop,
            run_agent_async(
                query=query,
                max_steps=max_steps,
                force_fallback=force_fallback,
                save_trace_dir=save_trace_dir,
                trace_slug=trace_slug,
            ),
        )
        return future.result()


async def probe_mcp_server_async() -> dict[str, Any]:
    """Perform a lightweight live MCP stdio handshake to list tools and read model metadata."""
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(MCP_SERVER_SCRIPT)],
        env=os.environ.copy(),
    )
    t0 = time.perf_counter()
    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            tools_resp = await session.list_tools()
            tools = [str(t.name) for t in (getattr(tools_resp, "tools", []) or [])]
            res_resp = await session.read_resource("solar://model/metadata")
            metadata = _parse_mcp_resource_json(res_resp)
    return {
        "status": "connected",
        "protocol": "stdio (JSON-RPC 2.0)",
        "handshake_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "tools": tools,
        "model_metadata": metadata,
    }


def probe_mcp_server_sync() -> dict[str, Any]:
    """Synchronous wrapper for live MCP stdio handshake verification."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(
            _run_coroutine_in_proactor_loop, probe_mcp_server_async()
        ).result()


if __name__ == "__main__":
    default_q = (
        "At 13:30 with 0.87 kW/m² irradiation, 31°C ambient, and 57°C module temp, "
        "our plant only produced 1,900 kW instead of healthy output. Run our ANN health "
        "check and give cited O&M troubleshooting steps."
    )
    user_q = " ".join(sys.argv[1:]).strip() or default_q
    result = run_agent_sync(
        query=user_q,
        save_trace_dir=DEFAULT_TRACES_DIR,
        trace_slug="cli_demo",
    )
    print(json.dumps({k: v for k, v in result.items() if k != "final_answer"}, indent=2))
    print("\n--- FINAL ANSWER ---\n")
    print(result["final_answer"])
