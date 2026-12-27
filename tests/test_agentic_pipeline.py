"""
Automated Verification Suite for SolarBrain Category 2 Agentic AI Pipeline.

Verifies (SMJE 3203 Section F — Agentic AI Bonus +10 Marks):
  1. Real MCP stdio handshake discovers all 5 tools and reads `solar://model/metadata`.
  2. Calling `predict_pv_power` through the live MCP Client matches `SolarPowerPredictor`
     exactly during daytime and returns exact 0.0 kW at nighttime (physics guard active).
  3. Local ChromaDB RAG retrieves source-traceable chunks for both an O&M dropout query
     and a Malaysia Solar ATAP tariff query (plus thermal derating physics).
  4. Full end-to-end orchestrator run completes cleanly over MCP stdio, records an
     auditable multi-step trace JSON in `docs/agent_traces/`, and includes explicit citations.
"""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.agent.orchestrator import (  # noqa: E402
    DEFAULT_TRACES_DIR,
    GREETING_REPLY,
    MCP_SERVER_SCRIPT,
    OUT_OF_SCOPE_REPLY,
    _parse_mcp_resource_json,
    _parse_mcp_tool_result,
    _run_coroutine_in_proactor_loop,
    classify_query_scope,
    probe_mcp_server_sync,
    run_agent_sync,
)
from src.model.predict import load_predictor  # noqa: E402
from src.rag.retriever import retrieve_engineering_docs  # noqa: E402

EXPECTED_MCP_TOOLS = {
    "fetch_weather_forecast",
    "estimate_module_temp",
    "predict_pv_power",
    "check_inverter_health",
    "search_solar_knowledge_base",
}


class TestSolarBrainAgenticPipeline(unittest.TestCase):
    """End-to-end verification tests for MCP server/client, ChromaDB RAG, and Agent orchestrator."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.predictor = load_predictor(ROOT_DIR / "models")

    def test_1_mcp_stdio_handshake_discovers_tools_and_metadata_resource(self) -> None:
        """Real MCP stdio handshake discovers all 5 tools and reads solar://model/metadata."""
        probe = probe_mcp_server_sync()
        self.assertEqual(probe["status"], "connected")
        discovered = set(probe["tools"])
        self.assertEqual(
            discovered,
            EXPECTED_MCP_TOOLS,
            msg=f"Expected {EXPECTED_MCP_TOOLS}, discovered {discovered}",
        )

        meta = probe["model_metadata"]
        self.assertEqual(meta["model_name"], "SolarBrain")
        self.assertEqual(meta["architecture"], "5 -> 16 -> 16 -> 1")
        self.assertEqual(meta["trainable_params"], 385)
        self.assertAlmostEqual(meta["test_metrics"]["rmse_kw"], 481.45, delta=0.10)
        self.assertAlmostEqual(meta["test_metrics"]["r2"], 0.9966, delta=0.0002)
        self.assertEqual(meta["nighttime_max_abs_guarded_kw"], 0.0)

    def test_2_mcp_predict_pv_power_matches_predictor_and_night_guard(self) -> None:
        """Calling predict_pv_power over MCP matches SolarPowerPredictor exactly and enforces 0.0 kW at night."""

        async def _call_mcp_tools() -> dict[str, dict]:
            params = StdioServerParameters(
                command=sys.executable,
                args=[str(MCP_SERVER_SCRIPT)],
                env=os.environ.copy(),
            )
            async with stdio_client(params) as (read_s, write_s):
                async with ClientSession(read_s, write_s) as session:
                    await session.initialize()

                    noct_res = _parse_mcp_tool_result(
                        await session.call_tool(
                            "estimate_module_temp",
                            {"ambient_temp_c": 31.0, "irradiation_kw_m2": 0.87, "noct": 45.0},
                        )
                    )
                    day_res = _parse_mcp_tool_result(
                        await session.call_tool(
                            "predict_pv_power",
                            {
                                "irradiation_kw_m2": 0.87,
                                "ambient_temp_c": 31.0,
                                "module_temp_c": 57.0,
                                "time_hhmm": "13:30",
                            },
                        )
                    )
                    night_res = _parse_mcp_tool_result(
                        await session.call_tool(
                            "predict_pv_power",
                            {
                                "irradiation_kw_m2": 0.0,
                                "ambient_temp_c": 24.5,
                                "module_temp_c": 24.5,
                                "time_hhmm": "02:15",
                            },
                        )
                    )
                    health_res = _parse_mcp_tool_result(
                        await session.call_tool(
                            "check_inverter_health",
                            {
                                "predicted_kw": day_res["predicted_ac_power_kw"],
                                "observed_kw": 1900.0,
                                "irradiation_kw_m2": 0.87,
                            },
                        )
                    )
                    res_meta = _parse_mcp_resource_json(
                        await session.read_resource("solar://model/metadata")
                    )
            return {
                "noct": noct_res,
                "day": day_res,
                "night": night_res,
                "health": health_res,
                "meta": res_meta,
            }

        out = _run_coroutine_in_proactor_loop(_call_mcp_tools())

        # Verify NOCT equation: 31.0 + ((45 - 20)/800) * 870 = 58.1875 -> 58.19 °C
        self.assertAlmostEqual(out["noct"]["module_temp_c"], 58.19, places=2)
        self.assertAlmostEqual(out["noct"]["delta_t_c"], 27.19, places=2)

        # Verify exact parity with direct SolarPowerPredictor inference
        expected_day_kw = round(
            self.predictor.predict_single(
                irradiation=0.87,
                ambient_temperature=31.0,
                module_temperature=57.0,
                fractional_hour=13.5,
                apply_guard=True,
            ),
            2,
        )
        self.assertAlmostEqual(out["day"]["predicted_ac_power_kw"], expected_day_kw, places=2)
        self.assertFalse(out["day"]["nighttime_guard_active"])

        # Verify exact 0.0 kW nighttime guard via MCP
        self.assertEqual(out["night"]["predicted_ac_power_kw"], 0.0)
        self.assertTrue(out["night"]["nighttime_guard_active"])

        # Verify >15% dropout health check via MCP
        self.assertTrue(out["health"]["alert"])
        self.assertEqual(out["health"]["status"], "maintenance_alert")
        self.assertGreater(out["health"]["deficit_pct"], 80.0)
        self.assertEqual(out["day"]["model_name"], "SolarBrain")
        self.assertEqual(out["meta"]["model_name"], "SolarBrain")

    def test_3_chromadb_rag_retrieves_source_traceable_engineering_chunks(self) -> None:
        """ChromaDB RAG returns ranked, source-traceable excerpts for O&M, Solar ATAP, and thermal queries."""
        om_hits = retrieve_engineering_docs(
            "inverter dropout deficit >15% DC combiner fuse LOTO lockout tagout",
            top_k=3,
        )
        self.assertEqual(len(om_hits), 3)
        self.assertEqual(om_hits[0]["source_file"], "01_pv_inverter_om_troubleshooting.md")
        for hit in om_hits:
            self.assertIn("source_file", hit)
            self.assertIn("section", hit)
            self.assertIn("score", hit)
            self.assertIn("excerpt", hit)
            self.assertGreater(hit["score"], 0.0)
            self.assertTrue(len(hit["excerpt"]) > 40)

        atap_hits = retrieve_engineering_docs(
            "Malaysia Solar ATAP 2026 NEM 3.0 monthly credit expiry RM 0.27 SMP self-consumption",
            top_k=3,
        )
        self.assertEqual(len(atap_hits), 3)
        self.assertEqual(atap_hits[0]["source_file"], "03_malaysia_solar_atap_nem_dispatch.md")

        thermal_hits = retrieve_engineering_docs(
            "crystalline silicon temperature coefficient thermal derating NOCT equation 25C STC",
            top_k=3,
        )
        self.assertEqual(len(thermal_hits), 3)
        self.assertEqual(thermal_hits[0]["source_file"], "02_thermal_derating_noct_physics.md")

    def test_4_end_to_end_orchestrator_records_multi_step_trace_json(self) -> None:
        """End-to-end orchestrator executes multi-step MCP tools + RAG and saves verified trace JSON."""
        query = (
            "At 13:30 with 0.87 kW/m² irradiation, 31°C ambient, and 57°C module temp, "
            "our plant only produced 1,900 kW instead of healthy output. Run our ANN health "
            "check and give cited O&M troubleshooting steps."
        )
        trace = run_agent_sync(
            query=query,
            max_steps=6,
            force_fallback=True,
            save_trace_dir=DEFAULT_TRACES_DIR,
            trace_slug="verified_test_dropout",
        )

        self.assertEqual(trace["mode"], "deterministic_mcp_fallback")
        self.assertEqual(set(trace["mcp_tools_discovered"]), EXPECTED_MCP_TOOLS)
        self.assertGreaterEqual(len(trace["steps"]), 3)

        called_tools = [s["tool_name"] for s in trace["steps"]]
        self.assertIn("predict_pv_power", called_tools)
        self.assertIn("check_inverter_health", called_tools)
        self.assertIn("search_solar_knowledge_base", called_tools)

        self.assertGreaterEqual(len(trace["rag_sources"]), 1)
        self.assertIn("01_pv_inverter_om_troubleshooting.md", trace["final_answer"])

        saved_path = Path(trace["saved_trace_path"])
        self.assertTrue(saved_path.exists(), msg=f"Trace file missing: {saved_path}")
        loaded = json.loads(saved_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["query"], query)
        self.assertEqual(len(loaded["steps"]), len(trace["steps"]))

    def test_5_global_weather_location_and_tab1_context_bridge(self) -> None:
        """fetch_weather_forecast resolves non-KL cities and orchestrator handles Tab 1 context bridge."""

        async def _call_penang_weather() -> dict:
            params = StdioServerParameters(
                command=sys.executable,
                args=[str(MCP_SERVER_SCRIPT)],
                env=os.environ.copy(),
            )
            async with stdio_client(params) as (read_s, write_s):
                async with ClientSession(read_s, write_s) as session:
                    await session.initialize()
                    return _parse_mcp_tool_result(
                        await session.call_tool(
                            "fetch_weather_forecast",
                            {"location": "Penang", "hours_ahead": 4},
                        )
                    )

        penang_res = _run_coroutine_in_proactor_loop(_call_penang_weather())
        resolved_low = penang_res["resolved_location"].lower()
        self.assertTrue(
            "penang" in resolved_low or "george town" in resolved_low,
            msg=f"Expected Penang/George Town, got {penang_res['resolved_location']}",
        )
        self.assertAlmostEqual(penang_res["latitude"], 5.41, delta=0.15)
        self.assertAlmostEqual(penang_res["longitude"], 100.33, delta=0.15)

        fc_trace = run_agent_sync(
            query="Forecast solar output for Penang over the next 6 hours",
            force_fallback=True,
            save_trace_dir=None,
        )
        fc_ans = fc_trace["final_answer"]
        self.assertIn(
            "| Local Time | Sunlight (kW/m²) | Est. Panel Temp (°C) | SolarBrain Output (kW) |",
            fc_ans,
        )
        self.assertIn("29.15 MW", fc_ans)
        self.assertTrue(
            "penang" in fc_ans.lower() or "george town" in fc_ans.lower(),
            msg=f"Expected Penang/George Town in forecast answer: {fc_ans[:200]}",
        )

        tab1_ctx = {
            "time_hhmm": "12:30",
            "irradiation": 0.92,
            "ambient_temp": 31.0,
            "module_temp": 59.8,
            "predicted_kw": 25327.8,
            "status": "NORMAL DAYTIME",
            "observed_actual_kw": None,
        }
        ctx_trace = run_agent_sync(
            query="Analyze my current Tab 1 reading",
            force_fallback=True,
            save_trace_dir=None,
            tab1_context=tab1_ctx,
        )
        ctx_tools = [s["tool_name"] for s in ctx_trace["steps"]]
        self.assertIn("predict_pv_power", ctx_tools)
        self.assertIn("search_solar_knowledge_base", ctx_tools)
        self.assertIn("12:30", ctx_trace["final_answer"])
        self.assertIn("0.92 kW/m²", ctx_trace["final_answer"])
        self.assertIn("59.8", ctx_trace["final_answer"])

    def test_6_domain_scope_guardrail_blocks_offtopic_and_allows_in_scope(self) -> None:
        """2-layer domain guardrail blocks off-topic prompts with 0 MCP/Gemini calls and preserves in-scope queries."""
        off_topic_queries = [
            "Give me a fried rice recipe",
            "Who won the FIFA World Cup?",
            "Write a poem about cats",
        ]
        for q in off_topic_queries:
            self.assertEqual(classify_query_scope(q), "out_of_scope", msg=f"Should block: {q}")
            trace = run_agent_sync(query=q, force_fallback=True, save_trace_dir=None)
            self.assertEqual(trace["mode"], "scope_guardrail")
            self.assertEqual(trace["model_used"], "domain_guardrail")
            self.assertEqual(trace["step_count"], 0)
            self.assertEqual(trace["steps"], [])
            self.assertEqual(trace["rag_sources"], [])
            self.assertEqual(trace["final_answer"], OUT_OF_SCOPE_REPLY)

        # Bare "current" in unrelated politics query must still be blocked
        self.assertEqual(classify_query_scope("Who is the current president?"), "out_of_scope")

        # Short greetings return a concise friendly welcome with 0 MCP calls
        self.assertEqual(classify_query_scope("hi"), "greeting")
        self.assertEqual(classify_query_scope("what can you do?"), "greeting")
        greet_trace = run_agent_sync(query="hello", force_fallback=True, save_trace_dir=None)
        self.assertEqual(greet_trace["mode"], "scope_guardrail")
        self.assertEqual(greet_trace["step_count"], 0)
        self.assertEqual(greet_trace["final_answer"], GREETING_REPLY)

        # Valid solar/energy queries remain classified as in_scope
        in_scope_queries = [
            "Forecast solar output for Penang over the next 6 hours",
            "At 13:30 our inverter dropped to 1,900 kW",
            "Analyze my current Tab 1 reading",
            "Explain Malaysia Solar ATAP dispatch rules",
        ]
        for q in in_scope_queries:
            self.assertEqual(classify_query_scope(q), "in_scope", msg=f"Should allow: {q}")

        # End-to-end check that valid ATAP/dispatch query still runs MCP + RAG normally
        atap_trace = run_agent_sync(
            query="Forecast solar output for Kuala Lumpur and explain Malaysia Solar ATAP dispatch rules",
            force_fallback=True,
            save_trace_dir=None,
        )
        self.assertEqual(atap_trace["mode"], "deterministic_mcp_fallback")
        self.assertGreaterEqual(atap_trace["step_count"], 3)
        self.assertGreaterEqual(len(atap_trace["rag_sources"]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
