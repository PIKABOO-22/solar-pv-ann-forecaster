"""
Automated Verification & Integration Test Suite for SolarBrain Streamlit App.

Verifies (SMJE 3203 Rubric — Code Verification & Testing):
  1. Single-model SolarBrain contract (5 -> 16 -> 16 -> 1, 385 params) loads cleanly
     and outputs exact 0.0 kW at nighttime across hours.
  2. Daytime predictions increase monotonically with irradiance and stay >= 0 under extreme temps.
  3. Batch inference on data/processed/test_unseen.csv reproduces verified Full-Day RMSE (~481.45 kW) & R² (~0.9966).
  4. The >15% maintenance alert logic flags daytime inverter dropouts without false-triggering at night.
  5. Headless Streamlit AppTest renders the VOLTCAST 2-tab app (slider-only Tab 1 with time-capped
     sunlight & collapsed fault checker; Gemini-inspired Tab 2 Landing -> Expanded MCP + RAG chat)
     with zero exceptions and zero live Gemini API calls.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.app.logic import (  # noqa: E402
    evaluate_maintenance_alert,
    extract_alert_table,
    score_batch_dataframe,
    simulate_diurnal_profile,
)
from src.model.predict import (  # noqa: E402
    estimate_module_temperature,
    load_predictor,
)


class TestSolarBrainAppIntegration(unittest.TestCase):
    """End-to-end verification tests for single-model ANN inference and VOLTCAST 2-tab dashboard."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.predictor = load_predictor(ROOT_DIR / "models")
        cls.test_csv_path = ROOT_DIR / "data" / "processed" / "test_unseen.csv"
        cls.plant2_csv_path = ROOT_DIR / "data" / "processed" / "plant2_eval.csv"

    def test_1_predictor_loads_and_nighttime_zero_guard(self) -> None:
        """Single SolarBrain model loads cleanly and outputs exact 0.0 kW at nighttime across hours."""
        arch = self.predictor.config["winning_architecture"]
        self.assertEqual(self.predictor.config["winning_model_name"], "SolarBrain")
        self.assertEqual(arch["name"], "SolarBrain")
        self.assertEqual(arch["architecture"], "5 -> 16 -> 16 -> 1")
        self.assertEqual(arch["trainable_params"], 385)
        self.assertNotIn("candidates", self.predictor.config)

        test_hours = [0.0, 2.25, 5.5, 12.0, 19.75, 23.75]
        ambient_temps = [18.0, 26.5, 35.0]
        for hr in test_hours:
            for amb in ambient_temps:
                pred_zero = self.predictor.predict_single(
                    irradiation=0.0,
                    ambient_temperature=amb,
                    module_temperature=amb - 0.5,
                    fractional_hour=hr,
                )
                self.assertEqual(
                    pred_zero,
                    0.0,
                    msg=f"Expected exact 0.0 kW at irrad=0.0, hour={hr}, amb={amb}",
                )

                pred_threshold = self.predictor.predict_single(
                    irradiation=1e-4,
                    ambient_temperature=amb,
                    module_temperature=amb,
                    fractional_hour=hr,
                )
                self.assertEqual(
                    pred_threshold,
                    0.0,
                    msg=f"Expected exact 0.0 kW at physics guard threshold 1e-4, hour={hr}",
                )

    def test_2_monotonic_irradiance_and_extreme_temp_non_negativity(self) -> None:
        """Predictions increase monotonically across daytime irradiance steps and remain >= 0 under extreme temps."""
        irrad_steps = [0.0, 0.15, 0.35, 0.55, 0.75, 0.95, 1.15]
        ambient_c = 30.0
        noon_preds = [
            self.predictor.predict_single(
                irradiation=g,
                ambient_temperature=ambient_c,
                module_temperature=float(estimate_module_temperature(ambient_c, g)),
                fractional_hour=12.5,
            )
            for g in irrad_steps
        ]

        for idx in range(len(noon_preds) - 1):
            self.assertGreater(
                noon_preds[idx + 1],
                noon_preds[idx],
                msg=(
                    f"Non-monotonic daytime response between G={irrad_steps[idx]} "
                    f"({noon_preds[idx]:.2f} kW) and G={irrad_steps[idx + 1]} "
                    f"({noon_preds[idx + 1]:.2f} kW)"
                ),
            )

        # Extreme temperature stress grid: never negative at any hour or irradiance
        for g in [0.0, 0.005, 0.05, 0.50, 1.30]:
            for amb in [15.0, 45.0]:
                for mod in [15.0, 75.0]:
                    for hr in [0.5, 6.25, 12.5, 18.0, 22.0]:
                        p = self.predictor.predict_single(
                            irradiation=g,
                            ambient_temperature=amb,
                            module_temperature=mod,
                            fractional_hour=hr,
                        )
                        self.assertGreaterEqual(
                            p,
                            0.0,
                            msg=f"Negative prediction {p} at G={g}, amb={amb}, mod={mod}, hr={hr}",
                        )

    def test_3_batch_inference_reproduces_verified_test_metrics(self) -> None:
        """Batch inference on test_unseen.csv reproduces verified Full-Day RMSE (~481.45 kW) and R² (~0.9966)."""
        test_df = pd.read_csv(self.test_csv_path)
        scored_df, summary = score_batch_dataframe(self.predictor, test_df)

        self.assertEqual(summary["total_rows"], 474)
        self.assertEqual(summary["daytime_rows"], 263)
        self.assertTrue(summary["has_actual"])

        fd = summary["full_day_metrics"]
        dt_m = summary["daytime_metrics"]

        self.assertAlmostEqual(fd["mae_kw"], 232.76, delta=0.10)
        self.assertAlmostEqual(fd["rmse_kw"], 481.45, delta=0.10)
        self.assertAlmostEqual(fd["r2"], 0.9966, delta=0.0002)

        self.assertAlmostEqual(dt_m["mae_kw"], 419.49, delta=0.10)
        self.assertAlmostEqual(dt_m["rmse_kw"], 646.35, delta=0.10)
        self.assertAlmostEqual(dt_m["r2"], 0.9934, delta=0.0002)

        # Verify all nighttime test slots in scored dataframe equal exact 0.0 kW
        night_preds = scored_df.loc[scored_df["PHYSICS_GUARD_ACTIVE"], "PREDICTED_AC_POWER_KW"]
        self.assertTrue((night_preds == 0.0).all())

        # Verify 24h diurnal curve generator produces 96 steps with zero night output
        diurnal = simulate_diurnal_profile(
            self.predictor,
            peak_irradiation_kw_m2=0.90,
            ambient_temperature_c=30.0,
            module_temperature_c=58.0,
            use_noct=True,
        )
        self.assertEqual(len(diurnal), 96)
        self.assertEqual(float(diurnal.iloc[0]["PREDICTED_AC_POWER_KW"]), 0.0)
        self.assertGreater(float(diurnal["PREDICTED_AC_POWER_KW"].max()), 20000.0)

    def test_4_maintenance_alert_logic_and_no_nighttime_false_triggers(self) -> None:
        """The >15% alert flags simulated daytime inverter dropouts and never triggers at night."""
        # 1. Daytime simulated inverter dropout (32.5% drop > 15%)
        dropout_res = evaluate_maintenance_alert(
            predicted_kw=24000.0,
            actual_kw=16200.0,
            irradiation_kw_m2=0.88,
        )
        self.assertTrue(dropout_res["alert"])
        self.assertEqual(dropout_res["status"], "maintenance_alert")
        self.assertAlmostEqual(dropout_res["lost_capacity_kw"], 7800.0, places=2)
        self.assertAlmostEqual(dropout_res["deficit_pct"], 32.5, places=2)
        self.assertGreater(dropout_res["estimated_offline_inverters"], 0)

        # 2. Daytime healthy operation (5% minor variance <= 15%)
        healthy_res = evaluate_maintenance_alert(
            predicted_kw=24000.0,
            actual_kw=22800.0,
            irradiation_kw_m2=0.88,
        )
        self.assertFalse(healthy_res["alert"])
        self.assertEqual(healthy_res["status"], "healthy")

        # 3. Exact 15.0% boundary must NOT trigger (strictly >15%)
        boundary_res = evaluate_maintenance_alert(
            predicted_kw=20000.0,
            actual_kw=17000.0,
            irradiation_kw_m2=0.80,
        )
        self.assertFalse(boundary_res["alert"])

        # 4. Nighttime checks: never false-triggers even if actual_kw == 0
        night_res_1 = evaluate_maintenance_alert(
            predicted_kw=0.0,
            actual_kw=0.0,
            irradiation_kw_m2=0.0,
        )
        self.assertFalse(night_res_1["alert"])
        self.assertEqual(night_res_1["status"], "nighttime_normal")

        night_res_2 = evaluate_maintenance_alert(
            predicted_kw=150.0,
            actual_kw=0.0,
            irradiation_kw_m2=0.0,
        )
        self.assertFalse(night_res_2["alert"])
        self.assertEqual(night_res_2["status"], "nighttime_normal")

        # 5. Plant 2 cross-plant batch stress test flags daytime dropouts & 0 nighttime alerts
        p2_df = pd.read_csv(self.plant2_csv_path)
        p2_scored, p2_summary = score_batch_dataframe(self.predictor, p2_df)
        self.assertGreater(p2_summary["alert_count"], 500)
        night_alerts = p2_scored.loc[p2_scored["IRRADIATION"] <= 0.10, "MAINTENANCE_ALERT"].sum()
        self.assertEqual(int(night_alerts), 0)

        alert_tbl = extract_alert_table(p2_scored)
        self.assertEqual(len(alert_tbl), p2_summary["alert_count"])
        self.assertTrue((alert_tbl["DEFICIT_PCT"] >= 15.0).all())

    def test_5_headless_streamlit_app_renders_cleanly(self) -> None:
        """AppTest verifies slider-only Tab 1 (time-capped sun + fault checker) and Tab 2 MCP chat with 0 Gemini calls."""
        from streamlit.testing.v1 import AppTest

        # Single space prevents load_dotenv(override=False) from reading .env while .strip() == ""
        with patch.dict(os.environ, {"GEMINI_API_KEY": " "}, clear=False):
            at = AppTest.from_file(str(ROOT_DIR / "src" / "app" / "app.py"))
            at.run(timeout=30)
            self.assertEqual(len(at.exception), 0, msg=f"Tab 1 exceptions: {at.exception}")
            self.assertEqual(at.session_state["active_tab"], "live_forecast")

            # Verify streamlined 2-tab nav and removal of old presets & CSV drawer
            button_keys = {b.key for b in at.button if b.key}
            nav_keys = {k for k in button_keys if k.startswith("nav_btn_")}
            self.assertEqual(nav_keys, {"nav_btn_live_forecast", "nav_btn_ai_assistant"})
            self.assertFalse(any(k.startswith("preset_btn_") for k in button_keys))

            expander_labels = [e.label for e in at.expander]
            self.assertIn("Check for Inverter Faults", expander_labels)
            self.assertNotIn("Batch Test on Unseen CSV (Optional Demo Tool)", expander_labels)

            # Verify smart time-capped sunlight & dynamic themes across Night / Dawn / Afternoon / Fault
            at.select_slider(key="wf_time").set_value("03:00").run(timeout=30)
            self.assertEqual(len(at.exception), 0, msg=f"Night slider exceptions: {at.exception}")
            self.assertEqual(float(at.session_state["wf_irrad"]), 0.0)
            self.assertEqual(at.session_state["prev_theme"], "night")

            at.select_slider(key="wf_time").set_value("07:00").run(timeout=30)
            self.assertEqual(len(at.exception), 0, msg=f"Dawn slider exceptions: {at.exception}")
            self.assertGreater(float(at.session_state["wf_irrad"]), 0.0)
            self.assertLessEqual(float(at.session_state["wf_irrad"]), 0.25)
            self.assertEqual(at.session_state["prev_theme"], "day")

            at.select_slider(key="wf_time").set_value("16:00").run(timeout=30)
            self.assertEqual(len(at.exception), 0, msg=f"Afternoon slider exceptions: {at.exception}")
            self.assertGreater(float(at.session_state["wf_irrad"]), 0.0)
            self.assertLessEqual(float(at.session_state["wf_irrad"]), 0.68)

            # Trigger >15% inverter-dropout Fault Alert theme at midday
            at.select_slider(key="wf_time").set_value("12:30").run(timeout=30)
            at.toggle(key="wf_actual_enabled").set_value(True).run(timeout=30)
            at.number_input(key="wf_actual_kw").set_value(10000.0).run(timeout=30)
            self.assertEqual(len(at.exception), 0, msg=f"Fault check exceptions: {at.exception}")
            self.assertEqual(at.session_state["prev_theme"], "dropout")
            at.toggle(key="wf_actual_enabled").set_value(False).run(timeout=30)

            # Switch to Tab 2 (AI Assistant) — verify State A Landing view & corner popover
            at.button(key="nav_btn_ai_assistant").click().run(timeout=30)
            self.assertEqual(len(at.exception), 0, msg=f"Tab 2 exceptions: {at.exception}")
            self.assertEqual(at.session_state["active_tab"], "ai_assistant")
            self.assertEqual(len(at.session_state["chat_messages"]), 0)

            tab2_btn_keys = {b.key for b in at.button if b.key}
            self.assertIn("quick_q_live_6_hr_forecast", tab2_btn_keys)
            self.assertIn("quick_q_diagnose_inverter_fault", tab2_btn_keys)
            self.assertIn("quick_q_high_heat_impact", tab2_btn_keys)
            self.assertIn("quick_q_analyze_my_tab_1_scenario", tab2_btn_keys)
            self.assertIn("agent_probe_btn", tab2_btn_keys)
            self.assertNotIn("new_chat_btn", tab2_btn_keys)

            # Click Diagnose Inverter Fault starter — launches non-blocking background MCP job (0 Gemini calls)
            at.button(key="quick_q_diagnose_inverter_fault").click().run(timeout=30)
            self.assertEqual(len(at.exception), 0, msg=f"Tab 2 launch exceptions: {at.exception}")
            job = at.session_state["active_agent_job"]
            self.assertIsNotNone(job)
            # Nav buttons stay ALWAYS enabled while New Chat is disabled during background execution
            self.assertFalse(at.button(key="nav_btn_live_forecast").disabled)
            self.assertFalse(at.button(key="nav_btn_ai_assistant").disabled)
            self.assertTrue(at.button(key="new_chat_btn").disabled)

            # Switch to Tab 1 mid-query — Tab 1 stays clean with intact 12:30 state
            at.button(key="nav_btn_live_forecast").click().run(timeout=30)
            self.assertEqual(len(at.exception), 0, msg=f"Mid-query Tab 1 exceptions: {at.exception}")
            self.assertEqual(at.session_state["active_tab"], "live_forecast")
            self.assertEqual(at.session_state["saved_time_str"], "12:30")

            # Wait for background MCP job completion, then switch back to Tab 2 to collect reply
            job["future"].result(timeout=60)
            at.button(key="nav_btn_ai_assistant").click().run(timeout=30)
            self.assertEqual(len(at.exception), 0, msg=f"Tab 2 collect exceptions: {at.exception}")
            self.assertIsNone(at.session_state["active_agent_job"])
            msgs = at.session_state["chat_messages"]
            self.assertEqual(len(msgs), 2)
            self.assertEqual(msgs[0]["role"], "user")
            self.assertEqual(msgs[1]["role"], "assistant")
            self.assertEqual(msgs[1]["trace"]["mode"], "deterministic_mcp_fallback")

            state_b_btn_keys = {b.key for b in at.button if b.key}
            self.assertIn("new_chat_btn", state_b_btn_keys)
            self.assertFalse(at.button(key="new_chat_btn").disabled)
            self.assertNotIn("quick_q_diagnose_inverter_fault", state_b_btn_keys)

            rendered_md = "\n".join(m.value for m in at.markdown)
            self.assertIn("PV Inverter Fault & Maintenance Guide", rendered_md)
            self.assertNotIn("01_pv_inverter_om_troubleshooting.md", rendered_md)

            after_expanders = [e.label for e in at.expander]
            self.assertTrue(any(lbl.startswith("Sources Used (") for lbl in after_expanders))
            self.assertTrue(any(lbl.startswith("MCP Tool Steps & Trace (") for lbl in after_expanders))

            # New Chat resets cleanly back to State A Landing with hero quick questions
            at.button(key="new_chat_btn").click().run(timeout=30)
            self.assertEqual(len(at.exception), 0, msg=f"New Chat exceptions: {at.exception}")
            self.assertEqual(len(at.session_state["chat_messages"]), 0)
            reset_btn_keys = {b.key for b in at.button if b.key}
            self.assertIn("quick_q_diagnose_inverter_fault", reset_btn_keys)
            self.assertNotIn("new_chat_btn", reset_btn_keys)

            # Switch cleanly back to Tab 1
            at.button(key="nav_btn_live_forecast").click().run(timeout=30)
            self.assertEqual(len(at.exception), 0, msg=f"Return Tab 1 exceptions: {at.exception}")
            self.assertEqual(at.session_state["active_tab"], "live_forecast")


if __name__ == "__main__":
    unittest.main(verbosity=2)
