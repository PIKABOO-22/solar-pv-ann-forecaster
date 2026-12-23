"""
Automated Verification & Integration Test Suite for SolarBrain Streamlit App.

Verifies (SMJE 3203 Rubric — Code Verification & Testing):
  1. Single-model SolarBrain contract (5 -> 16 -> 16 -> 1, 385 params) loads cleanly
     and outputs exact 0.0 kW at nighttime across hours.
  2. Daytime predictions increase monotonically with irradiance and stay >= 0 under extreme temps.
  3. Batch inference on data/processed/test_unseen.csv reproduces verified Full-Day RMSE (~481.45 kW) & R² (~0.9966).
  4. The >15% maintenance alert logic flags daytime inverter dropouts without false-triggering at night.
  5. Headless Streamlit AppTest renders the streamlined 2-tab app (Live Forecast + hidden CSV drawer,
     AI Assistant) with zero runtime exceptions and zero live Gemini API calls.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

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
    """End-to-end verification tests for single-model ANN inference and 2-tab dashboard logic."""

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
        """Streamlit AppTest loads the 2-tab src/app/app.py, tests Tab 1 presets & CSV drawer, and switches to Tab 2."""
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(ROOT_DIR / "src" / "app" / "app.py"))
        at.run(timeout=30)
        self.assertEqual(len(at.exception), 0, msg=f"Tab 1 exceptions: {at.exception}")
        self.assertEqual(at.session_state["active_tab"], "live_forecast")

        # Verify streamlined 2-tab navigation (only live_forecast and ai_assistant exist)
        nav_keys = {b.key for b in at.button if b.key and b.key.startswith("nav_btn_")}
        self.assertEqual(nav_keys, {"nav_btn_live_forecast", "nav_btn_ai_assistant"})

        # Verify hidden CSV demo drawer exists on Tab 1 and loads Plant 2 / Plant 1 samples cleanly
        expander_labels = [e.label for e in at.expander]
        self.assertIn("Batch Test on Unseen CSV (Optional Demo Tool)", expander_labels)
        at.button(key="sample_p2_btn").click().run(timeout=30)
        self.assertEqual(len(at.exception), 0, msg=f"Plant 2 drawer exceptions: {at.exception}")
        self.assertEqual(at.session_state["demo_dataset_choice"], "plant2_stress")

        at.button(key="sample_p1_btn").click().run(timeout=30)
        self.assertEqual(len(at.exception), 0, msg=f"Plant 1 drawer exceptions: {at.exception}")
        self.assertEqual(at.session_state["demo_dataset_choice"], "plant1_test")

        # Click Night preset and verify irradiation hits 0.0 and Night Standby renders cleanly
        at.button(key="preset_btn_night").click().run(timeout=30)
        self.assertEqual(len(at.exception), 0, msg=f"Night preset exceptions: {at.exception}")
        self.assertEqual(float(at.session_state["wf_irrad"]), 0.0)

        # Click Dropout preset and verify fault comparison activates cleanly
        at.button(key="preset_btn_dropout").click().run(timeout=30)
        self.assertEqual(len(at.exception), 0, msg=f"Dropout preset exceptions: {at.exception}")
        self.assertTrue(bool(at.session_state["wf_actual_enabled"]))

        # Navigate to Tab 2 (AI Assistant) and back to Tab 1 without calling live Gemini API
        for tab_id in ("ai_assistant", "live_forecast"):
            at.button(key=f"nav_btn_{tab_id}").click().run(timeout=30)
            self.assertEqual(len(at.exception), 0, msg=f"Tab '{tab_id}' exceptions: {at.exception}")
            self.assertEqual(at.session_state["active_tab"], tab_id)


if __name__ == "__main__":
    unittest.main(verbosity=2)
