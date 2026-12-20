# Model Evaluation & Error Analysis Report — SolarBrain ANN (Group 4)

**Course:** SMJE 3203 Artificial Intelligence (MJIIT, UTM, Sem I 2026/2027)  
**Group 4 Members:** Loo Jia Jun (M1), Kok Kar Leong (M2), Boey Zhong Han (M3)  
**Selected Winning Architecture:** `SolarBrain_v1_compact` (`5 -> 16 -> 16 -> 1`, `385` trainable parameters, checkpointed at Epoch `217`)

---

## 1. Upgrade Summary: Colab v1 Prototype vs. Local v2 Zero-Leakage Pipeline

| Diagnostic Dimension | Colab v1 Prototype (`4 -> 16 -> 16 -> 1`) | Local v2 Pipeline (`src/model/`) | Impact |
| :--- | :--- | :--- | :--- |
| **Time Representation** | Raw integer `HOUR` (`0–23` discontinuity at midnight) | Cyclical `hour_sin`, `hour_cos` from fractional `hour + min/60` | Smooth 15-min solar geometry encoding |
| **Checkpoint Policy** | Saved fixed final Epoch 60 | Early stopping + exact lowest Validation MSE restoration | Prevents overfitting / late-epoch oscillation |
| **Nighttime Behavior** | Predicted `61–91 kW` ghost output when `IRRADIATION == 0` | Physics guard (`clamp >= 0` & `0.0 kW` when `IRRADIATION <= 1e-4`) | Exact `0.00 kW` nighttime error (vs. Linear's `171.8 kW` night MAE) |
| **Test Full-Day Metrics** | MAE `290.90 kW` \| RMSE `489.60 kW` \| $R^2$ `0.9965` | MAE `232.76 kW` \| RMSE `481.45 kW` \| $R^2$ `0.9966` | Eliminates nighttime bias & evaluates expanded MLP capacity |
| **Evaluation Coverage** | Full-day Linear + v1 ANN only | Persistence + Linear + v1 Compact + v2 Wide across Full-Day, Daytime-Only & Plant 2 | Complete rubric compliance & stress-test defense |

---

## 2. Zero-Leakage Partitioning & Pipeline Verification Checks

| Split / Dataset | Rows | Share | Start Timestamp | End Timestamp | Daytime Rows (`IRRADIATION > 0`) |
| :--- | ---: | ---: | :--- | :--- | ---: |
| **Train (70%)** | 2,209 | 69.97% | `2020-05-15 00:00:00` | `2020-06-08 02:15:00` | 1,228 |
| **Validation (15%)** | 474 | 15.01% | `2020-06-08 02:30:00` | `2020-06-13 00:45:00` | 263 |
| **Test Unseen (15%)** | 474 | 15.01% | `2020-06-13 01:00:00` | `2020-06-17 23:45:00` | 263 |
| **Plant 2 Stress Eval** | 3,259 | Cross-Plant | `2020-05-15 00:00:00` | `2020-06-17 23:45:00` | 1,862 |

### Automated Engineering Verification Checklist
- [x] **Zero Temporal Overlap:** Strictly chronological 70/15/15 split verified (`Train max < Val min < Test min`, exact 15-min boundary steps, zero shuffling).
- [x] **Zero Scaler Leakage:** `x_scaler.joblib` and `y_scaler.joblib` fit exclusively on `train.csv` (`n = 2,209`).
- [x] **Zero Test-Peeking in Model Selection:** `SolarBrain_v1_compact` selected strictly via lowest Validation RMSE (`417.87 kW`).
- [x] **Physics Guard Nighttime Integrity:** Held-out test nighttime (`IRRADIATION <= 1e-4`, `n = 215`) max absolute prediction = `0.0000 kW` (v1 Compact) and `0.0000 kW` (v2 Wide), compared to `467.21 kW` max drift for Linear Regression.
- [x] **Proposal Objective Targets Exceeded:** Full-day held-out test $R^2 = 0.9966 \ge 0.90$, RMSE reduced by **79.30%** vs. Persistence and **29.89%** vs. Linear Regression (exceeding the $\ge 15\%$ proposal target).
- [x] **Inference Helper Parity (`src/model/predict.py`):** `SolarPowerPredictor` reproduces winning test predictions within `0.00e+00 kW`.

---

## 3. Benchmark Metrics Across All Models & Evaluation Slices

### 3.1 Plant 1 Held-Out Test Set — Full-Day (`n = 474`)
| Model | MAE (kW) | RMSE (kW) | $R^2$ | RMSE vs. Persistence | RMSE vs. Linear |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Persistence** | 1,218.70 | 2,325.33 | 0.9200 | +0.00% | -238.63% |
| **Linear Regression** | 448.03 | 686.68 | 0.9930 | +70.47% | +0.00% |
| **SolarBrain v1 Compact** | 232.76 | 481.45 | 0.9966 | +79.30% | +29.89% |
| **SolarBrain v2 Wide** | 334.18 | 620.95 | 0.9943 | +73.30% | +9.57% |

### 3.2 Plant 1 Held-Out Test Set — Daytime-Only (`IRRADIATION > 0`, `n = 263`)
| Model | MAE (kW) | RMSE (kW) | $R^2$ | RMSE vs. Persistence | RMSE vs. Linear |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Persistence** | 2,196.45 | 3,121.74 | 0.8456 | +0.00% | -244.64% |
| **Linear Regression** | 673.47 | 905.79 | 0.9870 | +70.98% | +0.00% |
| **SolarBrain v1 Compact** | 419.49 | 646.35 | 0.9934 | +79.30% | +28.64% |
| **SolarBrain v2 Wide** | 602.29 | 833.61 | 0.9890 | +73.30% | +7.97% |

> **Daytime vs. Full-Day Insight:** Nighttime timestamps (`44.5%` of the test set) have zero true generation, which inflates full-day $R^2$ and dilutes daytime error. Evaluating on the **Daytime-Only** slice (`IRRADIATION > 0`) exposes true active-generation forecasting skill: Persistence suffers heavily during morning/evening ramps and cloud edges due to its 15-minute phase lag, while Linear Regression struggles with nonlinear high-temperature PV module derating and solar-angle geometry.

#### Architecture Ablation Insight: `SolarBrain_v1_compact` vs. `SolarBrain_v2_wide`
- **`SolarBrain_v1_compact` (`5 -> 16 -> 16 -> 1`, 385 parameters, Dropout `0.0`)** achieved lower validation loss (`Val MSE = 0.002283`, `Val RMSE = 417.87 kW` at Epoch `217`) and stronger held-out test accuracy (`MAE = 232.76 kW`, `RMSE = 481.45 kW`) than **`SolarBrain_v2_wide` (`5 -> 64 -> 32 -> 16 -> 1`, 3,009 parameters, Dropout `0.1`)** (`Val MSE = 0.003627`, `Val RMSE = 524.45 kW` at Epoch `19`).
- **Physical & Mathematical Explanation:** On a low-dimensional (`5`-feature), high-signal-to-noise continuous regression mapping ($R^2 \approx 0.997$), `Dropout(0.1)` injects multiplicative activation variance during `train()` (`Train MSE ~ 0.010–0.017`) and induces a deterministic train-vs-eval expectation shift across convex `ReLU` layers ($\mathbb{E}[\text{ReLU}(Z)] > \text{ReLU}(\mathbb{E}[Z])$). Best-validation-loss checkpointing prevented late-epoch drift in `v2_wide` (restoring Epoch `19`), while validation selection objectively promoted the deterministic compact MLP (`v1_compact`) as `models/solar_ann_best.pt`.

### 3.3 Plant 2 Cross-Plant Stress Test (`n = 3,259` Full-Day / `n = 1,862` Daytime)

#### Full-Day Cross-Plant Metrics (`n = 3,259`)
| Model | MAE (kW) | RMSE (kW) | $R^2$ | RMSE vs. Persistence | RMSE vs. Linear |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Persistence** | 918.67 | 1,935.78 | 0.9061 | +0.00% | +54.52% |
| **Linear Regression** | 1,971.05 | 4,256.05 | 0.5461 | -119.86% | +0.00% |
| **SolarBrain v1 Compact** | 1,872.65 | 4,279.45 | 0.5410 | -121.07% | -0.55% |
| **SolarBrain v2 Wide** | 1,778.31 | 4,023.63 | 0.5943 | -107.86% | +5.46% |

#### Daytime-Only Cross-Plant Metrics (`IRRADIATION > 0`, `n = 1,862`)
| Model | MAE (kW) | RMSE (kW) | $R^2$ | RMSE vs. Persistence | RMSE vs. Linear |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Persistence** | 1,607.60 | 2,560.98 | 0.8220 | +0.00% | +54.50% |
| **Linear Regression** | 3,321.74 | 5,628.16 | 0.1405 | -119.77% | +0.00% |
| **SolarBrain v1 Compact** | 3,277.63 | 5,661.61 | 0.1303 | -121.07% | -0.59% |
| **SolarBrain v2 Wide** | 3,112.50 | 5,323.17 | 0.2311 | -107.86% | +5.42% |

#### Quantifying Impact of Plant 2's ~10% Daytime Inverter Dropouts (SolarBrain v1 Compact)
From EDA, `52.68%` of Plant 2 inverter-level records have `AC_POWER == 0` while only `42.87%` of weather records have `IRRADIATION == 0` (~`9.81%` inverter-level daytime zero-generation anomalies). Because our ANN is trained on healthy 22-inverter Plant 1 physics, it predicts **expected healthy 22-inverter output** given weather conditions. Stratifying Plant 2's `1,862` daytime timestamps by the number of active inverters (`AC_POWER > 0`) reveals:

| Plant 2 Daytime Operating Regime | Timestamps | % of Daytime | MAE (kW) | RMSE (kW) | Mean Bias `Pred − Actual` (kW) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Normal Daytime (22/22 inverters active)** | 862 | 46.29% | 754.60 | 2,104.53 | +144.56 |
| **Partial Inverter Dropout (1–21 inverters active)** | 859 | 46.13% | 6,146.08 | 7,824.45 | +6,138.87 |
| **Complete Daytime Outage (0/22 inverters active)** | 141 | 7.57% | 1,226.84 | 4,820.62 | +1,226.84 |

> **Operational O&M Implication:** On Plant 2, large positive `Predicted − Actual` discrepancies during partial (`1–21` active) or complete (`0/22` active) inverter dropout intervals are **not weather-modeling failures** — they serve as a calibrated **expected-power digital twin** that flags ~`2,000–25,000 kW` of lost generation capacity from tripped inverters or string outages. Notice that Persistence appears artificially stronger on multi-hour Plant 2 outages only because once all inverters drop to `0 kW`, `P(t-1) = 0` persists the faulted state rather than predicting healthy plant capability.

---

## 4. Top 5 Worst Failure Timestamps — Plant 1 Held-Out Test Set (SolarBrain v1 Compact)

| Rank | Timestamp (`DATE_TIME`) | Irradiation (kW/m²) | 15-Min $\Delta G$ | Module Temp (°C) | Active Inv. | Actual `AC_POWER` (kW) | Predicted (kW) | Residual `Act − Pred` (kW) | Physical Root-Cause Diagnosis |
| :---: | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :--- |
| 1 | `2020-06-14 14:00` | 1.2217 | +0.3150 | 59.39 | 20/22 | 27,895.04 | 31,756.34 | -3,861.30 | Cloud-edge irradiance surge (ΔG=+0.315 kW/m²) coupled with temporary 2-inverter dropout (20/22 active) & inverter clipping |
| 2 | `2020-06-13 11:30` | 0.8554 | -0.1069 | 53.95 | 22/22 | 26,818.50 | 24,139.25 | +2,679.25 | Midday sub-15-min cumulus transient (weather sensor shaded while arrays received direct beam) |
| 3 | `2020-06-14 13:45` | 0.9066 | +0.1789 | 47.96 | 20/22 | 23,086.44 | 25,529.72 | -2,443.27 | Cloud-edge irradiance surge (ΔG=+0.179 kW/m²) coupled with temporary 2-inverter dropout (20/22 active) & inverter clipping |
| 4 | `2020-06-13 10:45` | 0.7404 | -0.1237 | 50.50 | 22/22 | 23,407.57 | 21,403.54 | +2,004.03 | Morning/afternoon solar-elevation ramp & module thermal inertia lag |
| 5 | `2020-06-13 12:00` | 0.9582 | -0.0585 | 54.58 | 22/22 | 27,843.32 | 26,101.04 | +1,742.28 | Midday sub-15-min cumulus transient (weather sensor shaded while arrays received direct beam) |

### Top 5 Largest Discrepancies on Plant 2 Stress Test (SolarBrain v1 Compact)

| Rank | Timestamp (`DATE_TIME`) | Irradiation (kW/m²) | Module Temp (°C) | Active Inv. | Actual `AC_POWER` (kW) | Expected Healthy Pred (kW) | Lost Capacity `Pred − Act` (kW) |
| :---: | :--- | ---: | ---: | :---: | ---: | ---: | ---: |
| 1 | `2020-06-02 12:30` | 1.0832 | 62.56 | 0/22 | 0.00 | 28,472.28 | +28,472.28 |
| 2 | `2020-05-28 13:30` | 0.8732 | 57.17 | 11/22 | 1,899.74 | 24,517.14 | +22,617.40 |
| 3 | `2020-06-10 11:30` | 0.7789 | 51.86 | 0/22 | 0.00 | 22,084.12 | +22,084.12 |
| 4 | `2020-06-10 11:15` | 0.7685 | 50.58 | 0/22 | 0.00 | 21,896.72 | +21,896.72 |
| 5 | `2020-05-20 10:45` | 0.9122 | 48.91 | 3/22 | 3,669.43 | 25,314.75 | +21,645.33 |

---

## 5. Report-Ready Diagnostic Figures (`docs/figures/`)

1. **`docs/figures/loss_curves.png`** — Log-scale training vs. validation MSE convergence curves for both `SolarBrain_v1_compact` and `SolarBrain_v2_wide`, highlighting exact best-validation-loss checkpoints.
2. **`docs/figures/actual_vs_predicted_test.png`** — Full 5-day chronological test-set forecast overlay plus a 42-hour zoomed inspection of cloud transients, Persistence 15-minute phase lag, and zero-generation nighttime clamping.
3. **`docs/figures/error_analysis_residuals.png`** — Three-panel diagnostic suite: (A) Test residuals vs. solar irradiation colored by 15-minute ramp intensity $|\Delta G|$, (B) diurnal residual profile across `0–24h` comparing ANN vs. Linear Regression, and (C) Plant 2 daytime MAE stratified across healthy, partial-dropout, and full-outage inverter regimes.
