# Crystalline-Silicon Thermal Derating, NOCT Physics, and Irradiance Transients

**Source ID:** `02_thermal_derating_noct_physics.md`  
**Document Type:** Photovoltaic Physics & Modeling Reference  
**Scope:** Crystalline-Silicon (c-Si) PV Arrays, NOCT Thermal Estimation, and ANN Inference Physics Guards  
**Applicable Standards:** IEC 61215 (Terrestrial PV Modules), IEC 61853-1 (Power Rating Matrix)  

---

## 1. Crystalline-Silicon Temperature Coefficient and Thermal Derating

Solar photovoltaic modules are rated at **Standard Test Conditions (STC)**: irradiance `G_STC = 1,000 W/m²` (`1.00 kW/m²`), cell temperature `T_STC = 25 °C`, and Air Mass `AM 1.5`. In tropical climates such as Malaysia, daytime PV cell temperatures frequently reach `55 °C–70 °C`, significantly reducing output power below nameplate capacity.

- **Maximum Power Temperature Coefficient (`gamma_Pmp`):** Standard monocrystalline and polycrystalline silicon (c-Si) modules exhibit a power temperature coefficient between **`-0.35%/°C` and `-0.45%/°C`** (typically `-0.40%/°C` for conventional PERC c-Si; modern N-type TOPCon/HJT cells improve toward `-0.26%` to `-0.30%/°C`).
- **Underlying Semiconductor Physics:** As junction temperature rises, the silicon bandgap narrows slightly—causing a tiny increase in short-circuit current (`alpha_Isc ≈ +0.04%/°C`)—while reverse saturation current grows exponentially, driving a steep drop in open-circuit voltage (`beta_Voc ≈ -0.27% to -0.32%/°C`) and fill factor. The net effect is strong negative power derating.
- **Quantitative Example (45 °C to 68 °C Rise):** Increasing module temperature by `ΔT = +23 °C` (from `45 °C` to `68 °C`) at constant `0.95 kW/m²` irradiance reduces theoretical c-Si power by approximately `23 × 0.35% = 8.05%` to `23 × 0.45% = 10.35%` relative to STC baseline (and roughly `8.7%–11.5%` relative to output at `45 °C`).
- **Linear Thermal Derating Formula:**
  `P_derated(G, T_mod) ≈ P_STC × (G / G_STC) × [1 + gamma_Pmp × (T_mod - 25)]`

---

## 2. Nominal Operating Cell Temperature (NOCT) Thermal Bridge

Weather APIs (such as Open-Meteo) forecast ambient air temperature (`T_amb`) and shortwave solar irradiance (`G`), but do not provide direct PV backsheet/module temperature (`T_mod`). To bridge live meteorological forecasts into our 5-feature ANN (`IRRADIATION`, `AMBIENT_TEMPERATURE`, `MODULE_TEMPERATURE`, `hour_sin`, `hour_cos`), we apply the standard **NOCT equation**:

```text
T_mod = T_amb + ((NOCT - 20) / 800) * G_wm2
```

- **Parameter Definitions:**
  - `T_mod`: Estimated PV module temperature (`°C`).
  - `T_amb`: Ambient dry-bulb air temperature (`°C`).
  - `G_wm2`: Plane-of-array / global horizontal irradiance in `W/m²` (`G_wm2 = 1000 × irradiation_kw_m2`).
  - `NOCT`: Nominal Operating Cell Temperature measured at `800 W/m²`, `20 °C` ambient, `1 m/s` wind speed, open-rack mounting. Typical c-Si value is **`45 °C`**.
- **Standard Slope (`NOCT = 45 °C`):** `(45 - 20) / 800 = 0.03125 °C per (W/m²)`. At `T_amb = 32 °C` and `G = 900 W/m²` (`0.90 kW/m²`), `T_mod = 32 + 0.03125 × 900 = 60.13 °C` (`ΔT = +28.13 °C` above ambient).
- **Mounting & Wind Sensitivity:** Flush-mounted tropical rooftops with poor underside airflow often exhibit an effective NOCT of `48 °C–52 °C` (`+4 °C` to `+9 °C` hotter than open-rack farms), whereas breezy coastal sites cool faster and track closer to `42 °C–44 °C`.

---

## 3. Cloud-Edge Enhancement (Cloud-Lensing) and Ramp Transients

Broken cumulus clouds common in equatorial afternoons create non-steady irradiance spikes known as **cloud-edge enhancement (cloud lensing)**:

- **Over-Irradiance Spikes:** Sunlight refracted and scattered off bright cloud edges adds to direct beam irradiance, pushing instantaneous global irradiance past `1.00 kW/m²` (`1,000 W/m²`) up to **`1.15–1.30 kW/m²`** for seconds to minutes.
- **Thermal Inertia Lag:** Because PV modules have finite thermal mass (time constant ~5–10 minutes), a sudden cloud-edge spike hits a relatively cool module (previously shaded), momentarily boosting DC output above steady-state clear-sky power before module temperature catches up.
- **Forecasting Residuals:** In 15-minute averaged telemetry (such as Plant 1's peak residual on `2020-06-14 14:00`), rapid cloud-edge spikes combined with inverter MPPT tracking lag or partial inverter outages produce the largest absolute forecast residuals.

---

## 4. Nighttime Zero-Generation Physics and Inference Guard

Solar photovoltaic generation obeys strict physical boundary conditions at night:

- **Zero Photon Flux (`G <= 1e-4 kW/m²`):** Without incident photons above the silicon bandgap (`1.1 eV`), photovoltaic cells generate zero photocurrent. Grid-tied inverters enter low-power sleep/standby mode (drawing tiny auxiliary tare loads, not exporting AC power).
- **Why Unconstrained ANNs Produce Ghost Output:** Purely statistical regressors (OLS Linear Regression or unconstrained MLPs with non-zero bias terms and cyclical time inputs) can output non-zero "ghost" power (`60–470 kW`) at night when ambient temperature or hour features vary.
- **Physics-Informed Post-Processing Guard:** Enforcing `AC_POWER = max(0.0, pred)` and clamping `AC_POWER = 0.0 kW` whenever `IRRADIATION <= 1e-4 kW/m²` guarantees zero nighttime prediction error (`0.0000 kW` max error across all 215 nighttime test slots) and prevents false nighttime maintenance alerts.
