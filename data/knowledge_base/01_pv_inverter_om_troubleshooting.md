# PV Inverter O&M and String Dropout Troubleshooting Guide

**Source ID:** `01_pv_inverter_om_troubleshooting.md`  
**Document Type:** Engineering Operations & Maintenance (O&M) Reference  
**Scope:** Utility & Commercial Multi-Inverter Solar PV Plants (22-Inverter Reference Topology)  
**Applicable Standards:** IEC 62446-1 (PV System Testing & Inspection), IEEE 1547, MS IEC 60364-7-712  

---

## 1. Digital-Twin Deficit Thresholds and Inverter Dropout Diagnostics

A calibrated weather-to-power digital twin (such as the SolarBrain PyTorch MLP forecasting expected healthy plant `AC_POWER` from irradiation, ambient temperature, module temperature, and solar time) isolates equipment faults from normal meteorological variability.

- **Healthy Operating Envelope (`<= 15%` deficit):** Minor deviations within 0%–15% during daytime (`IRRADIATION > 0.10 kW/m²`) are typically attributable to passing cloud transients, sensor-to-array spatial lag, or mild morning dew/haze.
- **Maintenance Alert Threshold (`> 15%` daytime deficit):** When observed plant `AC_POWER` falls strictly more than **15%** below the expected healthy prediction while `IRRADIATION > 0.10 kW/m²`, an immediate O&M investigation is warranted.
- **Estimating Offline Inverters:** For a balanced 22-inverter solar plant, each inverter represents approximately `4.55%` (`1/22`) of plant AC capacity. A `15%–25%` deficit suggests **3–6 inverters** offline or severely derated; a `> 50%` deficit indicates feeder-level tripping, transformer fault, or mass inverter shutdown.
- **Nighttime Suppression:** When `IRRADIATION <= 1e-4 kW/m²`, expected output is `0.0 kW` and inverter dropout alerts must be suppressed to avoid false alarms during inverter sleep mode.

---

## 2. DC Combiner Fuses, String Electrical Checks, and MC4 Inspection

Before replacing inverter hardware, technicians should systematically verify the DC collection subsystem:

1. **SCADA Inverter Telemetry Review:** Inspect per-inverter `SOURCE_KEY` logs for zero-current strings, DC bus under-voltage faults, or isolation resistance (`R_iso < 1 MΩ`) ground-fault trips.
2. **DC Combiner Box Fuse Continuity:** Check gPV string fuses (typically 15 A–30 A, 1000 V or 1500 V DC rated) for blown cartridges caused by reverse string current, surge-arrester failure, or moisture ingress. Always verify why a fuse blew before energizing a replacement.
3. **String Open-Circuit Voltage (`V_oc`) and Short-Circuit Current (`I_sc`):** Compare neighboring strings of identical module count and tilt under steady irradiance (`> 0.50 kW/m²`). A `V_oc` drop of `5%–10%` indicates bypassed substrings or shorted bypass diodes; a drop in `I_sc` points to heavy shading, soiling, or corroded splices.
4. **MC4 Connectors and DC Home-Run Inspection:** Use a calibrated infrared (IR) thermal camera to detect loose crimps, cross-mated MC4 brands, or water-damaged junction boxes exhibiting `> 10 °C` delta above adjacent terminals.

---

## 3. Inverter Derating, Active-Power Clipping, and Grid Trip Modes

Not every shortfall against irradiance-driven forecasts is a hard breaker trip; active derating reduces AC output while inverters remain online:

- **Inverter Thermal Derating:** When internal IGBT heatsink or ambient cabinet temperatures exceed manufacturer thresholds (typically `45 °C–55 °C`), inverters automatically ramp down active power to protect power electronics. Check clogged air intake filters, failed cooling fans, and direct afternoon sun exposure on enclosures.
- **DC-to-AC Clipping (Oversizing Limit):** Plants designed with high DC/AC loading ratios (`1.20–1.35`) exhibit flat-topped AC generation curves near rated inverter kVA during clear solar noon or cloud-edge irradiance spikes (`G > 1.0 kW/m²`). Clipping is normal design behavior when flat at rated power, unlike jagged dropouts.
- **Grid Over-Voltage and Frequency Trips:** High midday PV export on weak distribution feeders can push point-of-common-coupling (PCC) voltage above statutory limits (`+10%` nominal, e.g., `> 253 V` single-phase or `> 440 V` three-phase in Malaysia), triggering Volt-Watt curtailment or anti-islanding disconnection.

---

## 4. PID, Soiling, and Field Inspection Checklist

Chronic underperformance that gradually widens over weeks requires array-level diagnostics:

- **Soiling and Biological Fouling:** Dust accumulation, cement/industrial fallout, pollen, and bird droppings cause localized hot spots and `3%–20%` yield loss in tropical climates between monsoon rains. Inspect lower module edges where standing water leaves mineral rims.
- **Potential Induced Degradation (PID):** High negative string-to-ground voltage in humid tropical environments accelerates sodium-ion migration across glass into crystalline-Si cells, reducing shunt resistance and fill factor. Screen with electroluminescence (EL) or IR imaging (checkerboard thermal pattern near negative string ends) and verify inverter anti-PID night bias kits.
- **Prioritized Field Checklist:**
  1. Confirm pyranometer/reference-cell cleanliness and calibration (rule out sensor error).
  2. Query inverter fault/event register (GFDI, grid O/V, over-temp, MPPT stall).
  3. Inspect AC switchgear/MCCB and transformer telemetry for feeder trips.
  4. Perform IR thermography on combiner boxes, DC disconnects, and affected strings.
  5. Test suspect string `V_oc`, `I_sc`, and insulation resistance (`R_iso`) per IEC 62446-1.

---

## 5. Safe Lockout-Tagout (LOTO) and Isolation Procedure

PV arrays remain energized whenever exposed to daylight and cannot be "switched off" upstream of the modules. Strictly follow LOTO before physical contact:

1. **PPE and Hazard Briefing:** Wear arc-rated clothing, Class 0/1 insulated electrical gloves (rated for `1000 V / 1500 V DC`), safety glasses, and insulated footwear. Never open DC fuse holders or MC4 connectors under load.
2. **Step 1 — Open AC Disconnect First:** Isolate the inverter AC circuit breaker / main AC isolator to halt grid-tied power transfer and prevent DC arc drawn under full load.
3. **Step 2 — Open DC Isolator:** Switch the inverter DC load-break isolator and combiner-box DC switches to OFF; apply personal padlocks and danger tags (Lockout-Tagout).
4. **Step 3 — Wait for DC-Bus Capacitor Discharge:** Wait at least **5–10 minutes** (per inverter manual) for internal electrolytic DC-link capacitors to bleed down to safe extra-low voltage (`< 50 V DC`).
5. **Step 4 — Verify Zero Energy (Live-Dead-Live Test):** Test a CAT III/IV `1500 V DC` multimeter on a known live source, confirm `0 V` AC and `0 V` DC across all phases and positive/negative poles to ground, and re-verify the meter on the known source before servicing.
