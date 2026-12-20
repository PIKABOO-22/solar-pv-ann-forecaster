# Malaysia Solar ATAP (2026) vs. Legacy NEM 3.0 Tariff and Dispatch Advisory

**Source ID:** `03_malaysia_solar_atap_nem_dispatch.md`  
**Document Type:** Malaysian Energy Policy & Solar PV Dispatch Reference  
**Jurisdiction:** Peninsular Malaysia (Tenaga Nasional Berhad — TNB / Suruhanjaya Tenaga — Energy Commission / SEDA)  
**Effective Regime:** Solar ATAP (Accelerated Transition Action Programme), effective 1 January 2026  

---

## 1. Transition from Legacy NEM 3.0 to Solar ATAP (2026)

Malaysia's rooftop and distributed solar policy transitioned from Net Energy Metering (NEM) 3.0 to the **Solar Accelerated Transition Action Programme (Solar ATAP)**:

- **Closure of Legacy NEM 3.0:** Applications under NEM 3.0 (NEM Rakyat, NEM GoMEn, and NEM NOVA) officially closed on **30 June 2025**. Existing NEM 3.0 consumers remain governed by their legacy contract terms for their stipulated 10-year offset period.
- **Commencement of Solar ATAP:** Effective **1 January 2026**, new grid-connected solar PV installations in Peninsular Malaysia are enrolled under **Solar ATAP**, shifting financial incentives away from banking excess grid exports toward maximizing real-time **behind-the-meter self-consumption**.
- **Core Structural Change — No Monthly Credit Rollover:** Under legacy NEM 3.0, unused export credits could roll over for up to 12 months. Under **Solar ATAP**, surplus export credits are settled strictly within the **same monthly billing cycle and expire at month-end (no rollover)**, penalizing oversized export-heavy systems without daytime demand or storage.

---

## 2. Residential Export Credits vs. C&I System Marginal Price (SMP)

Solar ATAP differentiates export credit valuation between residential and commercial/industrial (C&I) prosumers:

- **Self-Consumption Priority (Highest Economic Value):** Every kilowatt-hour (kWh) consumed directly on-site during daylight hours avoids the full retail electricity tariff (including Energy Charge, Capacity/Network charges, and Fuel Cost Adjustment/AFA), making self-consumption strictly more valuable than exporting to the grid.
- **Residential Export Credit Rates (TNB Energy Charge Only):** Under Solar ATAP, residential surplus exported to the TNB grid offsets **only the TNB Energy Charge component** (not non-energy network or capacity charges):
  - **`RM 0.27 / kWh`** for monthly electricity consumption tiers **up to 1,500 kWh**.
  - **`RM 0.37 / kWh`** for monthly electricity consumption tiers **above 1,500 kWh**.
- **Commercial & Industrial (C&I) Export Credit Rates (SMP):** Non-domestic C&I solar exports under Solar ATAP are credited at the **System Marginal Price (SMP)**—the wholesale marginal generation cost (historically lower than peak retail commercial tariffs)—and remain subject to monthly credit expiry with zero rollover.

---

## 3. Daytime Load-Shifting Recommendations Under Solar ATAP

Because unused Solar ATAP export credits expire monthly and export credits recover less than avoided retail self-consumption, operators and homeowners should actively align controllable loads with the SolarBrain ANN daytime generation forecast (typically peaking between **`10:00` and `15:30` MYT** in Kuala Lumpur):

1. **HVAC & Thermal Pre-Cooling:** Pre-cool commercial buildings, campus lecture halls (e.g., UTM MJIIT), or residential living spaces during peak solar irradiance (`11:00–14:30`) using building thermal mass or chilled-water storage, then raise thermostat setpoints during late-afternoon ramp-down (`16:30–19:00`).
2. **EV Fleet and Workplace Charging:** Schedule electric vehicle charging sessions during forecasted high-irradiance midday windows rather than overnight grid charging, directly capturing low-marginal-cost solar kWh.
3. **Batch Industrial & Water Heating Loads:** Shift pumping, air-compressor tank charging, laundry/dishwashing, thermal water heating, and high-power lab equipment runs into forecasted solar surplus periods (`G > 0.60 kW/m²`).
4. **Right-Sizing PV Capacity:** Under Solar ATAP's no-rollover rule, size PV installations to match daytime base/shiftable load rather than oversizing solely to export midday surplus.

---

## 4. Battery Energy Storage System (BESS) Dispatch Strategy

Integrating a behind-the-meter **Battery Energy Storage System (BESS)** maximizes Solar ATAP value when daytime load shifting alone cannot absorb midday PV peaks:

- **Solar-Only Peak Shaving / Arbitrage:** Charge the BESS exclusively from forecasted midday solar surplus (`10:30–15:00`) that would otherwise be exported at lower SMP (C&I) or risk monthly credit forfeiture under Solar ATAP.
- **Evening Peak Discharge:** Discharge stored solar energy during late-afternoon and evening peak demand (`18:00–22:00`) to offset full retail tariffs and reduce C&I Maximum Demand (MD) charges.
- **Forecast-Guided State-of-Charge (SoC) Reserve:** When the 6-hour Open-Meteo + SolarBrain ANN forecast predicts heavy afternoon monsoon cloud cover, retain higher morning BESS SoC to ride through cloud ramps and prevent sudden C&I maximum-demand spikes.
