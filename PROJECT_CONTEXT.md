# PROJECT_CONTEXT.md — SMJE 3203 AI Mini Project

## Project Identity
- **Title:** Development of ANN-based Solar Photovoltaic Power Generation Forecasting System
- **Course:** SMJE 3203 Artificial Intelligence (MJIIT, UTM, Sem I 2026/2027)
- **Dataset:** Kaggle Solar Power Generation Data (Ani Kannal) — Plant 1 & Plant 2 generation + weather sensor CSVs (34-day period, `2020-05-15` to `2020-06-17`)
- **Group:** Group 4
- **Group Members & Roles (3 Members):**
  - **M1 (Loo Jia Jun):** Data Engineering, Preprocessing & ANN Modeling Lead
  - **M2 (Kok Kar Leong):** Vibe-Coded Functional App, UI & Model Integration Lead
  - **M3 (Boey Zhong Han):** Agentic AI (MCP + RAG), Evaluation & Documentation Lead
- **Bonus Track:** Category 2 — Agentic AI Solution (Tool-Using Agent + RAG + MCP)

## Locked Technical Decisions (Post-EDA)
1. **Primary Target:** Plant 1 plant-aggregated `AC_POWER` (`3,157` aligned timestamps). Do **NOT** pool raw `DC_POWER` across plants due to the verified 10× scaling mismatch (Plant 1 `DC_POWER / AC_POWER` median ratio = `10.22` vs. Plant 2 = `1.02`).
2. **Cross-Plant Robustness:** Keep Plant 2 as a secondary error-analysis / inverter-dropout stress test (~10% daytime zero-AC anomalies: `52.68%` zero `AC_POWER` vs. `42.87%` zero `IRRADIATION`).
3. **Timestamp Parsing:** Explicitly parse `Plant_1_Generation_Data.csv` using `format='%d-%m-%Y %H:%M'` before inner-joining with weather data on `DATE_TIME`.
4. **Missing Slots:** Drop missing 15-minute intervals rather than interpolating across multi-hour gaps.
5. **Partitioning & Zero Data Leakage:** Strictly use **chronological 70% train / 15% validation / 15% held-out test splits** (no random shuffling across timestamps). Fit all scalers (`StandardScaler`) ONLY on the training split.
6. **Single Verified ANN & Input Features (5):** One clean PyTorch MLP class `SolarBrain` (`5 -> 16 -> 16 -> 1`, 385 trainable parameters, ReLU, saved as `models/solar_ann_best.pt`) taking `IRRADIATION`, `AMBIENT_TEMPERATURE`, `MODULE_TEMPERATURE`, `hour_sin`, `hour_cos`, with a nighttime physics guard (`0.0 kW` when `IRRADIATION <= 1e-4`).
7. **Evaluation & Baselines:** Benchmark `SolarBrain` against **Persistence** (`P(t) = P(t - 1)`) and **Linear Regression** using **RMSE**, **MAE**, and **R²** on **BOTH** full-day and daytime-only (`IRRADIATION > 0`) held-out test slices, plus Plant 2 cross-plant error analysis — saved in `docs/model_evaluation.md` and `docs/figures/` for slides and final report.
8. **Finalized VOLTCAST 2-Tab Dashboard (`src/app/app.py`):** Clean **VOLTCAST** 2-tab UI: slider-only **Tab 1 (`Live Forecast`)** with dynamic time-synced pixel sky, smart hour-based sunlight caps (`Night Locked (0.00)` at night), amber sliders, NOCT card/toggle, collapsed `Check for Inverter Faults`, and always-visible 24h cycle curve; plus Gemini-style **Tab 2 (`AI Assistant`)** featuring an animated pixel robot landing view, rounded chat bar, `Analyze My Tab 1 Scenario` silent context bridge, `How it works` popover, non-blocking background execution across tab switches (`ThreadPoolExecutor` + `@st.fragment` poller), and live MCP + local ChromaDB RAG.
9. **Live MCP Bridge & Worldwide Geocoding:** `fetch_weather_forecast` resolves all-Malaysia and worldwide cities via Open-Meteo Geocoding (with built-in Malaysian city fallbacks) for the reference `29.15 MW` (22-inverter) Plant 1 scale, then estimates `MODULE_TEMPERATURE` via NOCT (`T_mod = T_amb + ((NOCT - 20) / 800) * G`) before invoking `SolarBrain`.
10. **Weekly Cadence:** Mandatory Wednesday progress updates (max 2 minutes, max 3 slides) every week from **9 Dec 2026** until **6 Jan 2027**.

## Non-Negotiable Rubric Rules
1. **Genuine Model Training (35 marks):** Must train our own ANN (PyTorch or TensorFlow/Keras MLP) on the prepared PV dataset. Never fake outputs or substitute an LLM/API call for the forecasting model.
2. **Zero Data Leakage (20 marks):** Strictly chronological splits; scalers fit on train only.
3. **Baselines & Error Analysis:** Benchmark against Persistence and Linear Regression; report RMSE, MAE, R², and failure analysis (cloud transients, nighttime zero-generation handling, sensor/inverter anomalies).
4. **Vibe-Coded Functional App (20 marks):** Must load our saved ANN weights and scaler to run real-time inference on unseen inputs (manual weather input + unseen test CSV upload).
5. **Agentic AI Bonus (+10 marks):**
   - **MCP (+3):** Real MCP-compatible Python server/client (`mcp` / `fastmcp`) exposing `fetch_weather_forecast`, `estimate_module_temp`, and `predict_pv_power`. Plain REST calls do not count as MCP.
   - **RAG (+3):** Local vector retrieval (ChromaDB/FAISS) over real solar PV O&M / inverter derating / Malaysian NEM tariff documents with explicit source citations.
   - **Agent Workflow (+4):** Multi-step goal-directed agent that selects MCP tools + queries RAG + logs verifiable execution traces.

## Engineering Guardrails
- Log every major milestone, experiment metric, and bug fix in `PROGRESS.md`.
- Keep all code modular, readable, and documented so every group member can defend it in live Q&A.
- Document all AI coding tools used for Vibe Coding disclosure.
