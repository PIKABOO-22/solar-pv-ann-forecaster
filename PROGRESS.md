# PROGRESS.md — SMJE 3203 AI Mini Project

## Project Milestone & Weekly Check-In Checklist
- [x] **Group Formation & Topic Approval** (Week 7: 23–27 Nov 2026) — Solar PV Power Generation Forecasting (ANN + Agentic AI Bonus; M1/M2/M3 roles locked)
- [x] **Workspace Setup & Initial EDA** (2026-12-08) — Folder structure, `.venv`, `src/model/eda.py`, `docs/eda_summary.md`, proposal DOCX & architecture diagram
- [x] **Local Zero-Leakage ANN Pipeline & Full Evaluation** (2026-12-16) — `prepare_data.py`, `train.py`, `predict.py`, `evaluate.py`, saved scalers/weights (`models/`), figures (`docs/figures/`), and `docs/model_evaluation.md`
- [x] **Vibe-Coded Streamlit Forecasting & Health Monitor App** (2026-12-16) — `.streamlit/config.toml`, `src/app/logic.py`, `src/app/app.py` (4 tabs wired to real PyTorch `SolarPowerPredictor`), and `tests/test_app_integration.py` (5/5 tests passing)
- [x] **Category 2 Agentic AI Bonus — Genuine MCP Client/Server + Local ChromaDB RAG + Multi-Step Tool Agent** (2026-12-16) — `data/knowledge_base/*.md`, `src/rag/retriever.py`, `src/mcp_server/solar_mcp_server.py` (5 MCP tools + `solar://model/metadata`), `src/agent/orchestrator.py`, live Tab 4 (`04 / Agentic Advisor`) in `src/app/app.py`, verified JSON traces in `docs/agent_traces/`, and `tests/test_agentic_pipeline.py` (9/9 total suite tests passing)
- [x] **Pixelated Solar Telemetry Dashboard Redesign & Live Browser Verification** (2026-12-17) — Redesigned `src/app/app.py`, `src/app/dark_figures.py`, and `.streamlit/config.toml` into the pixelated solar telemetry theme (`#151E29`, `#1F2D3D`, `#364B63`, `#F5B041`, `#E67E22`, `#5DADE2`, Silkscreen + Inter) with icon-only top navigation, smooth morph-in transitions, plain-English 4-tab layout, updated `src/agent/orchestrator.py` fallback handling, updated `tests/test_app_integration.py`, and verified end-to-end in live browser (0 console errors) & unit suite (9/9 passing)
- [x] **Single-Model & Clean 2-Tab Dashboard Simplification** (2026-12-24) — Consolidated neural network code to a single clean `SolarBrain` class (`5 -> 16 -> 16 -> 1`, 385 params) in `src/model/predict.py`, `src/model/train.py`, and `src/model/evaluate.py` (removed `SolarBrain_v2_wide` and obsolete checkpoints); streamlined `src/app/app.py` to 2 icon tabs (`Live Forecast` and `AI Assistant`); preserved Persistence + Linear baselines, Daytime-Only metrics, and Plant 2 error analysis in `docs/model_evaluation.md` & `docs/figures/`; updated tests and verified 9/9 passing with 0 live Gemini API calls
- [x] **VOLTCAST 2-Tab UI Merge, Gemini-Style AI Chat, Worldwide Open-Meteo Geocoding & Non-Blocking Background Execution** (2026-12-26) — Finalized **VOLTCAST** branding (`src/app/app.py`), slider-only Tab 1 (dynamic time-synced sky, smart hour-based sunlight caps + `Night Locked (0.00)`, NOCT card, collapsed `Check for Inverter Faults`, visible 24h curve, removed presets & CSV drawer), centered Gemini-style Tab 2 robot landing -> expanded chat (`How it works` popover, 4 quick questions including `Analyze My Tab 1 Scenario`), all-Malaysia & worldwide Open-Meteo geocoding (`src/mcp_server/solar_mcp_server.py`), silent Tab 1 context bridge, non-blocking `ThreadPoolExecutor` + `@st.fragment(run_every=0.6)` background polling across tab switches, and updated Markdown documentation + fresh `1440x900` screenshots
- [x] **Wednesday Check-In #1** (Wed, 9 Dec 2026 — 2 min / max 3 slides) — Confirmed title, verified EDA anomalies, system architecture
- [x] **Proposal Submission** (Thu, 10 Dec 2026, 11:59 PM — Week 9) — Final proposal document uploaded
- [x] **Wednesday Check-In #2** (Wed, 16 Dec 2026 — 2 min / max 3 slides) — Zero-leakage chronological splits, Persistence & Linear baselines, initial ANN loss curves
- [x] **Wednesday Check-In #3** (Wed, 23 Dec 2026 — 2 min / max 3 slides) — Tuned ANN test metrics (full-day vs. daytime-only), Plant 2 error analysis, saved model artifacts
- [ ] **Wednesday Check-In #4** (Wed, 30 Dec 2026 — 2 min / max 3 slides) — Working Vibe-Coded dashboard running live inference on unseen inputs/CSVs
- [ ] **Wednesday Check-In #5** (Wed, 6 Jan 2027 — 2 min / max 3 slides) — Working MCP server + RAG + Agent trace demo; end-to-end testing & Q&A rehearsal
- [ ] **Project Presentation & Live Demonstration** (Tue, 12 Jan 2027, 9:00–11:00 AM — Week 14) — Unseen-data inference, model defense, Agentic AI bonus demo
- [ ] **Final Technical Report Submission** (Thu, 25 Feb 2027, 11:59 PM) — 10–15 page PDF report, code repo, trained weights, training logs, data dictionary, agent traces

---

## Activity Log

### 2026-12-08 — Step 1: Workspace Setup, Initial EDA & Proposal Packaging (Completed)
- **Folder Structure:** Organized project root into `docs/`, `data/raw/`, `data/processed/`, `notebooks/`, `models/`, `src/model/`, `src/mcp_server/`, `src/rag/`, and `src/app/`. Moved raw CSVs to `data/raw/` and course rubrics/guidelines to `docs/`. Added `.gitignore`.
- **Course & Rubric Review:** Verified all mandatory rules in `PROJECT_CONTEXT.md`, `docs/SMJE3203_AI_Mini_Project_Assessment_Rubrics_2026_2027.pdf`, and `docs/SMJE3203_AI_Mini_Project_Vibe_Coding_2026_2027.docx`.
- **Environment Setup:** Created `.venv` (Python 3.12.10) with `requirements.txt` (`pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`).
- **EDA Script & Report:** Created `src/model/eda.py` and generated `docs/eda_summary.md`.
- **Proposal & Architecture Diagram:** Generated `docs/system_architecture_diagram.png` and converted `docs/smje_3203_mini_project_proposal.md` to `docs/smje_3203_mini_project_proposal.docx`.
- **Technical Decisions Locked:** Updated `PROJECT_CONTEXT.md` with 3-member roles, Plant 1 `AC_POWER` primary target, Plant 2 stress-test role, explicit `DD-MM-YYYY HH:MM` parsing, drop-missing-slots policy, 70/15/15 chronological split, 5 input features, full-day + daytime-only evaluation, NOCT MCP bridge, and Wednesday check-in cadence.

#### Key EDA Findings
1. **Dataset Sizes & Date Range:** All four files span `2020-05-15 00:00:00` to `2020-06-17 23:45:00` (3,264 expected 15-min slots):
   - `Plant_1_Generation_Data.csv`: 68,778 rows, 22 inverters (`SOURCE_KEY`), 3,158 unique timestamps (106 missing 15-min slots).
   - `Plant_1_Weather_Sensor_Data.csv`: 3,182 rows, 1 sensor, 3,182 unique timestamps (82 missing 15-min slots).
   - `Plant_2_Generation_Data.csv`: 67,698 rows, 22 inverters (`SOURCE_KEY`), 3,259 unique timestamps (5 missing 15-min slots).
   - `Plant_2_Weather_Sensor_Data.csv`: 3,259 rows, 1 sensor, 3,259 unique timestamps (5 missing 15-min slots).
2. **Timestamp Format Mismatch:** `Plant_1_Generation_Data.csv` uses `DD-MM-YYYY HH:MM` (`15-05-2020 00:00`), whereas the other three CSVs use `YYYY-MM-DD HH:MM:SS`. Explicit format parsing is required.
3. **Data Quality:** Zero NaN values and zero duplicate `(DATE_TIME, SOURCE_KEY)` pairs across all four files. Nighttime zero values account for ~46.5% (Plant 1) and ~52.7% (Plant 2) of generation records, and ~44.8% / ~42.9% of irradiation records.
4. **DC/AC Scaling Anomaly:** In Plant 1 (`AC_POWER > 0`), the median `DC_POWER / AC_POWER` ratio is **10.2202** (max DC = 14,471.13 vs. max AC = 1,410.95), indicating a ~10× unit scaling difference compared to Plant 2 where median `DC_POWER / AC_POWER` is **1.0220** (max DC = 1,420.93 vs. max AC = 1,385.42).
5. **Generation + Weather Merge Check:**
   - **Plant 1:** 3,157 common timestamps (1 generation-only timestamp = 4 inverter rows dropped; 25 weather-only timestamps dropped), yielding 68,774 inverter-level rows or 3,157 plant-aggregated rows (mean plant `AC_POWER` = 6,704.83, max = 29,150.21).
   - **Plant 2:** 3,259 common timestamps (0 dropped rows on inner join), yielding 67,698 inverter-level rows or 3,259 plant-aggregated rows (mean plant `AC_POWER` = 5,011.97, max = 25,979.76; lower mean reflects partial inverter availability/outages).

---

### 2026-12-16 — Step 2: Colab v1 Prototype Audit & Local v2 Reproducible ML Pipeline (Completed)
- **Team & Environment Update:** Recorded Group 4 members (**Loo Jia Jun**, **Kok Kar Leong**, **Boey Zhong Han**) in `PROJECT_CONTEXT.md`. Updated `.venv` and `requirements.txt` with `torch` and `joblib`.
- **Logged Google Colab v1 Prototype Baseline (4 Features: `IRRADIATION`, `AMBIENT_TEMPERATURE`, `MODULE_TEMPERATURE`, raw integer `HOUR`):**
  - *Linear Regression (v1):* MAE = `467.7 kW` | RMSE = `764.9 kW` | $R^2$ = `0.9913`
  - *SolarBrain v1 MLP (`4 -> 16 -> 16 -> 1`, fixed Epoch 60):* MAE = `290.9 kW` | RMSE = `489.6 kW` | $R^2$ = `0.9965`
  - *Identified v1 Limitations:* Predicted `61–91 kW` ghost output at night (`IRRADIATION == 0`), used discontinuous raw integer `HOUR`, saved Epoch 60 instead of lowest validation-loss checkpoint, and lacked Persistence baseline, daytime-only slice metrics, and Plant 2 cross-plant stress analysis.
- **Zero-Leakage Data Preparation (`src/model/prepare_data.py`):**
  - Loaded local raw CSVs from `data/raw/` (no `kagglehub`), explicitly parsed `Plant_1_Generation_Data.csv` with `format="%d-%m-%Y %H:%M"`, summed `AC_POWER` across 22 inverters per `DATE_TIME`, merged with weather sensors, and engineered 5 features (`IRRADIATION`, `AMBIENT_TEMPERATURE`, `MODULE_TEMPERATURE`, `hour_sin`, `hour_cos` from fractional `hour + minute/60`).
  - Verified strictly chronological, non-overlapping 70% / 15% / 15% Plant 1 splits:
    - `data/processed/train.csv`: **2,209 rows** (`69.97%`, `2020-05-15 00:00:00` → `2020-06-08 02:15:00`)
    - `data/processed/val.csv`: **474 rows** (`15.01%`, `2020-06-08 02:30:00` → `2020-06-13 00:45:00`)
    - `data/processed/test_unseen.csv`: **474 rows** (`15.01%`, `2020-06-13 01:00:00` → `2020-06-17 23:45:00`)
  - Prepared `data/processed/plant2_eval.csv` (**3,259 rows**, `1,862` daytime rows) with active-inverter counts for cross-plant dropout analysis.
- **Model Training, Validation Checkpointing & Physics Guard (`src/model/train.py`, `src/model/predict.py`):**
  - Fit `StandardScaler` on `train.csv` ONLY (`models/x_scaler.joblib`, `models/y_scaler.joblib`) with fixed seed (`SEED = 42`).
  - Implemented physics-based inference guard (`AC_POWER >= 0.0` and `AC_POWER = 0.0` when `IRRADIATION <= 1e-4`), eliminating nighttime ghost predictions (`0.0000 kW` max night error across all 215 nighttime test slots).
  - Trained and compared `SolarBrain_v1_compact` (`5 -> 16 -> 16 -> 1`, 385 params, best Val Epoch `217`, `Val RMSE = 417.87 kW`) vs. `SolarBrain_v2_wide` (`5 -> 64 -> 32 -> 16 -> 1`, Dropout `0.1`, 3,009 params, best Val Epoch `19`, `Val RMSE = 524.45 kW`).
  - Promoted validation winner **`SolarBrain_v1_compact`** to `models/solar_ann_best.pt` + `models/model_config.json`, and verified exact parity via reusable `SolarPowerPredictor` in `src/model/predict.py`.
- **Full Evaluation, Plant 2 Stress Test & Report Figures (`src/model/evaluate.py`, `docs/model_evaluation.md`):**
  - **Plant 1 Test — Full-Day (`n = 474`):**
    - Persistence `P(t-1)`: MAE `1,218.70 kW` | RMSE `2,325.33 kW` | $R^2$ `0.9200`
    - Linear Regression: MAE `448.03 kW` | RMSE `686.68 kW` | $R^2$ `0.9930`
    - **SolarBrain v1 Compact (Winner):** MAE **`232.76 kW`** | RMSE **`481.45 kW`** | $R^2$ **`0.9966`** (**-79.30% RMSE vs. Persistence**, **-29.89% RMSE vs. Linear**, **-20.0% MAE vs. Colab v1**)
    - SolarBrain v2 Wide: MAE `334.18 kW` | RMSE `620.95 kW` | $R^2$ `0.9943`
  - **Plant 1 Test — Daytime-Only (`IRRADIATION > 0`, `n = 263`):**
    - Persistence `P(t-1)`: MAE `2,196.45 kW` | RMSE `3,121.74 kW` | $R^2$ `0.8456`
    - Linear Regression: MAE `673.47 kW` | RMSE `905.79 kW` | $R^2$ `0.9870`
    - **SolarBrain v1 Compact (Winner):** MAE **`419.49 kW`** | RMSE **`646.35 kW`** | $R^2$ **`0.9934`** (**-79.30% RMSE vs. Persistence**, **-28.64% RMSE vs. Linear**)
    - SolarBrain v2 Wide: MAE `602.29 kW` | RMSE `833.61 kW` | $R^2$ `0.9890`
  - **Plant 2 Cross-Plant Stress Test (`n = 3,259` Full-Day / `n = 1,862` Daytime):**
    - Winner Full-Day MAE `1,872.65 kW` (RMSE `4,279.45 kW`, $R^2$ `0.5410`); Daytime MAE `3,277.63 kW`.
    - Stratified daytime dropout diagnosis showed **MAE = `754.60 kW`** during healthy 22/22-inverter operation (`862` slots) vs. **`6,146.08 kW`** during partial 1–21 inverter dropouts (`859` slots) and **`1,226.84 kW`** (RMSE `4,820.62 kW`) during 0/22 full daytime outages (`141` slots), proving the model acts as a calibrated expected-power digital twin for O&M fault detection.
  - Generated 300-DPI figures in `docs/figures/`: `loss_curves.png`, `actual_vs_predicted_test.png`, and `error_analysis_residuals.png`.

---

### 2026-12-16 — Step 3: Vibe-Coded Streamlit Forecasting Dashboard & Automated Verification (Completed)
- **Dependencies & Dark Minimalist Theme:**
  - Added `streamlit` (`1.68.0`) and `plotly` (`7.2.0`) to `.venv` and `requirements.txt`.
  - Created `.streamlit/config.toml` with high-contrast charcoal/black background (`#0E1117`), surface (`#161B22`), crisp white text (`#F8FAFC`), and signal orange primary accent (`#FF5A1F`).
- **4-Tab Interactive Streamlit Dashboard (`src/app/app.py` + `src/app/logic.py`):**
  - Strictly imports and invokes our trained PyTorch `SolarPowerPredictor` (`models/solar_ann_best.pt`, `models/x_scaler.joblib`, `models/y_scaler.joblib`) with zero mocked outputs.
  - **Tab 1 — Live What-If Forecaster & Health Monitor:** Interactive controls for `Time of Day` (`00:00–23:45` in 15-min steps), `IRRADIATION` (`0.00–1.30 kW/m²`), `AMBIENT_TEMPERATURE` (`15–45 °C`), `MODULE_TEMPERATURE` (`15–75 °C`), **"Auto-estimate Module Temp (NOCT Physics)"** toggle, live KPI cards (`Predicted AC Power`, `% of 29,150 kW Peak Capacity`, `Nighttime Physics Guard` status), optional **Observed Actual AC Power (kW)** digital-twin fault detector (`>15%` daytime underperformance alert + lost capacity estimate), and an interactive Plotly **24-Hour Simulated Diurnal Power Curve**.
  - **Tab 2 — Unseen CSV Batch Evaluator (Live Demo Tab):** Supports custom unseen CSV uploads plus 1-click demo loaders for `data/processed/test_unseen.csv` (`474` rows) and `data/processed/plant2_eval.csv` (`3,259` rows); computes **Full-Day** and **Daytime-Only (`IRRADIATION > 0`)** MAE, RMSE, and $R^2$, renders an interactive Plotly Actual-vs-Predicted time-series overlay, lists detected `>15%` daytime underperformance alerts (`IRRADIATION > 0.1`), and exports scored CSV results.
  - **Tab 3 — Model Evidence & Diagnostics:** Presents the verified benchmark comparison table, renders `loss_curves.png`, `actual_vs_predicted_test.png`, and `error_analysis_residuals.png` with engineering takeaways, and displays a transparent **Model & Vibe-Coding Verification** audit card.
  - **Tab 4 — Agentic AI Advisor (Preview):** Outlines the upcoming Category 2 Bonus Track architecture (Real MCP Server + Local Vector RAG + Goal-Directed Agent with auditable traces).
- **Automated Verification & Live Launch Check (`tests/test_app_integration.py`):**
  - Executed `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` — **5/5 tests PASSED (`OK` in 1.84s)**:
    1. Clean loading of `SolarPowerPredictor` and exact `0.0 kW` nighttime output across multiple hours/temperatures.
    2. Strictly monotonic daytime irradiance response and non-negative predictions across extreme temperature bounds (`15–75 °C`).
    3. Exact reproduction of verified `test_unseen.csv` metrics (`Full-Day RMSE = 481.45 kW`, $R^2 = 0.9966$; `Daytime RMSE = 646.35 kW`, $R^2 = 0.9934`).
    4. Accurate `>15%` daytime inverter-dropout maintenance alerting with zero nighttime false triggers.
    5. Headless Streamlit `AppTest` rendering of all 4 tabs in `src/app/app.py` with zero runtime exceptions.
  - Verified live HTTP startup of `streamlit run src/app/app.py` (`/_stcore/health` = `200 ok`).
  - **Launch Command:** `.\.venv\Scripts\streamlit.exe run src/app/app.py` (or activate `.venv` and run `streamlit run src/app/app.py`).

---

### 2026-12-16 — Step 4: Category 2 Agentic AI Bonus (Genuine MCP + Local RAG + Multi-Step Agent) & Live Tab 4 (Completed)
- **Dependencies & Ignore Rules:**
  - Added and installed `mcp` (`2.3.0`), `google-genai` (`3.10.0`), `python-dotenv` (`1.2.4`), `httpx` (`0.29.0`), and `chromadb` (`1.5.9` + `onnxruntime` `1.32.0`) into `.venv` and updated `requirements.txt`.
  - Added `data/chroma_db/` to `.gitignore`.
- **Local RAG Knowledge Base & Persistent ChromaDB Retriever (`data/knowledge_base/`, `src/rag/retriever.py`):**
  - Authored 3 structured, source-attributed engineering reference documents (`13` indexed sections total):
    1. `data/knowledge_base/01_pv_inverter_om_troubleshooting.md`: `>15%` digital-twin deficit thresholds, 22-inverter offline estimation, DC combiner fuses, string `V_oc`/`I_sc` & MC4 IR checks, inverter derating/clipping/grid trips, PID/soiling checklist, and AC-first Lockout-Tagout (LOTO) isolation steps.
    2. `data/knowledge_base/02_thermal_derating_noct_physics.md`: c-Si temperature coefficient (`-0.35%` to `-0.45%/°C` above `25°C` STC), NOCT bridge formula (`T_mod = T_amb + ((NOCT - 20)/800) * G_wm2`), cloud-edge enhancement spikes, and nighttime zero-generation physics guard.
    3. `data/knowledge_base/03_malaysia_solar_atap_nem_dispatch.md`: Malaysia Solar ATAP (effective 1 Jan 2026, replacing legacy NEM 3.0 which closed 30 Jun 2025), self-consumption priority, monthly credit expiry (no rollover), residential TNB Energy Charge offset (`RM 0.27/kWh` up to `1,500 kWh`; `RM 0.37/kWh` above), C&I exports at System Marginal Price (SMP), and daytime load-shifting / BESS dispatch strategy.
  - Built `src/rag/retriever.py` indexing section chunks into persistent local `data/chroma_db/` using local CPU ONNX `all-MiniLM-L6-v2` embeddings (384-dim, zero paid API keys, compatible with `tokenizers 1.x` and offline operation) with cosine similarity scoring and structured `source_file`, `section`, `score`, and `excerpt` output.
- **Genuine MCP Stdio Server (`src/mcp_server/solar_mcp_server.py`):**
  - Built a real stdio JSON-RPC 2.0 MCP server (compatible with both `mcp.server.fastmcp.FastMCP` and `mcp 2.x` `MCPServer`, routing all logs strictly to `stderr` so `stdout` framing stays clean) exposing 5 tools + 1 resource:
    - `fetch_weather_forecast` (live Open-Meteo `shortwave_radiation` + `temperature_2m` with clean offline error handling)
    - `estimate_module_temp` (NOCT equation returning `T_mod` and `ΔT`)
    - `predict_pv_power` (imports and runs our real trained PyTorch `SolarPowerPredictor` from `models/solar_ann_best.pt` with nighttime zero-generation guard)
    - `check_inverter_health` (reuses `evaluate_maintenance_alert` for `>15%` digital-twin dropout flagging)
    - `search_solar_knowledge_base` (queries persistent local ChromaDB RAG)
    - Resource `solar://model/metadata` (returns verified JSON metadata of `SolarBrain_v1_compact`: `5 -> 16 -> 16 -> 1`, `385` params, Test RMSE `481.45 kW`, Test $R^2$ `0.9966`)
- **Multi-Step Tool-Using Agent & MCP Client (`src/agent/orchestrator.py`):**
  - Connects via genuine `mcp.client.stdio` (`StdioServerParameters` + `ClientSession`) using `sys.executable`, dynamically discovers all 5 tools via `session.list_tools()`, and reads `solar://model/metadata`.
  - Runs a bounded multi-step tool loop (`max_steps = 6`) via `google-genai` (`gemini-4-hydrogen` primary with `ThinkingLevel.LOW`, automatic fallback to `gemini-3.8-flash`) plus a **Deterministic Safe-Fallback Planner** (`mode: "deterministic_mcp_fallback"`) executing the exact same real MCP Client → MCP Server stdio tool calls and ChromaDB RAG queries whenever `GEMINI_API_KEY` is missing or the API returns HTTP 429/503/504/network errors.
  - Uses a dedicated thread + Windows `ProactorEventLoop` wrapper (`run_agent_sync`) for conflict-free execution inside Streamlit on Windows.
  - Verified and saved auditable JSON execution traces in `docs/agent_traces/`, including live `gemini_agent` (`gemini-4-hydrogen`) autonomous multi-step tool execution + self-correction (`20261216_191709_demo_02_gemini_live_dropout.json`) and full 3-scenario MCP traces (`demo_01_kl_forecast_atap`, `demo_02_inverter_dropout_om`, `demo_03_thermal_derating_physics`).
- **Live Tab 4 Integration (`src/app/app.py`):**
  - Replaced Tab 4 Preview with live `04 / Agentic Advisor` matching the monochrome dark telemetry theme (`#0A0C10`, `#12151B`, `#1E242E`, `#FF5A1F`, zero emojis), featuring 3 one-click scenario presets, free-text query box, **Run Agent** and **Verify MCP Handshake** controls, live MCP/mode status strip, **(A) Cited Engineering Response**, **(B) Retrieved RAG Sources table**, and **(C) Expandable Auditable MCP Execution Trace + Download Trace JSON**.
  - Left `src/model/predict.py`, `models/`, and Tabs 1–3 completely untouched and intact.
- **Automated Verification (`tests/test_agentic_pipeline.py` + `tests/test_app_integration.py`):**
  - Executed `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` — **9/9 tests PASSED (`OK` in 24.81s, zero warnings)**:
    1. Real MCP stdio handshake discovers all 5 tools and reads `solar://model/metadata`.
    2. `predict_pv_power` over MCP matches `SolarPowerPredictor` exactly (`24,222.97 kW` at `13:30`, `0.87 kW/m²`, `31°C/57°C`) and returns exact `0.0 kW` at nighttime (`02:15`, guard active).
    3. Local ChromaDB RAG retrieves source-traceable chunks for O&M dropout (`01_pv_inverter_om_troubleshooting.md`), Malaysia Solar ATAP (`03_malaysia_solar_atap_nem_dispatch.md`), and thermal derating (`02_thermal_derating_noct_physics.md`).
    4. End-to-end orchestrator completes multi-step MCP execution + RAG retrieval and saves verified JSON traces in `docs/agent_traces/`.
    5. All 5 pre-existing `tests/test_app_integration.py` tests (including headless Streamlit `AppTest` across all 4 tabs) remain green.

---

### 2026-12-17 — Step 5: Pixelated Solar Telemetry UI Redesign & Live Browser Verification (Completed)
- **Theme & Typography (`.streamlit/config.toml`, `src/app/app.py`, `src/app/dark_figures.py`):**
  - Switched palette to Pixelated Solar Telemetry: canvas `#151E29`, pixel-bordered cards `#1F2D3D` (`2px solid #364B63` + stepped shadows), Solar Gold `#F5B041`, Warm Amber `#E67E22`, Sky Blue `#5DADE2`, and crisp `#F4F6F8` / `#9FB3C8` text.
  - Loaded Google Fonts `'Silkscreen'` (headers, KPI numbers, card titles) paired with `'Inter'` (body text, tables, sliders, and AI assistant answers).
- **Minimal Icon-Only Top Bar & Smooth Transitions:**
  - Replaced Streamlit's default header and `st.tabs` with a custom top navigation bar backed by `st.session_state.active_tab`: `40x40px` pixel solar+sun icon on the left, 4 centered square icon-only pixel SVG buttons (`Live Forecast`, `Test on Real Data`, `Model Accuracy`, `AI Assistant`) with hover tooltips and Solar Gold active glow, and an uncluttered empty right side.
  - Added keyed tab containers with CSS `@keyframes tabMorphIn` (`0.28s cubic-bezier(0.22, 1, 0.36, 1)`) for smooth fade-and-scale transitions between tabs.
- **Plain-English 4-Tab Redesign (All ML/MCP/RAG Core Files Untouched):**
  - **Tab 1 — Live Forecast:** 2-column split matching the mockup. Left column features automatic `src/app/assets/solar_day.png` / `solar_night.png` support with a built-in dynamic pixel-art SVG solar farm scene (sunny day, hot afternoon, cloudy daylight, starry night, and fault indicators), 2 live floating readout pills (`Output` and `Sunlight`), and 4 preset buttons (`Clear Noon`, `High Heat`, `Night`, `Dropout`). Right column houses `Predicted Power` and `Panel Temp & Status` pixel cards, `Time`, `Sunlight`, and `Air Temp` slider cards, `Auto-calculate panel temp` toggle, collapsed `Check for Inverter Faults` expander, and a stepped Solar Gold `24-Hour Cycle Curve`.
  - **Tab 2 — Test on Real Data:** Full-width CSV uploader, `Load Plant 1 Test Days` / `Load Plant 2 Fault Test` sample buttons, `Download Results`, 4 equal-height plain-English KPI cards (`Daytime Error (RMSE)`, `Accuracy Score (R²)`, `Fault Alerts (>15% Drop)`, `Total Energy (MWh)`), quiet Full-Day summary line, Sky Blue vs. Solar Gold interactive chart with Amber fault markers, and full-width Fault Alerts table.
  - **Tab 3 — Model Accuracy:** Clean 4-row, 9-column model comparison table with zero clipping, 1-sentence plain-English takeaway, 3 diagnostic Plotly charts restyled in `#1F2D3D` pixel-slate colors with zero title/legend/colorbar overlap, and collapsed `Technical Verification & Zero-Leakage Details` expander.
  - **Tab 4 — AI Assistant:** Minimal screen with 3 quick-question buttons (`KL Live 6-Hr Forecast`, `Diagnose Inverter Fault`, `High Heat Impact`), question input, Solar Gold `Ask Assistant` button, cited answer card, compact `Sources Used` list, full-width collapsed `View Agent Tool Steps & MCP Trace` + `Download Trace JSON`, and collapsed `How This Assistant Works (MCP + RAG)` expander containing `Verify MCP Handshake`.
  - **Gemini Fallback Polish (`src/agent/orchestrator.py`):** Added config fallback handling (`thinking_config` guard), per-model error summaries, and snappier `15s` failover across `gemini-4-hydrogen -> gemini-3.8-flash -> deterministic MCP fallback`.
- **Automated & Live Browser Verification:**
  - Updated `tests/test_app_integration.py` to test the new `active_tab` navigation buttons and Tab 1 presets (`Night` and `Dropout`); ran `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` — **9/9 tests PASSED (`OK`)**.
  - Conducted live browser verification at `1440x900` on `http://localhost:8501` across all 4 tabs, all 4 presets, Sunlight slider updates, Plant 1/Plant 2 loaders, Model Accuracy table & charts, MCP Handshake (`5` tools discovered), and `Diagnose Inverter Fault` end-to-end execution; caught and resolved SVG markdown-indentation rendering, container width/centering, KPI/table wrapping, Chart 3 colorbar/x-label spacing, and trace expander width, confirming **0 browser console errors**.

---

### 2026-12-24 — Step 6: Single-Model (`SolarBrain`) & Clean 2-Tab Dashboard Simplification (Completed)
- **Single-Model Cleanup (`src/model/predict.py`, `src/model/train.py`, `src/model/evaluate.py`, `models/`):**
  - Replaced `SolarMLP` and removed `SolarBrain_v2_wide` completely so there is only ONE clean, well-commented neural network class: **`SolarBrain`** (`5 -> 16 -> 16 -> 1`, `385` trainable parameters, ReLU activations, cyclical `hour_sin`/`hour_cos`, nighttime physics guard).
  - Re-ran `src/model/train.py` and `src/model/evaluate.py`, reproducing exact verified metrics: Best Epoch `217/257`, Val RMSE `417.87 kW`, Plant 1 Full-Day Test MAE `232.76 kW` / RMSE `481.45 kW` / $R^2$ `0.9966`, Daytime-Only Test MAE `419.49 kW` / RMSE `646.35 kW` / $R^2$ `0.9934`, and `0.0000 kW` nighttime max error.
  - Kept Persistence + Linear Regression baselines, Daytime-Only metrics, and Plant 2 cross-plant error analysis in `docs/model_evaluation.md` and `docs/figures/` (`loss_curves.png`, `actual_vs_predicted_test.png`, `error_analysis_residuals.png`).
  - Removed obsolete `models/solar_ann_v1_compact.pt`, `models/solar_ann_v2_wide.pt`, and `src/app/dark_figures.py` so `models/` holds only `solar_ann_best.pt`, train-only scalers (`x_scaler.joblib`, `y_scaler.joblib`), `linear_baseline.joblib`, `model_config.json`, and `training_history.json`.
- **Streamlined 2-Tab Dashboard (`src/app/app.py`):**
  - Preserved the Pixelated Solar theme (`Oxanium`/`JetBrains Mono` numbers, dynamic Day/Heat/Night/Dropout themes + radial ripple transition, plain-English labels).
  - Simplified the top navigation bar to **2** centered icon buttons: Sun -> `Live Forecast` and Robot -> `AI Assistant` (pixel sun app icon on left, empty right), completely removing the old `Test on Real Data` and `Model Accuracy` tabs.
  - Kept the exact 2-column `Live Forecast` layout and added ONE collapsed-by-default bottom drawer: **`Batch Test on Unseen CSV (Optional Demo Tool)`** containing CSV uploader, `Load Plant 1 Unseen Test` and `Load Plant 2 Fault Test` sample buttons, compact 4-stat summary (`Daytime RMSE`, `Accuracy R²`, `Fault Alerts (>15%)`, `Predicted Energy`), Actual vs. Predicted Plotly chart, compact Fault Alerts table (when alerts exist), and `Download Results CSV` button.
  - Preserved the minimal `AI Assistant` tab (3 quick questions, input box, `Ask Assistant`, cited answer with friendly guide titles, `Sources Used`, collapsed MCP trace + Download JSON, and collapsed `How This Assistant Works (MCP + RAG)` with `Verify MCP Handshake`).
- **Automated Verification (`tests/test_app_integration.py`, `tests/test_agentic_pipeline.py`):**
  - Updated tests to enforce the single-model `SolarBrain` contract and 2-tab layout (including Tab 1 CSV drawer sample loaders) while keeping live Gemini disabled (`force_fallback=True`, **0 Gemini API calls**).
  - Executed `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` — **9/9 tests PASSED (`OK` in 28.39s)**.

---

### 2026-12-26 — Step 7: Final VOLTCAST 2-Tab UI, Worldwide Geocoding & Non-Blocking Chat (Completed)
- **VOLTCAST Slider-Only Tab 1 (`src/app/app.py`):**
  - Finalized `VOLTCAST` branding, dynamic time-synced pixel sky & solar farm scene, smart hour-based sunlight caps (`Max X.XX kW/m²` by day, `Night Locked (0.00)` at night), amber sliders, NOCT auto panel-temp card/toggle, collapsed `Check for Inverter Faults` expander, dynamic Day/Heat/Night/Fault themes, and always-visible 24-hour cycle curve (removing old presets and the bottom CSV drawer for a focused operator interface).
- **Gemini-Style Tab 2 AI Assistant & Background Execution (`src/app/app.py`, `src/mcp_server/solar_mcp_server.py`):**
  - Upgraded Tab 2 to a centered Landing view (animated theme-synced pixel robot above rounded pill chat bar, 4 quick questions including `Live 6-Hr Forecast (Any City / KL)` and `Analyze My Tab 1 Scenario`, top-right `How it works` popover with `Verify MCP Handshake`) that expands smoothly into a multi-turn chat view with friendly guide titles and collapsed `Sources Used` / `MCP Tool Steps & Trace` drawers.
  - Added silent live Tab 1 context bridging so `Analyze My Tab 1 Scenario` inspects the exact current slider values and prediction.
  - Added **all-Malaysia & worldwide Open-Meteo geocoding** (plus built-in Malaysian city coordinate fallbacks) in `src/mcp_server/solar_mcp_server.py`, scaling forecasts to the reference `29.15 MW` (22-inverter) Plant 1 plant capacity.
  - Added **non-blocking background execution** (`ThreadPoolExecutor` + `@st.fragment(run_every=0.6)` poller) so users can switch between Tab 1 and Tab 2 while the MCP agent runs.
- **Documentation & Fresh Screenshots:**
  - Deleted obsolete `tab1_csv_drawer.png` and old `tab2_ai_assistant.png`, captured 4 fresh `1440x900` HiDPI screenshots (`tab1_live_day.png`, `tab1_live_night.png`, `tab2_landing.png`, `tab2_chat_expanded.png`) in `docs/guide_images/` with 0 Gemini API calls, and synchronized `README.md`, `docs/Project_Plain_English_Guide.md`, `docs/Teammate_Setup_Guide.md`, `PROGRESS.md`, and `PROJECT_CONTEXT.md`.

### 2026-12-28 — Step 8: 2-Layer Solar/Energy Domain Scope Guardrail (Completed)
- **Guardrail Implementation (`src/agent/orchestrator.py`, `src/app/app.py`):**
  - Added Layer 1 fast local classifier (`classify_query_scope`) before MCP stdio spawn / Gemini invocation, returning standardized `OUT_OF_SCOPE_REPLY` for off-topic prompts and concise `GREETING_REPLY` for short greetings (`mode: "scope_guardrail"`, `model_used: "domain_guardrail"`, `0` tool calls, `0` Gemini calls).
  - Strengthened Layer 2 Gemini `SYSTEM_INSTRUCTION` with a strict domain boundary rule prohibiting MCP tool calls and off-topic answers.
  - Updated Tab 2 message cards in `src/app/app.py` to display a clean `Domain Guardrail · Solar & Energy Only` badge, hide empty `Sources Used (0)` / `MCP Tool Steps` drawers, and preserve any previously verified MCP handshake state.
- **Verification (`tests/test_agentic_pipeline.py`):**
  - Added `test_6_domain_scope_guardrail_blocks_offtopic_and_allows_in_scope` confirming off-topic prompts are blocked with 0 tool calls and valid solar/ATAP/Tab 1 queries continue through MCP + RAG; verified via `python -m unittest discover -s tests -v` (11/11 passing, 0 live Gemini API calls).
