# VOLTCAST Dashboard — Plain-English Vibe-Coding Study Guide

**Course:** SMJE 3203 Artificial Intelligence (MJIIT, UTM · Sem I 2026/2027) · **Group 4**  
**Goal:** Explain, verify, and demonstrate our 2-tab **VOLTCAST** dashboard (`src/app/app.py`) in plain English—no AI or web-coding background needed.

---

## 1. The 30-Second Big Picture (How Everything Connects)

![System overview flowchart](guide_images/diagram_system_overview.png)
*Our local PyTorch model computes every kilowatt forecast, while optional Gemini only coordinates Tab 2 tools and manuals.*

Picture **VOLTCAST** like a small restaurant:

| Analogy | Real File / Folder | Job |
| :--- | :--- | :--- |
| **Front counter & menu** | `src/app/app.py` | Screen you click—sliders, dynamic sky art, charts, and chat box. |
| **Head chef (100% of math)** | `src/model/predict.py` + `models/solar_ann_best.pt` | Local PyTorch **`SolarBrain`** model turning weather into kW predictions. |
| **Kitchen toolbox (5 tools)** | `src/mcp_server/solar_mcp_server.py` | Live weather, panel heat, power math, fault checks, and guide search. |
| **Open-book binders** | `src/rag/retriever.py` + `data/knowledge_base/` | Three solar engineering guides searched locally for cited answers. |

> **Golden Rule:** **Gemini NEVER predicts solar power.** Our local PyTorch **`SolarBrain`** (`5 → 16 → 16 → 1`, `385` knobs) calculates **100%** of the kW values—offline in Tab 1. Gemini only acts as a waiter inside Tab 2 who calls tools, reads the binders, and summarizes verified outputs.

---

## 2. How the Streamlit Code Works (`src/app/app.py` & `src/app/logic.py`)

![Streamlit lifecycle diagram](guide_images/diagram_streamlit_lifecycle.png)
*Four helpers keep Streamlit fast, protect slider state across tabs, and run Tab 2 in the background without freezing Tab 1.*

- **Top-to-bottom rerun:** Every click or slider drag makes Streamlit re-run `app.py` from line 1. Four helpers keep that instant and bug-free:
- **Load once (`@st.cache_resource`):** Like keeping pots on the stove instead of buying a new stove per order. `get_cached_predictor()` loads `models/solar_ann_best.pt` and scalers once at startup; `get_agent_executor()` keeps a 2-worker background thread pool alive:

```python
@st.cache_resource
def get_cached_predictor() -> SolarPowerPredictor:
    return load_predictor(MODELS_DIR)

@st.cache_resource
def get_agent_executor() -> concurrent.futures.ThreadPoolExecutor:
    return concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="voltcast-ai")
```

- **Short-term memory (`st.session_state`):** A sticky-note pad surviving every rerun. Tab 1 saves slider values in non-widget `saved_*` keys (`saved_time_str`, `saved_irrad`, `saved_air_temp`, `saved_noct_auto`, `saved_manual_panel_temp`, `saved_fault_check`, `saved_actual_kw`) and restores them before rendering—so switching tabs **never resets sliders to `00:00`**. Tab 2 stores `chat_messages` and `prev_theme` here too.
- **Single-slot workspace (`st.empty()`):** `main()` draws the active tab inside one shared `workspace_slot = st.empty()`. Switching tabs clears it first so zero "ghost" widgets remain.
- **Background chat (`ThreadPoolExecutor` + `@st.fragment`):** `start_agent_job()` sends Tab 2 work to the background thread (`_run_agent_background_job()`, making zero Streamlit calls). A lightweight Tab 2 poller checks every `0.6s` and refreshes once complete—letting you switch back to Tab 1 and drag sliders freely mid-query:

```python
@st.fragment(run_every=0.6)
def _poll_active_agent_job() -> None:
    if collect_completed_agent_job():
        st.rerun(scope="app")
```

- **Dynamic visuals & theme ripple:** `compute_live_operating_state()` selects `day`, `heat` (air ≥ `35 °C` or panel ≥ `60 °C`), `night`, or `dropout` (`>15%` fault). On any theme change, `theme_ripple_id` triggers a smooth radial color ripple while `build_solar_scene_svg()` updates the pixel sky, sun, moon, and clouds.

---

## 3. Tab 1 — Live Forecast (Controls + Model Integration)

![VOLTCAST Tab 1 daytime forecast](guide_images/tab1_live_day.png)
*Tab 1 at `12:30` shows `SolarBrain` predicting `25,327.8 kW` (`86.9%` of the `29.15 MW` reference plant) in the warm Day theme.*

![VOLTCAST Tab 1 night standby](guide_images/tab1_live_night.png)
*Tab 1 at `03:00` locks sunlight to `0.00`, triggers starry Night Standby, and outputs exact `0.0 kW` with the `03:00` curve marker.*

| Control | What It Does & Why |
| :--- | :--- |
| **`Time of Day`** | Picks a 15-minute slot (`00:00–23:45`) and updates clear-sky sunlight limits (`on_time_change()`). |
| **`Sunlight Irradiance`** | Capped by hour (`solar_clear_sky_limit()`) or **`Night Locked (0.00)`** at night—blocks impossible `03:00` sun. |
| **`Ambient Air Temperature`** | Sets air temp (`15.0–45.0 °C`) because hotter air lowers panel efficiency. |
| **`NOCT` toggle + `Manual Panel Temp`** | **ON** auto-estimates panel heat (`estimate_module_temperature()`); **OFF** unlocks manual `15.0–75.0 °C` testing. |
| **`Check for Inverter Faults`** | Collapsed drawer comparing actual kW vs. healthy prediction; flags `>15%` daytime drops (`evaluate_maintenance_alert()` in `src/app/logic.py`). |
| **`24-Hour Curve`** | Plots all 96 slots via `predict_array()` with your active time marker. |

### 4-Step Slider-to-kW Pipeline

![Four-box slider to kW pipeline](guide_images/diagram_slider_to_kw.png)
*Every slider move passes 5 inputs through frozen train-only scalers, local PyTorch `SolarBrain`, and the nighttime zero guard.*

1. **Read 5 inputs:** `compute_live_operating_state()` packs sunlight, air temp, panel temp, and circular time (`hour_sin`, `hour_cos` via `compute_cyclical_time()`) so `23:45` sits beside `00:00`.
2. **Scale with frozen rulers:** `x_scaler.transform()` (`models/x_scaler.joblib`, fit only on `2,209` train rows) rescales inputs safely with zero leakage.
3. **Run `SolarBrain` (`.pt`) & unscale:** Passes scaled inputs through `5 → 16 → 16 → 1` (`torch.no_grad()`), then `y_scaler.inverse_transform()` converts back to `kW`.
4. **Nighttime physics guard:** Panels never produce negative or midnight power. `apply_physics_guard()` (`src/model/predict.py`) enforces both rules:

```python
def apply_physics_guard(predictions_kw, irradiation, irrad_threshold=1e-4):
    preds = np.asarray(predictions_kw, dtype=np.float64).reshape(-1)
    irrad = np.asarray(irradiation, dtype=np.float64).reshape(-1)
    preds = np.maximum(preds, 0.0)
    return np.where(irrad <= irrad_threshold, 0.0, preds)
```

---

## 4. Tab 2 — AI Assistant, MCP & RAG (How, Why & Limits)

![VOLTCAST Tab 2 landing view](guide_images/tab2_landing.png)
*Tab 2 opens on a calm Gemini-style landing screen with our animated pixel robot, four quick questions, and corner `How it works` popover.*

![VOLTCAST Tab 2 expanded chat](guide_images/tab2_chat_expanded.png)
*Expanded chat after a Penang 6-hour forecast in `Verified Tool Planner` mode (`0` Gemini calls), showing the table, friendly citations, and collapsed trace drawers.*

![VOLTCAST Tab 2 domain guardrail refusal](guide_images/tab2_guardrail.png)
*Off-topic prompts like `"Give me a fried rice recipe"` stop immediately at Layer 1 with zero MCP or Gemini quota spent.*

![Tab 2 guardrail, planner, MCP, and RAG flowchart](guide_images/diagram_tab2_mcp_rag_flow.png)
*Solar questions pass through the planner to 5 real MCP tools and 3 local guides; off-topic prompts stop at Layer 1.*

- **Chat flow:** Landing view → scrollable chat (`chat_scroll_box`) with silent Tab 1 reading awareness (`tab1_context`) for **`Analyze My Tab 1 Scenario`**, friendly guide names (`format_answer_for_display()`), and collapsed **`Sources Used`** / **`MCP Tool Steps & Trace`**.
- **MCP ("universal USB plug for AI tools"):** `src/agent/orchestrator.py` spawns `src/mcp_server/solar_mcp_server.py` over `stdio` JSON-RPC, discovers tools dynamically (`session.list_tools()`), and reads `solar://model/metadata`:

| MCP Tool / Resource | Plain-English Job |
| :--- | :--- |
| `fetch_weather_forecast` | Free Open-Meteo weather & global geocoding (plus Malaysian city fallbacks). |
| `estimate_module_temp` | Estimates panel heat using the NOCT equation. |
| `predict_pv_power` | Runs local PyTorch `SolarBrain` with the `0.0 kW` nighttime guard. |
| `check_inverter_health` | Checks the `>15%` inverter-dropout alert threshold. |
| `search_solar_knowledge_base` | Searches 3 local guides in ChromaDB and returns `% match` excerpts. |
| `solar://model/metadata` | Verified resource exposing architecture, seed, and test metrics. |

- **RAG ("open-book exam"):** `SolarKnowledgeRetriever` (`src/rag/retriever.py`) indexes `13` chunks from 3 local guides in persistent **ChromaDB** (`data/chroma_db/`) using offline CPU ONNX `all-MiniLM-L6-v2` embeddings (with hash fallback): *PV Inverter Fault & Maintenance Guide* (LOTO), *Solar Panel Heat & NOCT Physics Guide*, and *Malaysia Solar ATAP & NEM Dispatch Guide*.

### Why We Chose These (5 Points)
1. **No AI math hallucinations:** PyTorch and physics tools calculate every number.
2. **RM 0 budget:** Free Open-Meteo, local offline ChromaDB, and free-tier Gemini.
3. **Crash-proof fallback:** **`Verified Tool Planner`** runs the exact same 5 MCP tools if Gemini is offline or capped.
4. **Standardized & auditable:** Genuine MCP plus downloadable JSON traces prove every tool call.
5. **Safe scope control:** 2-layer Domain Guardrail (`classify_query_scope()` + system prompt) blocks off-topic prompts before spending quota.

### Honest Limitations
- **Free Gemini cap:** Common free models allow **20 RPD/model** (reset `4:00 PM MYT`); fallback handles it seamlessly.
- **Reference plant scale:** Global/Malaysia forecasts estimate our **`29.15 MW` (22-inverter) Plant 1** output under that city's live weather, not a custom local roof.
- **Strict scope:** Off-topic prompts are politely refused by the guardrail.
- **Internet needed for live tools:** Tab 1 and ChromaDB work offline; Open-Meteo and optional Gemini phrasing need internet.
- **NOCT simplification:** Ignores local wind cooling and mounting airflow.

---

## 5. Verify & Demonstrate (Rubric Proof + 90-Second Demo)

### Verification Proof
- **Automated tests — `11/11` PASSED (`0` Gemini calls):**
  - `tests/test_app_integration.py` (`5/5`): `0.0 kW` night guard, monotonic irradiance & non-negativity, `test_unseen.csv` parity (`RMSE 481.45 kW`, `R² 0.9966`), `>15%` fault alerts (0 night false triggers), and headless `AppTest` covering slider caps, fault theme, background execution, and tab switching.
  - `tests/test_agentic_pipeline.py` (`6/6`): MCP 5-tool handshake + metadata, `predict_pv_power` parity, ChromaDB RAG across all 3 guides, JSON trace logging, Penang geocoding + Tab 1 context bridge, and the 2-layer domain guardrail.
- **Real browser fixes (`1440×900`):** Eliminated ghost widgets (`workspace_slot = st.empty()`), `00:00` slider resets (`saved_*` keys), collapsing fault expanders (`fault_banner_slot`), SVG height drift, and nav tooltip spacing.

### 90-Second Live Demo Checklist
1. **Tab 1 — Day & Night:** Show `12:30` (`25,327.8 kW`), drag `Time of Day` to `03:00` → Night Standby, `Night Locked (0.00)`, exact `0.0 kW`.
2. **Tab 1 — Fault Alert:** Return to `12:30`, open `Check for Inverter Faults`, toggle ON, enter `10,000 kW` → orange `>15%` Fault Alert.
3. **Tab 2 — Live Forecast:** Click Robot icon, send `"Forecast solar output for Penang over the next 6 hours"` (or `Analyze My Tab 1 Scenario`).
4. **Background Switching:** While typing spins, switch to **Tab 1** and drag a slider (zero freeze), then return for the finished table and friendly citations.
5. **Domain Guardrail:** Send `"Give me a fried rice recipe"` → instant refusal (`0` API calls).
6. **Rubric Proof:** Open `How it works` → **`Verify MCP Handshake`** (5 tools), then expand **`MCP Tool Steps & Trace`** → **`Download Trace JSON`**.
