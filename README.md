# VOLTCAST — SolarBrain PV Power Forecasting System

> **Live Dashboard:** [Open on Streamlit Community Cloud](https://solar-pv-ann-forecaster-ukgtnao5ctjf2hvsnbjabb.streamlit.app/) *(zero installation required — works in any browser!)*

**VOLTCAST** is a clean, single-model (**`SolarBrain`** `5 → 16 → 16 → 1`, `385` params), **2-tab** solar power forecasting and inverter fault-detection dashboard built for **SMJE 3203 Artificial Intelligence** (MJIIT, Universiti Teknologi Malaysia · Sem I 2026/2027) by **Group 4**: Loo Jia Jun (M1), Kok Kar Leong (M2), and Boey Zhong Han (M3).

![VOLTCAST Dashboard — Tab 1 Live Forecast (Day Theme)](docs/guide_images/tab1_live_day.png)

---

## What VOLTCAST Does

1. **Predicts Expected Solar Power:** Given sunlight (`IRRADIATION`), air temperature, panel temperature, and cyclical time (`hour_sin`, `hour_cos`), our local PyTorch **`SolarBrain`** model predicts healthy 22-inverter (`29.15 MW`) plant output (`AC_POWER` in kW) in milliseconds—with an exact **`0.0 kW`** nighttime physics guard.
2. **Flags Inverter Faults (>15% Drop):** Inside Tab 1's collapsed `Check for Inverter Faults` drawer, compare any observed plant output against `SolarBrain`'s healthy baseline to flag `>15%` drops and estimate lost kW / offline inverters.
3. **Answers Live & Engineering Questions (Tab 2):** A Gemini-style interactive robot chat connected via real **Model Context Protocol (MCP)** to 5 local tools—including **all-Malaysia & worldwide Open-Meteo weather geocoding**, silent **live Tab 1 context awareness**, and **ChromaDB RAG** over 3 solar engineering manuals—running in a **non-blocking background thread** so you can switch back to Tab 1 while the assistant thinks.

> **Local PyTorch vs. Gemini:**  
> **Our own PyTorch model (`models/solar_ann_best.pt`) makes 100% of the solar power predictions**—completely offline with zero API cost. Tab 1 never calls Gemini. Optional **Tab 2 (AI Assistant)** uses Gemini *only* to coordinate local MCP tools and manuals, and automatically runs via our **Verified Tool Planner** (`0` API quota) whenever no key is set.

---

## Quick Links & Documentation

| Document | What You'll Find |
| :--- | :--- |
| **[Plain-English Project Guide](docs/Project_Plain_English_Guide.md)** | Beginner-friendly handbook with 3 diagrams, 4 fresh VOLTCAST screenshots, line-by-line `train.py` walkthrough, glossary, and Q&A cheat sheet. |
| **[Dashboard Vibe-Coding Study Guide](docs/Dashboard_Vibe_Coding_Guide.md)** | Plain-English walkthrough of the VOLTCAST Streamlit code, 4-step slider-to-kW pipeline, MCP + RAG architecture, 11/11 verification proof, and 90-second demo checklist. |
| **[Teammate Setup Guide](docs/Teammate_Setup_Guide.md)** | Step-by-step online link, local Windows/Mac setup (`.venv`), optional `GEMINI_API_KEY`, tests, and safe Git pushing. |
| **[Model Evaluation Report](docs/model_evaluation.md)** | Full zero-leakage metrics, Daytime-Only slices, Plant 2 outage stress analysis, and `docs/figures/` plots for slides/report. |
| **[EDA Summary](docs/eda_summary.md)** | Raw Kaggle CSV checks, timestamp mismatch discovery, and Plant 1 vs. Plant 2 `DC/AC` scaling analysis. |

---

## Headline Accuracy (Plant 1 Unseen Future Test Days)

Strictly chronological **70% Train / 15% Validation / 15% Unseen Test** split (`May 15 → Jun 17, 2020`, zero shuffling, `StandardScaler` fit on Train only):

| Model | Full-Day MAE | Full-Day RMSE | Full-Day R² | Daytime RMSE | Daytime R² |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Persistence Baseline `P(t-1)` | 1,218.70 kW | 2,325.33 kW | 0.9200 | 3,121.74 kW | 0.8456 |
| Linear Regression (OLS) | 448.03 kW | 686.68 kW | 0.9930 | 905.79 kW | 0.9870 |
| **`SolarBrain` (`5→16→16→1`, 385 params)** | **232.76 kW** | **481.45 kW** | **0.9966** | **646.35 kW** | **0.9934** |

- **79.30%** lower full-day RMSE than Persistence and **29.89%** lower than Linear Regression (**28.64%** lower daytime-only).
- **0.0000 kW** exact maximum error across all `215` nighttime/twilight test intervals (`IRRADIATION <= 0.0001`).

---

## Finalized VOLTCAST 2-Tab Dashboard

1. **Tab 1 — Live Forecast (Sun Icon):** Slider-only operator workspace with the **VOLTCAST** header, dynamic time-synced pixel sky & solar farm, smart hour-based sunlight caps (`Max X.XX kW/m²` by day, **`Night Locked (0.00)`** at night), amber sliders (`Time of Day`, `Sunlight Irradiance`, `Ambient Air Temp`), NOCT auto panel-temp card & toggle, collapsed **`Check for Inverter Faults`** drawer, dynamic Day/Heat/Night/Fault themes, and a visible 24-hour cycle curve with current-time marker.
2. **Tab 2 — AI Assistant (Robot Icon):** Centered Gemini-style landing view with an animated theme-synced pixel robot above a rounded pill chat bar, 4 quick questions (including **`Live 6-Hr Forecast (Any City / KL)`** and **`Analyze My Tab 1 Scenario`**), top-right **`How it works`** popover (`Verify MCP Handshake`), **all-Malaysia & worldwide Open-Meteo weather geocoding**, **non-blocking background execution** across tab switches, friendly cited guide titles, and collapsed **`Sources Used`** / **`MCP Tool Steps & Trace`** drawers with JSON download.

---

## Quick Local Run & Tests

See **[Teammate Setup Guide](docs/Teammate_Setup_Guide.md)** for full instructions.

```powershell
# Windows PowerShell (run dashboard)
.\.venv\Scripts\streamlit.exe run src/app/app.py

# Run automated verification suite (0 Gemini API calls)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## Repository Structure

```text
├── data/
│   ├── raw/                  # Original Kaggle Plant 1 & Plant 2 CSV files
│   ├── processed/            # Clean chronological train / val / test_unseen / plant2_eval CSVs
│   └── knowledge_base/       # 3 local engineering guides indexed by ChromaDB RAG
├── models/                   # solar_ann_best.pt, x_scaler/y_scaler.joblib, linear_baseline.joblib, config & history
├── src/
│   ├── model/                # prepare_data.py, train.py, evaluate.py, predict.py, eda.py
│   ├── app/                  # VOLTCAST 2-tab Streamlit dashboard (app.py, logic.py)
│   ├── mcp_server/           # Real stdio MCP server (5 tools + worldwide geocoding + model metadata)
│   ├── rag/                  # Persistent local ChromaDB retriever (offline ONNX embeddings)
│   └── agent/                # Multi-step tool-calling orchestrator + deterministic fallback planner
├── tests/                    # Integration & MCP/RAG unit tests (9/9 passing, 0 Gemini calls)
├── docs/                     # Plain-English guide, setup guide, evaluation report, figures & guide images
└── requirements.txt          # Python package list (CPU-only PyTorch index for cloud deploys)
```
