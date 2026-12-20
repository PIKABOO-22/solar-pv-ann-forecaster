# Solar PV Power Forecasting System

> **Live Dashboard:** [Open on Streamlit Community Cloud](https://solar-pv-ann-forecaster-ukgtnao5ctjf2hvsnbjabb.streamlit.app/) *(zero installation required — works in any browser!)*

An interactive, plain-English solar power forecasting and inverter fault-detection dashboard built for **SMJE 3203 Artificial Intelligence** (MJIIT, Universiti Teknologi Malaysia · Sem I 2026/2027) by **Group 4**: Loo Jia Jun (M1), Kok Kar Leong (M2), and Boey Zhong Han (M3).

![Solar PV Forecasting Dashboard — Tab 1 Live Forecast (Day Theme)](docs/guide_images/tab1_day.png)

---

## What This Project Does (In Plain English)

Solar farms generate clean electricity, but output rises and falls every few minutes with sun angle, passing clouds, and panel heat. Our system answers two practical questions:

1. **Expected Power:** Given sunlight, air temperature, panel temperature, and time of day, how many kilowatts (kW) *should* a healthy 22-inverter solar plant produce right now?
2. **Fault Detection:** If the sky is bright and sunny yet real plant output drops more than **15%** below expected, our dashboard flags a maintenance alert so engineers can inspect tripped inverters or blown fuses.

> **Important Note — PyTorch vs. Gemini:**  
> **Our own local PyTorch neural network (`models/solar_ann_best.pt`) does 100% of the solar power predictions**—completely offline with zero API cost. Tabs 1, 2, and 3 never call Gemini. Optional **Tab 4 (AI Assistant)** uses Gemini *only* as a coordinator to call our 5 local MCP tools and read 3 local solar engineering manuals, with a built-in **Verified Tool Planner** fallback when no API key is set.

---

## Documentation & Quick Links

| Document | Who It Is For |
| :--- | :--- |
| **[Plain-English Project Handbook](docs/Project_Plain_English_Guide.md)** | Everyone — full visual walkthrough of the system, both neural networks, Tab 1–4 user manual, glossary, and Q&A cheat sheet. |
| **[Teammate Setup Guide](docs/Teammate_Setup_Guide.md)** | Teammates new to GitHub/Python — online link, Windows/Mac local setup, optional `GEMINI_API_KEY`, tests, and safe Git pushing. |
| **[Model Evaluation Report](docs/model_evaluation.md)** | Technical graders — full zero-leakage metrics, daytime-only slices, Plant 2 outage stress test, and top-5 worst errors. |
| **[Exploratory Data Analysis (EDA)](docs/eda_summary.md)** | Data checks — raw Kaggle CSV anomalies, timestamp mismatch fix, and Plant 1 vs. Plant 2 DC/AC scaling discovery. |

---

## Headline Results (Plant 1 Unseen Future Test Days)

Strictly chronological **70% Train / 15% Validation / 15% Unseen Test** split (`May 15 → Jun 17, 2020`, zero shuffling, `StandardScaler` fit on Train only):

| Model | Full-Day MAE (kW) | Full-Day RMSE (kW) | Full-Day R² | Daytime RMSE (kW) | Daytime R² |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Persistence Baseline `P(t-1)` | 1,218.70 | 2,325.33 | 0.9200 | 3,121.74 | 0.8456 |
| Linear Regression | 448.03 | 686.68 | 0.9930 | 905.79 | 0.9870 |
| **`SolarBrain_v1_compact` (Winner — 385 knobs)** | **232.76** | **481.45** | **0.9966** | **646.35** | **0.9934** |
| `SolarBrain_v2_wide` (3,009 knobs + 10% Dropout) | 334.18 | 620.95 | 0.9943 | 833.61 | 0.9890 |

- **79.30%** lower full-day RMSE than Persistence and **29.89%** lower than Linear Regression.
- **0.0000 kW** exact maximum error across nighttime/low-sunlight intervals (`IRRADIATION <= 0.0001`) thanks to our physics guard.

---

## The 4 Dashboard Tabs

1. **Tab 1 — Live Forecast:** Interactive sliders, 4 one-click presets (`Clear Noon`, `High Heat`, `Night`, `Dropout`), dynamic Day/Heat/Night/Alert themes, NOCT auto panel-temp toggle, inverter fault simulator, and a 24-hour power curve.
2. **Tab 2 — Test on Real Data:** Upload any solar CSV or load Plant 1 unseen test days / Plant 2 outage days in one click to score accuracy, plot fault markers, and download results.
3. **Tab 3 — Model Accuracy:** Side-by-side 4-model benchmark table, convergence/forecast/error diagnostic charts, and zero-leakage verification details.
4. **Tab 4 — AI Assistant (Bonus Track):** Live **Model Context Protocol (MCP)** stdio server (`5` tools + metadata resource) paired with local **ChromaDB RAG** over `3` solar engineering guides, with automatic zero-quota fallback and downloadable JSON audit traces.

---

## Quick Local Run

See **[Teammate Setup Guide](docs/Teammate_Setup_Guide.md)** for full step-by-step instructions. If you already have `.venv` set up:

```bash
# Windows PowerShell
.\.venv\Scripts\streamlit.exe run src/app/app.py

# macOS / Linux
.venv/bin/streamlit run src/app/app.py
```

Run the automated test suite anytime:

```bash
python -m unittest discover -s tests -v
```

---

## Repository Structure

```text
├── data/
│   ├── raw/                  # Original Kaggle Plant 1 & Plant 2 CSV files
│   ├── processed/            # Clean, chronological train / val / test_unseen / plant2_eval CSVs
│   └── knowledge_base/       # 3 local engineering guides indexed by ChromaDB RAG
├── models/                   # Saved PyTorch weights (solar_ann_best.pt), scalers, config & history
├── src/
│   ├── model/                # prepare_data.py, train.py, evaluate.py, predict.py, eda.py
│   ├── app/                  # 4-tab Streamlit dashboard (app.py, logic.py, dark_figures.py)
│   ├── mcp_server/           # Real stdio MCP server exposing 5 tools + model metadata resource
│   ├── rag/                  # Persistent local ChromaDB retriever (offline ONNX embeddings)
│   └── agent/                # Multi-step tool-calling orchestrator + deterministic fallback planner
├── tests/                    # Automated integration & MCP/RAG verification suite
├── docs/                     # Plain-English guide, teammate setup guide, reports, diagrams & traces
└── requirements.txt          # Python package list
```
