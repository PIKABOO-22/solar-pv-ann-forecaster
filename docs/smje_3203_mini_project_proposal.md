# SMJE 3203 – ARTIFICIAL INTELLIGENCE
## MINI PROJECT PROPOSAL: VIBE CODING FOR AI APPLICATION DEVELOPMENT
**Semester I, Session 2026/2027**  
**Department of Electronic Systems Engineering, Malaysia-Japan International Institute of Technology (MJIIT), Universiti Teknologi Malaysia (UTM)**

---

### Project Information
* **Project Title:** Development of an ANN-Based Solar Photovoltaic Power Generation Forecasting System
* **Course / Section:** SMJE 3203 – Artificial Intelligence / `[Insert Section]`
* **Lecturer:** `[Insert Lecturer Name]`
* **Submission Date:** 10 December 2026
* **Optional Bonus Track:** Category 2 – Agentic AI Solution (Tool-Using Agent, RAG, and MCP)

### Group Members & Role Allocation
| No. | Name | Matric No. | Primary Role |
| :---: | :--- | :--- | :--- |
| 1 | `[Member 1 Name]` | `[Matric No.]` | Data Engineering, Preprocessing & ANN Modeling Lead |
| 2 | `[Member 2 Name]` | `[Matric No.]` | Vibe-Coded Application, UI & Model Integration Lead |
| 3 | `[Member 3 Name]` | `[Matric No.]` | Agentic AI (MCP + RAG), Evaluation & Documentation Lead |

---

## 1. Problem Statement & Objectives

### 1.1 Background & Problem Statement
Solar photovoltaic (PV) power generation is inherently intermittent due to rapid fluctuations in solar irradiance, sudden cloud-cover transients, and nonlinear thermal derating of PV modules at elevated operating temperatures. Unanticipated drops or surges in AC power output create grid-balancing difficulties, suboptimal battery storage dispatch, and delayed detection of inverter or string faults for plant operators.

Current low-cost forecasting approaches often rely on static lookup tables or simple linear irradiance-to-power approximations that fail to capture nonlinear thermal efficiency losses and diurnal solar-geometry effects. Conversely, standalone pretrained Large Language Model (LLM) chatbots cannot perform calibrated numerical power forecasting without domain-specific model training. There is a clear engineering need for a lightweight, genuinely trained Artificial Neural Network (ANN) forecasting system integrated into an accessible operational dashboard.

### 1.2 Intended Users
* Microgrid and solar PV plant operators requiring short-term AC power output forecasts.
* Facility energy managers planning battery charging/discharging and load-shifting schedules.
* Engineering students and researchers evaluating PV performance and inverter anomalies.

### 1.3 Measurable Project Objectives & Engineering Targets
1. **Zero-Leakage Data Pipeline:** Acquire, audit, clean, and chronologically partition real multi-inverter solar PV generation and weather sensor data while preventing time-series data leakage.
2. **Genuine ANN Model Training:** Design, train, validate, and test a Multi-Layer Perceptron (MLP) ANN to predict plant-aggregated `AC_POWER`, targeting a coefficient of determination of $R^2 \ge 0.90$ on full-day held-out test data and a $\ge 15\%$ reduction in Root Mean Squared Error (RMSE) compared against a Persistence baseline ($P(t) = P(t-1)$) and an Ordinary Least Squares Linear Regression baseline.
3. **Rigorous Evaluation & Error Analysis:** Evaluate model generalization on both full-day and daytime-only ($\text{IRRADIATION} > 0$) test slices, explicitly analyzing failure cases such as sudden cloud transients and cross-plant inverter dropouts.
4. **Vibe-Coded Functional Application:** Develop, verify, and demonstrate an interactive web application that loads our saved ANN weights and feature scalers to perform real-time inference on unseen manual weather inputs and uploaded test CSV files.
5. **Agentic AI Decision Support (Optional Bonus):** Implement a Model Context Protocol (MCP) server, a local Retrieval-Augmented Generation (RAG) knowledge base over solar PV Operations & Maintenance (O&M) and Malaysian Net Energy Metering (NEM) tariff documents, and a multi-step tool-using agent that links live weather forecasts to our trained ANN with auditable execution traces.

---

## 2. Dataset Plan & Preliminary EDA Findings

### 2.1 Dataset Provenance & Scope
* **Dataset:** *Solar Power Generation Data* by Ani Kannal (Kaggle, 2020; license: *Data files © Original Authors*).
* **Coverage:** Two utility-scale solar power plants in India recorded over 34 consecutive days (`2020-05-15 00:00:00` to `2020-06-17 23:45:00`) at 15-minute intervals (3,264 expected time slots per plant).

### 2.2 Preliminary Exploratory Data Analysis (Verified)
An initial automated EDA (`src/model/eda.py`) was executed on all four raw CSV files, revealing the following verified statistics:

| Raw CSV File | Rows | Unique Timestamps | Missing 15-Min Slots | Inverters / Sensors | Raw Timestamp Format |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `Plant_1_Generation_Data.csv` | 68,778 | 3,158 | 106 | 22 inverters | `DD-MM-YYYY HH:MM` |
| `Plant_1_Weather_Sensor_Data.csv` | 3,182 | 3,182 | 82 | 1 weather station | `YYYY-MM-DD HH:MM:SS` |
| `Plant_2_Generation_Data.csv` | 67,698 | 3,259 | 5 | 22 inverters | `YYYY-MM-DD HH:MM:SS` |
| `Plant_2_Weather_Sensor_Data.csv` | 3,259 | 3,259 | 5 | 1 weather station | `YYYY-MM-DD HH:MM:SS` |

### 2.3 Key Data Quality Findings & Preprocessing Strategy
1. **Timestamp Standardization:** `Plant_1_Generation_Data.csv` uses day-first timestamps (`DD-MM-YYYY HH:MM`), whereas the other three files use ISO format (`YYYY-MM-DD HH:MM:SS`). Explicit format parsing (`format='%d-%m-%Y %H:%M'`) will be enforced prior to inner-joining generation and weather records on `DATE_TIME`.
2. **Unit Scaling Anomaly (`DC_POWER` vs. `AC_POWER`):** For positive generation records (`AC_POWER > 0`), Plant 1 exhibits a median `DC_POWER / AC_POWER` ratio of **10.22** (max DC = 14,471.13 vs. max AC = 1,410.95), whereas Plant 2 exhibits a ratio of **1.02** (max DC = 1,420.93 vs. max AC = 1,385.42). Raw `DC_POWER` will **not** be pooled across plants. Instead, plant-aggregated **`AC_POWER`** (Plant 1: 3,157 aligned timestamps; mean = 6,704.83; peak = 29,150.21) is selected as the primary regression target.
3. **Daytime Inverter Dropouts:** In Plant 2, `IRRADIATION` is zero 42.87% of the time, but `AC_POWER` is zero **52.68%** of the time, indicating roughly 10% daytime inverter downtime/offline reporting (compared to 44.78% vs. 46.46% in Plant 1). Primary ANN training will use Plant 1, while Plant 2 is retained as a secondary cross-plant robustness and inverter-fault error-analysis benchmark.
4. **Missing Interval Handling:** Multi-hour sensor outages (e.g., 106 missing slots in Plant 1) will be excluded rather than blindly interpolated to avoid introducing synthetic bias.
5. **Zero-Leakage Chronological Partitioning:** Random shuffling across timestamps leaks adjacent weather states into the test set. Data will be partitioned **strictly chronologically** by date: **70% Training / 15% Validation / 15% Held-Out Test**. All feature scalers (`StandardScaler`) will be fit exclusively on the training split and serialized for inference.

### 2.4 Feature Selection & Dataset Limitations
* **Input Features (5):** `IRRADIATION`, `AMBIENT_TEMPERATURE`, `MODULE_TEMPERATURE`, and cyclical time encodings ($\sin(2\pi \cdot \text{hour}/24)$ and $\cos(2\pi \cdot \text{hour}/24)$) to capture diurnal solar altitude effects without data leakage.
* **Target Variable (1):** Plant-aggregated `AC_POWER` (kW-scale).
* **Known Limitations:** The dataset spans 34 days within a single seasonal window (May–June) and lacks explicit cloud-cover percentage, humidity, or wind-speed measurements; these limitations will be documented in the final report.

---

## 3. Initial AI Architecture & System Design

### 3.1 Core Trainable Model (ANN)
* **Model Type:** Feedforward Multi-Layer Perceptron (MLP) implemented in PyTorch (or TensorFlow/Keras).
* **Initial Architecture:** `Input(5) -> Dense(64, ReLU) -> BatchNorm/Dropout(0.1) -> Dense(32, ReLU) -> Dense(16, ReLU) -> Output(1, Linear)` with a non-negative output clamp ($\max(0, \hat{y})$) at inference to respect physical power constraints.
* **Training Configuration:** Adam optimizer, Mean Squared Error (MSE) or Huber loss, learning-rate scheduling, early stopping on validation loss, and fixed random seeds for reproducibility.
* **Baselines & Evaluation Metrics:** Benchmarked against (1) **Persistence Baseline** ($P(t) = P(t-1)$) and (2) **Linear Regression** using **RMSE**, **MAE**, and **$R^2$** on both full-day and daytime-only ($\text{IRRADIATION} > 0$) held-out test sets.

### 3.2 System Architecture Diagram
```text
[Raw Kaggle CSVs] --> [Timestamp Alignment & Chronological 70/15/15 Split]
                                          |
                                          v
              [Train Scaler (Train Only) & Train MLP ANN + Baselines]
                                          |
                     +--------------------+--------------------+
                     | (Core: 100 Marks)                       | (Bonus: +10 Marks)
                     v                                         v
      [Vibe-Coded Web Dashboard]                  [Local Python MCP Server]
      - Manual Weather Sliders                    - Tool 1: fetch_weather_forecast (Open-Meteo)
      - Unseen Test CSV Batch Upload              - Tool 2: estimate_module_temp (NOCT Physics)
      - Actual vs. Predicted Plots                - Tool 3: predict_pv_power (Runs Trained ANN)
      - Live RMSE / MAE / R2 Display                           |
                                                               v
                                                  [Tool-Using Agent + Local RAG]
                                                  - ChromaDB/FAISS over PV O&M & NEM Tariff PDFs
                                                  - Auditable Multi-Step Tool Execution Traces
```

### 3.3 Vibe-Coded Application & Agentic AI Bonus Integration
* **Core Web Application:** Built using Streamlit (or FastAPI + web UI) via AI-assisted Vibe Coding. It loads the serialized trained ANN weights and scaler to run live inference on fresh manual inputs and unseen test CSV uploads.
* **Live Physics Bridge for MCP:** Because public weather forecast APIs (Open-Meteo) provide ambient temperature ($T_{\text{amb}}$) and solar irradiance ($G$) rather than PV panel temperature ($T_{\text{mod}}$), our MCP server estimates module temperature using the standard Nominal Operating Cell Temperature (NOCT) equation prior to invoking our trained ANN:
$$T_{\text{mod}} = T_{\text{amb}} + \frac{\text{NOCT} - 20}{800} \cdot G$$
* **RAG & Agent Workflow:** A local vector store (ChromaDB/FAISS) indexes solar PV O&M and Malaysian NEM/TNB tariff documents. The multi-step agent selects MCP tools, runs our trained ANN, retrieves grounded operational guidelines with source citations, and logs verifiable execution traces in the UI.

---

## 4. Project Timeline & Weekly Progress Schedule

In accordance with course requirements, the group will deliver a **2-minute (maximum 3-slide) progress update every Wednesday** leading up to the final demonstration.

| Week / Date | Milestone / Activity | Key Deliverables | Lead Owner |
| :--- | :--- | :--- | :--- |
| **Wk 9 — Wed, 9 Dec 2026** | Progress Update #1 (2-Min / 3 Slides) | Confirmed title, verified Kaggle EDA anomalies, system architecture | All (M1, M2, M3) |
| **Wk 9 — Thu, 10 Dec 2026** | **Proposal Submission (11:59 PM)** | Final proposal document uploaded | M3 (Lead) + All |
| **Wk 10 — Wed, 16 Dec 2026** | Progress Update #2 | Zero-leakage chronological splits, Persistence & Linear baselines, initial ANN loss curves | M1 (Lead), M2 |
| **Wk 11 — Wed, 23 Dec 2026** | Progress Update #3 | Tuned ANN test metrics (full-day vs. daytime), Plant 2 error analysis, saved model artifacts | M1 (Lead), M3 |
| **Wk 12 — Wed, 30 Dec 2026** | Progress Update #4 | Working Vibe-Coded dashboard running live inference on unseen inputs/CSVs | M2 (Lead), M1 |
| **Wk 13 — Wed, 6 Jan 2027** | Progress Update #5 | Working MCP server + RAG + Agent trace demo; end-to-end testing & Q&A rehearsal | M3 (Lead), M2 |
| **Wk 14 — Tue, 12 Jan 2027** | **Final Presentation & Live Demo** | Live unseen-data inference, model defense, Agentic AI bonus demonstration (9:00–11:00 AM) | All (Balanced) |
| **Post-Sem — Thu, 25 Feb 2027** | **Final Report & Bundle (11:59 PM)** | 10–15 page PDF report, code repo, trained weights, training logs, data dictionary, agent traces | All |

---

## 5. Vibe Coding Governance & Academic Integrity
* **Permitted Tools:** Google Antigravity IDE and AI coding assistants will be used to accelerate scaffolding, UI development, and debugging.
* **Verification & Authorship:** All AI-generated code will be audited by the group through automated sanity checks (leakage checks, scaler alignment, non-negative output tests) and logged in `PROGRESS.md`. Every team member will maintain full technical ownership to defend the dataset, model architecture, and code during live Q&A.
* **No API-Only Substitution:** External LLM APIs are strictly confined to the optional Agentic AI orchestration layer; all numerical PV power forecasts are generated exclusively by our locally trained ANN.

---

## 6. References
1. Kannal, A. (2020). *Solar Power Generation Data* [Dataset]. Kaggle. https://www.kaggle.com/datasets/anikannal/solar-power-generation-data
2. Paszke, A., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. *Advances in Neural Information Processing Systems (NeurIPS)*, 32.
3. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
4. Ross, R. G. (1976). Interface design considerations for terrestrial solar cell modules. *Proceedings of the 12th IEEE Photovoltaic Specialists Conference*, 801–806. (NOCT thermal model).
5. Anthropic. (2024). *Model Context Protocol (MCP) Specification*. https://modelcontextprotocol.io/