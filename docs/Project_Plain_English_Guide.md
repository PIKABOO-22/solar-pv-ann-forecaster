# Solar PV Power Forecasting System — Plain-English Project Handbook

**Course:** SMJE 3203 Artificial Intelligence (MJIIT, UTM · Sem I 2026/2027)  
**Group 4:** Loo Jia Jun (M1 — Data & Modeling), Kok Kar Leong (M2 — Dashboard & UI), Boey Zhong Han (M3 — AI Assistant, Evaluation & Docs)  
**Document Purpose:** A complete, beginner-friendly guide to how our entire solar forecasting system works—written in everyday English with zero unnecessary jargon.

> **Live Dashboard:** [https://solar-pv-ann-forecaster-ukgtnao5ctjf2hvsnbjabb.streamlit.app/](https://solar-pv-ann-forecaster-ukgtnao5ctjf2hvsnbjabb.streamlit.app/) *(open online with zero coding)*  
> Looking to run the project on your own laptop? Jump to the **[Teammate Setup Guide](Teammate_Setup_Guide.md)** or the **[repository README](../README.md)**.

---

## Section 1: Big-Picture Overview (How the Whole System Fits Together)

### What Problem Does Our Project Solve?
Solar farms produce clean electricity, but sunlight changes every few minutes as the sun moves and clouds pass overhead. Grid operators and plant engineers need to answer two everyday questions:

1. **How much electricity should this solar farm produce right now (or in the next few hours) given the weather?**
2. **Is the farm healthy, or did some equipment silently break?** If the sky is bright and sunny, our system predicts ~24,200 kW, yet the plant only delivers 1,900 kW, something is wrong (for example, tripped inverters or blown fuses) and maintenance crews need an immediate alert.

### How the 3 Layers Connect

![System overview flowchart showing Raw Solar Data feeding the Local PyTorch ANN and the 4-Tab Dashboard, with Gemini clearly separated as an optional Tab 4 tool coordinator only](guide_images/diagram_system_overview.png)

1. **Layer 1 — Real Solar Data (`data/raw/` → `data/processed/`):** Historical 15-minute weather sensor logs (sunlight strength, air temperature, panel temperature) paired with actual AC electricity produced by 22 solar inverters at Plant 1 (`3,157` plant-total rows), plus Plant 2 (`3,259` rows) kept completely separate for outage and fault testing.
2. **Layer 2 — Our Trained PyTorch AI Model (`models/solar_ann_best.pt`):** A compact neural network we trained ourselves from scratch on Plant 1's earlier days. Given 5 numbers (sunlight, air temp, panel temp, and cyclical time of day), it calculates the expected plant power in kilowatts (kW) in milliseconds—completely offline on your own computer.
3. **Layer 3 — Interactive Dashboard & Optional AI Assistant (`src/app/app.py`):** A friendly 4-tab Streamlit web dashboard that loads our saved PyTorch model so anyone can test weather scenarios, upload unseen CSV files, inspect accuracy charts, or ask the Tab 4 AI Assistant for maintenance advice backed by solar engineering manuals.

> **Crucial Clarification — Who Predicts the Solar Power? (PyTorch vs. Gemini)**  
> **Our own local PyTorch neural network does 100% of the solar power forecasting—NOT Gemini.** Tabs 1, 2, and 3 never contact Gemini at all. Even in Tab 4 (the optional AI Assistant), Gemini **never guesses power numbers**. Gemini's only role is acting like a smart coordinator: it reads your English question, calls our local tools (which run our real PyTorch model and search our 3 local engineering guides), and summarizes the tool results into a clear, cited explanation. If Gemini is turned off or out of daily quota, our built-in **Verified Tool Planner** runs the exact same tools without Gemini.

---

## Section 2: Where the Model Code Lives & Step-by-Step Code Walkthrough

### Why We Split One Google Colab Notebook Into 4 Python Files
During early prototyping in Google Colab, everything (loading CSVs, training, plotting, and testing) lived in one long notebook. That is fine for quick experiments, but hard to maintain, test, or connect to a real dashboard.

We split our modeling pipeline into **4 clean, single-purpose Python files** inside `src/model/`:

| File | One-Sentence Job | When It Runs |
| :--- | :--- | :--- |
| `src/model/prepare_data.py` | Cleans raw CSVs, fixes date formats, sums all 22 inverters, creates time features, and splits data chronologically (70/15/15). | Once before training |
| `src/model/train.py` | Scales numbers safely (train split only), trains baselines + both PyTorch neural networks, picks the best model using validation data, and saves model files into `models/`. | Once to train & save |
| `src/model/evaluate.py` | Tests all 4 models on untouched future days and Plant 2 outages, generates report charts (`docs/figures/`), and writes `docs/model_evaluation.md`. | Once after training |
| `src/model/predict.py` | Reusable helper (`SolarPowerPredictor`) that loads saved weights + scalers and applies the nighttime safety rule. Imported directly by the Dashboard and AI Assistant. | Every time the app or assistant predicts |

---

### Step 2.1 — Cleaning Data, Fixing Dates, Summing 22 Inverters & Cyclical Time (`src/model/prepare_data.py`)

During data exploration (`docs/eda_summary.md`), we caught two sneaky traps in the raw Kaggle CSVs:
- **Date format mismatch:** `Plant_1_Generation_Data.csv` uses day-first dates (`15-05-2020 00:00`), while the other three files use year-first dates (`2020-05-15 00:00:00`). Reading them without explicit format rules scrambles dates.
- **10× DC unit mismatch:** In Plant 1, `DC_POWER` is ~10.2× larger than `AC_POWER`, whereas in Plant 2 they are nearly equal (~1.02×). Therefore, we predict plant-total **`AC_POWER`** (consistent kW units) and keep Plant 2 strictly as a separate outage test.

Inside `prepare_plant_dataframe()`, we parse timestamps explicitly, sum `AC_POWER` across all 22 inverters for each 15-minute slot, join with the weather sensor file, and convert time of day into smooth circular coordinates (`hour_sin`, `hour_cos`):

```python
# src/model/prepare_data.py (simplified excerpt)
gen_df["DATE_TIME"] = pd.to_datetime(gen_df["DATE_TIME"], format=gen_dt_format)
weather_df["DATE_TIME"] = pd.to_datetime(weather_df["DATE_TIME"], format=weather_dt_format)

# Sum all 22 inverters into one plant-wide AC_POWER reading per 15-minute timestamp
plant_gen = gen_df.groupby("DATE_TIME", as_index=False).agg(
    AC_POWER=("AC_POWER", "sum"),
    INVERTER_COUNT=("SOURCE_KEY", "nunique"),
    ACTIVE_INVERTERS=("IS_ACTIVE", "sum"),
)

# Match power rows with weather rows on exact timestamp (drop unmatched missing slots)
merged = pd.merge(plant_gen, weather_clean, on="DATE_TIME", how="inner")
merged = merged.sort_values("DATE_TIME").reset_index(drop=True)

# Turn clock time into circular sine/cosine values so 23:45 sits next to 00:00
fractional_hour = merged["DATE_TIME"].dt.hour + merged["DATE_TIME"].dt.minute / 60.0
merged["hour_sin"] = np.sin(2.0 * np.pi * fractional_hour / 24.0)
merged["hour_cos"] = np.cos(2.0 * np.pi * fractional_hour / 24.0)
```

**Why `hour_sin` and `hour_cos` instead of plain `HOUR` (`0–23`)?**  
With plain integers, `23:00` and `00:00` look 23 units apart even though they are only 1 hour apart on a clock! Mapping time onto a circle with sine and cosine lets the neural network understand that midnight connects smoothly from night into morning—and using fractional hours (`13.5` for `13:30`) preserves exact 15-minute precision.

---

### Step 2.2 — Fair Chronological Split & Leak-Free Scaling (`prepare_data.py` & `train.py`)

If you randomly shuffle time-series data before splitting, the model can peek at `12:15` and `12:45` to cheat on `12:30`—that is **data leakage**. Instead, `chronological_split()` slices Plant 1's `3,157` sorted timestamps strictly by calendar order and asserts zero overlap:

![Chronological 70% Train, 15% Validation, and 15% Unseen Test timeline bar from May 15 to Jun 17, 2020 showing StandardScaler fit strictly on Train only](guide_images/diagram_chronological_split.png)

```python
# src/model/prepare_data.py
train_end = int(n_total * train_ratio)              # First 70% -> 2,209 rows (May 15 – Jun 08 02:15)
val_end = int(n_total * (train_ratio + val_ratio))  # Next  15% ->   474 rows (Jun 08 02:30 – Jun 13 00:45)

train_df = df.iloc[:train_end].copy().reset_index(drop=True)
val_df = df.iloc[train_end:val_end].copy().reset_index(drop=True)
test_df = df.iloc[val_end:].copy().reset_index(drop=True)  # Final 15% -> 474 rows (Jun 13 01:00 – Jun 17 23:45)

assert train_df["DATE_TIME"].max() < val_df["DATE_TIME"].min()
assert val_df["DATE_TIME"].max() < test_df["DATE_TIME"].min()
```

Next, inside `src/model/train.py`, our inputs live on very different scales (sunlight is `0–1.2`, temperatures are `20–65`, and power is `0–29,150`). Neural networks learn much faster when every number is centered around `0` with a spread of `1`. Crucially, we compute the average and spread (`fit`) **only on the training split**, then apply that exact frozen ruler (`transform`) to validation and test data:

```python
# src/model/train.py
# Fit StandardScaler strictly on Train ONLY (Zero Data Leakage)
x_scaler = StandardScaler().fit(X_train)
y_scaler = StandardScaler().fit(y_train.reshape(-1, 1))

X_train_s = x_scaler.transform(X_train)
X_val_s   = x_scaler.transform(X_val)
X_test_s  = x_scaler.transform(X_test)
```

---

### Step 2.3 — Visual Comparison: Compact Winner vs. Wide Challenger

Before zooming into the exact PyTorch code for each model, here is a side-by-side look at both neural networks we trained on the exact same 5 inputs and `2,209` training rows:

![Side-by-side neural network comparison diagram showing Compact Model (5 -> 16 -> 16 -> 1, 385 knobs, selected winner) versus Wide Model (5 -> 64 -> 32 -> 16 -> 1, 3,009 knobs + 10% Dropout), with plain-English callouts for layers, weights/biases, ReLU, and why Compact won](guide_images/diagram_ann_comparison.png)

---

### Step 2.4 — Model 1: `SolarBrain_v1_compact` (Selected Winner — 385 Knobs)

Both PyTorch neural networks are built from the same clean blueprint (`SolarMLP` in `src/model/predict.py`):

```python
# src/model/predict.py
layers: list[nn.Module] = []
in_features = self.input_dim
for idx, h_dim in enumerate(self.hidden_dims):
    layers.append(nn.Linear(in_features, h_dim))
    layers.append(nn.ReLU())
    if self.dropout > 0.0 and idx < len(self.hidden_dims) - 1:
        layers.append(nn.Dropout(p=self.dropout))
    in_features = h_dim

layers.append(nn.Linear(in_features, 1))
self.network = nn.Sequential(*layers)
```

**Exact architecture of `SolarBrain_v1_compact`:** `5 → 16 → 16 → 1` (with `dropout = 0.0`).
- **Input layer (5 numbers):** `IRRADIATION`, `AMBIENT_TEMPERATURE`, `MODULE_TEMPERATURE`, `hour_sin`, `hour_cos`.
- **Hidden Layer 1 (16 neurons):** `5 × 16` weights + `16` biases = **96 parameters**, followed by **ReLU**.
- **Hidden Layer 2 (16 neurons):** `16 × 16` weights + `16` biases = **272 parameters**, followed by **ReLU**.
- **Output Layer (1 neuron):** `16 × 1` weights + `1` bias = **17 parameters** → outputs predicted scaled `AC_POWER`.
- **Total trainable parameters:** `96 + 272 + 17 = 385` adjustable knobs.

**What do Weights, Biases, and ReLU do in plain English?**
- **Weights** are importance multipliers (e.g., sunlight gets a big positive weight, excessive panel heat gets a slight negative adjustment).
- **Biases** are starting offsets that shift each neuron's baseline up or down.
- **ReLU** (*Rectified Linear Unit*, `max(0, x)`) turns any negative intermediate value into `0`. Stacking simple ReLU bends lets the network draw smooth curved relationships—like how hot solar panels lose efficiency at midday—which a straight line cannot capture.

**How the training loop & Early Stopping worked (`src/model/train.py`):**

```python
# src/model/train.py (key logic)
for epoch in range(1, MAX_EPOCHS + 1):           # Up to 300 passes over training data
    model.train()
    for xb, yb in train_loader:                  # Mini-batches of 64 rows at a time
        optimizer.zero_grad()                    # Clear old gradients
        preds = model(xb)                        # Make predictions
        loss = criterion(preds, yb)              # Measure squared error (MSE)
        loss.backward()                          # Compute how each weight caused error
        optimizer.step()                         # Nudge weights slightly with Adam (lr=0.001)

    model.eval()
    with torch.no_grad():
        epoch_val_loss = float(criterion(model(X_val_t), y_val_t).item())

    if epoch_val_loss < best_val_loss - 1e-7:    # New best score on unseen validation days!
        best_val_loss = epoch_val_loss
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())  # Save a snapshot of the best weights
        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= EARLY_STOP_PATIENCE:  # Stop after 40 stale epochs
        break

model.load_state_dict(best_state)                # Rewind to exact best Epoch 217!
```

For `SolarBrain_v1_compact`, validation error kept improving gently until **Epoch 217** (`Val RMSE = 417.87 kW`). After 40 more epochs without beating that record (Epoch 257), Early Stopping halted training and rewound the model directly to its **Epoch 217** snapshot.

---

### Step 2.5 — Model 2: `SolarBrain_v2_wide` (3,009 Knobs) & Why the Smaller Model Won

To test whether a bigger neural network would be even more accurate, we trained **`SolarBrain_v2_wide`** with architecture **`5 → 64 → 32 → 16 → 1`** and **`Dropout = 0.1`**:
- **Hidden Layer 1 (`5 → 64`):** `384` parameters + ReLU + Dropout (`10%`)
- **Hidden Layer 2 (`64 → 32`):** `2,080` parameters + ReLU + Dropout (`10%`)
- **Hidden Layer 3 (`32 → 16`):** `528` parameters + ReLU (no Dropout on the final bottleneck)
- **Output (`16 → 1`):** `17` parameters
- **Total:** `3,009` trainable parameters (~7.8× larger than the compact model).

**What does `Dropout(0.1)` do?**  
During training, Dropout randomly switches off 10% of the neurons in each step so the network cannot rely too heavily on any single neuron. It is widely used on huge image or text models to reduce overfitting.

**Why did the smaller Compact model (`385` knobs) beat the larger Wide model (`3,009` knobs)?**
1. **Clean, low-dimensional physics problem:** We only have 5 clean numerical inputs and `2,209` training rows with a very strong physical pattern (`R² > 0.99`). You do not need 3,009 knobs to learn a smooth 5-variable physics surface—385 knobs are already plenty!
2. **Dropout adds unwanted jitter to exact number prediction:** Randomly turning off 10% of neurons during training made the Wide model's training loss bounce noisily (`Train MSE ~ 0.010–0.017`), causing a slight mismatch between training mode (neurons randomly off) and test mode (all neurons on). As a result, its validation error stopped improving early at **Epoch 19** (`Val RMSE = 524.45 kW`; `Test RMSE = 620.95 kW`) compared to the Compact model's smooth convergence at **Epoch 217** (`Val RMSE = 417.87 kW`; `Test RMSE = 481.45 kW`).
3. **Fair automatic selection:** `train.py` compared both models strictly on the **Validation split** (never peeking at the Test set!) and automatically promoted `SolarBrain_v1_compact` to `models/solar_ann_best.pt`.

---

### Step 2.6 — The Two Baselines (`Persistence` & `Linear Regression`)

In `src/model/train.py` and `src/model/evaluate.py`, we benchmark both neural networks against two simple reference methods:
1. **Persistence Baseline (`P(t) = P(t - 1)`):** The simplest possible guess—"power right now will equal whatever it was 15 minutes ago." It requires no training, but lags behind every sunrise, sunset, and passing cloud (`Full-Day RMSE = 2,325.33 kW`, `Daytime RMSE = 3,121.74 kW`).
2. **Linear Regression:** Draws one flat straight-line formula combining the 5 inputs (`Full-Day RMSE = 686.68 kW`, `Daytime RMSE = 905.79 kW`). It is much better than Persistence, but struggles with curved heat losses at high temperatures and drifts up to **467.21 kW** off zero during nighttime.

Comparing against these baselines proves our Compact Neural Network genuinely adds value: it cuts full-day RMSE by **79.30% vs. Persistence** and **29.89% vs. Linear Regression** (and **28.64% vs. Linear Regression** on daytime-only intervals).

---

### Step 2.7 — The Nighttime Physics Guard (`src/model/predict.py`)

In our early Colab v1 prototype, the raw neural network still predicted **61–91 kW of "ghost power"** in the middle of the night when `IRRADIATION == 0` (even in our v2 compact network, raw unguarded nighttime output could drift up to `123.96 kW`). In real life, solar panels cannot generate electricity in pitch darkness, nor can they generate negative power.

We fixed this permanently inside `apply_physics_guard()` in `src/model/predict.py`:

```python
# src/model/predict.py
preds = np.maximum(preds, 0.0)                         # Rule 1: Never predict negative kW
preds = np.where(irrad <= irrad_threshold, 0.0, preds) # Rule 2: Force 0.0 kW when sunlight <= 0.0001
return preds
```

Across all **215 low-sunlight/nighttime test slots** where `IRRADIATION <= 0.0001` (`211` strict zero-sunlight rows plus `4` twilight rows), our guarded model achieves an exact **`0.0000 kW` maximum error**, compared to `467.21 kW` maximum night drift for Linear Regression.

---

## Section 3: How to Use the Dashboard (Step-by-Step User Manual)

### Launching & Stopping the Dashboard

> First time setting up on a new laptop (Windows or Mac)? Follow the beginner-friendly **[Teammate Setup Guide](Teammate_Setup_Guide.md)** for `git clone`, `.venv`, and optional `.env` steps.

#### Quick Launch on Windows PowerShell
1. Open **Windows PowerShell** and navigate to the project folder:
   ```powershell
   cd C:\Users\User\Downloads\ai_mini_project
   ```
2. Launch the dashboard using the project's pre-installed Python environment (`.venv`):
   ```powershell
   .\.venv\Scripts\streamlit.exe run src/app/app.py
   ```
3. Wait ~3–5 seconds. Your browser opens automatically at **`http://localhost:8501`**.
4. **To stop the dashboard:** Click inside the PowerShell window and press **`Ctrl + C`**.

---

### Top Navigation Bar, Typography & Dynamic Weather Themes

At the top of every page sits a minimal icon-based navigation bar:
- **Left:** A small pixel sun emblem.
- **Center (4 icon buttons — hover to see labels):**
  1. **Sun Icon** → **Tab 1: Live Forecast**
  2. **Bar Chart Icon** → **Tab 2: Test on Real Data**
  3. **Chip / Neural Icon** → **Tab 3: Model Accuracy**
  4. **Robot Icon** → **Tab 4: AI Assistant**

The dashboard pairs clean, readable typography (**`Oxanium`** tabular digits for big KPI power readouts, **`JetBrains Mono`** for sensor badges and slider readouts, **`Pixelify Sans`** for display accents, and **`Inter`** for body text and assistant answers) with **automatic dynamic color themes**:
- **Day Theme (Warm Cream & Amber):** Normal daytime sunlight (`IRRADIATION > 0.0001`, normal temperatures, no fault).
- **High Heat Theme (Warm Peach & Deep Orange):** Triggered by clicking **High Heat**, or whenever Air Temp reaches `≥ 35 °C` or Panel Temp reaches `≥ 64 °C`.
- **Night Theme (Dark Starry Navy & Solar Gold):** Triggered whenever Sunlight drops to `0.00 kW/m²` (`Night Standby` mode).
- **Dropout Alert Theme (Dark Charcoal & Signal Orange):** Triggered when **Check for Inverter Faults** is turned on and actual daytime output drops more than **15%** below our model's expectation.

---

### Tab-by-Tab User Manual

#### Tab 1 — Live Forecast (Interactive "What-If" Simulator)

![Tab 1 Live Forecast in Day Cream theme showing Clear Noon preset at 12:30, 0.92 kW/m² sunlight, 25,327.8 kW predicted power, 59.8 °C panel temp, sliders, and 24-hour cycle curve](guide_images/tab1_day.png)

*Tab 1 in **Day Theme (`Clear Noon`)** — instant PyTorch prediction (`25,327.8 kW`, `86.9%` of peak capacity) with the interactive 24-hour cycle curve.*

![Tab 1 Live Forecast in Night dark navy theme showing Night preset at 02:15, 0.00 kW/m² sunlight, exact 0.0 kW predicted power, Night Standby badge, and starry pixel farm](guide_images/tab1_night.png)

*Tab 1 in **Night Theme (`Night`)** — switching sunlight to `0.00 kW/m²` automatically triggers the Nighttime Physics Guard (`0.0 kW` exact output) and switches the UI to dark navy.*

- **Purpose:** Test how weather and time of day change expected solar output in real time, and simulate inverter faults.
- **Left Column (Solar Scene + 4 Presets):**
  - Displays a live pixelated solar farm illustration with two floating badges: **Output (kW)** and **Sunlight (kW/m²)**.
  - **4 Quick Presets** below the scene:
    - **`Clear Noon`** (`12:30`, `0.92 kW/m²`, `31.0 °C` air, auto panel temp `59.8 °C`) → ~`25,327.8 kW`
    - **`High Heat`** (`14:00`, `0.95 kW/m²`, `38.0 °C` air, manual panel temp `69.0 °C`) → shows thermal efficiency loss
    - **`Night`** (`02:15`, `0.00 kW/m²`, `24.0 °C` air) → switches to Dark Theme + exact `0.0 kW` Night Standby
    - **`Dropout`** (`12:45`, `0.88 kW/m²`, simulated actual output `16,200 kW`) → triggers the `>15%` Inverter Fault Alert
- **Right Column (KPI Cards, Sliders & 24-Hour Curve):**
  - **Predicted Power Card:** Live PyTorch output in `kW` plus percentage of Plant 1's `29,150 kW` peak capacity.
  - **Panel Temp & Status Card:** Current panel temperature (`°C`), thermometer graphic, and status badge (`Normal Daytime`, `Night Standby`, or `Fault Alert`).
  - **Sliders:** Adjust **Time** (`00:00–23:45` in 15-min steps), **Sunlight** (`0.00–1.30 kW/m²`), and **Air Temp** (`15.0–45.0 °C`).
  - **`Auto-calculate panel temp` Toggle:** When **ON**, estimates panel heat automatically using the NOCT physics equation (`T_mod = T_amb + ((45 - 20)/800) × G_wm2`). Turn **OFF** to reveal a **Manual Panel Temp** slider (`15–75 °C`).
  - **`Check for Inverter Faults` Drawer:** Click to expand, turn on **Compare with actual observed output**, and enter a measured `kW` value. If daytime output drops more than **15%** below expected, an orange alert banner shows lost kW and estimated offline inverters (out of 22).
  - **24-Hour Cycle Curve:** Interactive chart plotting expected power across the whole 24-hour day, with a diamond marker at your selected time.

---

#### Tab 2 — Test on Real Data (Batch CSV Evaluation & Fault Detection)

![Tab 2 Test on Real Data showing CSV uploader, sample dataset buttons, 4 summary KPI cards, Actual vs Predicted plant power chart, and Fault Alerts table](guide_images/tab2_real_data.png)

*Tab 2 loaded with **Plant 1 Held-Out Test Days** (`5` unseen days, `474` rows) — comparing actual output against our PyTorch predictions and flagging intervals with `>15%` drops.*

- **Purpose:** Score an entire multi-day spreadsheet at once—ideal for testing unseen data during live demos.
- **Upload or Pick a Sample:**
  - **Upload Solar Weather & Power CSV:** Drag and drop any `.csv` file containing `DATE_TIME`, `IRRADIATION`, `AMBIENT_TEMPERATURE`, and `MODULE_TEMPERATURE` (optional `AC_POWER` column unlocks accuracy scores and fault alerts).
  - **`Load Plant 1 Test Days`:** 1-click loader for the 5 untouched future test days (`474` rows: `263` daytime, `211` strict zero-sunlight night rows).
  - **`Load Plant 2 Fault Test`:** 1-click loader for all 34 days of Plant 2 (`3,259` rows), showcasing real partial and full inverter outages.
- **4 Summary Cards:** Show **Daytime Error (RMSE)**, **Accuracy Score (R²)**, **Fault Alerts (`>15%` Drop)** with lost energy in MWh, and **Total Energy (MWh)**. A quiet strip underneath adds full-day error stats.
- **Interactive Chart (`Actual vs. Predicted Plant Power`):** Compares real power (blue dashed) against predicted power (amber line) with orange `×` markers on flagged drops and a zoom slider along the bottom.
- **Fault Alerts Table & `Download Results`:** Lists flagged intervals ranked by largest power loss (`Drop %` bar included). Click **`Download Results`** to save the full scored CSV with predictions and alert flags.

---

#### Tab 3 — Model Accuracy (Evidence & Diagnostic Charts)

![Tab 3 Model Accuracy showing the 4-model benchmark comparison table and 3 diagnostic charts covering training convergence, 5-day forecast vs actual, and error analysis](guide_images/tab3_accuracy.png)

*Tab 3 presenting our scientific proof: benchmark table comparing all 4 models plus convergence, forecast overlay, and residual/Plant 2 error analysis charts.*

- **Purpose:** Prove scientifically why we selected our Compact Neural Network and verify zero data leakage.
- **4-Model Comparison Table:** Compares Previous-Step Baseline (`Persistence`), Linear Regression, **Compact Neural Network (`BEST`)**, and Wide Neural Network across both Full-Day and Daytime-Only slices.
- **3 Diagnostic Charts:**
  1. **Training Convergence (Log Scale):** Shows our Compact network settling smoothly to its best validation checkpoint (Epoch 217), while the Wide network's Dropout causes noisy oscillations (Epoch 19).
  2. **5-Day Unseen Forecast vs. Actual:** Shows predictions hugging real midday peaks/cloud dips and sitting cleanly at `0 kW` overnight.
  3. **Error Analysis (3 Panels):** Shows (A) errors peak during fast cloud transitions, (B) our neural network avoids Linear Regression's nighttime drift, and (C) on Plant 2, healthy 22-inverter periods stay accurate (`755 kW` MAE) while partial inverter outages jump sharply (`6,146 kW` MAE).
- **`Technical Verification & Zero-Leakage Details` Drawer:** Expand to inspect saved file paths, exact 385-parameter architecture, random seed (`42`), train-only scaler row count (`2,209`), and non-overlapping calendar split timestamps.

---

#### Tab 4 — AI Assistant (Bonus Track: Live MCP Tools + Local RAG Guides)

![Tab 4 AI Assistant running in Verified Tool Planner deterministic fallback mode showing Inverter Health Assessment, 24,222.97 kW expected vs 1,900.00 kW observed, cited O&M checklist, and retrieved ChromaDB Sources Used](guide_images/tab4_assistant.png)

*Tab 4 running in **`Verified Tool Planner`** mode (zero Gemini API calls!) — executing all 3 real MCP tool calls locally (`predict_pv_power`, `check_inverter_health`, and `search_solar_knowledge_base`) with cited maintenance advice.*

- **Purpose:** Ask plain-English operational questions and receive quantitative, source-cited engineering advice.
- **Asking a Question:** Click one of the **3 Quick Questions**—`KL Live 6-Hr Forecast`, `Diagnose Inverter Fault`, or `High Heat Impact`—or type your own question and click **`Ask Assistant`**.
- **What Happens Behind the Scenes (MCP + RAG):**
  - Our app connects via the real **Model Context Protocol (MCP)** to `src/mcp_server/solar_mcp_server.py`, exposing **5 live tools**: `fetch_weather_forecast`, `estimate_module_temp`, `predict_pv_power`, `check_inverter_health`, and `search_solar_knowledge_base`, plus the verified `solar://model/metadata` resource.
  - When searching guides, **RAG** queries our local **ChromaDB** vector store (`data/chroma_db/`) indexed over 3 solar manuals (`data/knowledge_base/`): PV inverter maintenance & safety (LOTO), panel thermal physics (NOCT), and Malaysia Solar ATAP 2026 dispatch rules.
- **Reading the Output:**
  - **Assistant Answer Card:** Displays the mode (`Live AI (gemini-...)` or `Verified Tool Planner`), number of tool checks, run time, and cited answer.
  - **Sources Used:** Lists every retrieved manual section with its relevance percentage (e.g., `74% match`).
  - **`View Agent Tool Steps & MCP Trace` & `Download Trace JSON`:** Expand to inspect the exact inputs, outputs, and millisecond timing of every single MCP tool call—or download the JSON audit file for grading proof.
  - **`How This Assistant Works (MCP + RAG)` Drawer:** Includes a **`Verify MCP Handshake`** button that tests the live client-server connection and confirms all 5 tools are discovered without spending any Gemini API quota.
- **Automatic Deterministic Fallback:** If `GEMINI_API_KEY` is missing, internet drops, or Gemini hits a free-tier limit, the assistant seamlessly switches to our built-in **Verified Tool Planner** (`deterministic_mcp_fallback`). It calls the **exact same 5 MCP tools, PyTorch model, and ChromaDB guides**—ensuring demos never crash.

---

## Section 4: Important Limitations & Things to Watch Out For

Being upfront about what a system *cannot* do is essential for real-world engineering and lecturer Q&A:

1. **Single-Plant & Short 34-Day Window:**  
   Our model was trained on 34 days of Plant 1 data (`2020-05-15` to `2020-06-17`—roughly one dry-season month). It has not seen seasonal changes such as Malaysia's monsoon months, winter sun angles, long-term dust buildup (soiling), or multi-year panel aging. Deploying it on a smaller rooftop system or a different farm requires retraining or scaling by peak plant capacity.
2. **Cross-Plant Dropouts (Plant 2):**  
   Weather sensors alone cannot predict sudden equipment failures like tripped breakers, blown combiner fuses, or offline inverters. On Plant 2 (~10% daytime zero-power anomalies), our model predicts what a *healthy 22-inverter plant* should output. That causes high raw error on outage days—not because the weather model broke, but because the gap itself acts as our **fault detector**.
3. **NOCT Panel Temperature Approximation:**  
   Live weather websites (like Open-Meteo) report air temperature and sunlight, not solar panel surface temperature. We bridge that gap using the standard NOCT physics formula (`NOCT = 45 °C`). While reliable as a baseline, this formula ignores local wind speed (which cools panels down) and roof mounting airflow, so actual panel temperature can differ by a few degrees on windy days.
4. **15-Minute Resolution & Fast Cloud Spikes:**  
   Our dataset records snapshots every 15 minutes from a single weather sensor. Fast-moving clouds can shade the single pyranometer while most of the 22 panel arrays stay sunlit (or vice versa), creating brief "cloud-edge" surges faster than 15 minutes. That spatial/timing mismatch (along with a temporary 2-inverter dropout) accounts for our largest Plant 1 test error (`-3,861.30 kW` on `2020-06-14 14:00`).
5. **Local Hosting & Free-Tier API Limits:**  
   - Tabs 1, 2, and 3 work **100% offline**, as do the PyTorch model and local ChromaDB guides. However, **internet access** is required in Tab 4 to fetch live Open-Meteo Kuala Lumpur weather and to use live Gemini reasoning.
   - Gemini's free tier enforces strict daily request limits (**20 requests per day — RPD — per model** on common free-tier models, resetting daily at **4:00 PM MYT / midnight UTC-8**). Because a single multi-step agent question can use 2–4 requests, our orchestrator fails over cleanly across models and falls back automatically to the **zero-quota deterministic MCP planner** so the assistant always works reliably.

---

## Section 5: Plain-English Glossary of All Acronyms & Terms

| Term | Plain-English Meaning | Example From Our Project |
| :--- | :--- | :--- |
| **ANN** | *Artificial Neural Network* — software inspired by brain neurons that learns curved patterns from examples instead of hard-coded rules. | Our PyTorch `SolarBrain_v1_compact` model trained on Plant 1 weather & power. |
| **MLP** | *Multi-Layer Perceptron* — the classic, clean type of ANN where numbers flow forward through stacked layers of connected neurons. | `5 → 16 → 16 → 1` (5 inputs, two 16-neuron hidden layers, 1 power output). |
| **MAE** | *Mean Absolute Error* — average size of prediction misses in plain kW (treats all misses equally). | `232.76 kW` full-day MAE (`419.49 kW` daytime) on a ~29,150 kW peak plant. |
| **MSE** | *Mean Squared Error* — average of squared errors; heavily punishes big misses and is used as the training math objective. | Our model's best scaled validation MSE was `0.002283` at Epoch 217. |
| **RMSE** | *Root Mean Squared Error* — square root of MSE, putting the score back in `kW` while still penalizing large spikes more than MAE. | `481.45 kW` full-day RMSE (`646.35 kW` daytime) — 79.3% lower than Persistence. |
| **R²** | *Coefficient of Determination* — score from `0` to `1` (0%–100%) showing how much of the real power ups and downs our model explains. | `0.9966` full-day (`99.66%`) and `0.9934` daytime-only (`99.34%`). |
| **Epoch** | One complete study pass through every row in the training dataset. | Compact model found its best checkpoint at **Epoch 217** (stopped at 257). |
| **Weights & Biases** | The adjustable multiplier knobs (weights) and starting offsets (biases) inside a neural network learned during training. | Our winning compact model has exactly **385** weights and biases total. |
| **ReLU** | *Rectified Linear Unit* (`max(0, x)`) — a simple gate after each hidden layer that lets neural networks bend into smooth curves. | Placed after each hidden layer in `SolarMLP` to learn curved heat & sunlight effects. |
| **Dropout** | A training trick that randomly switches off a fraction of neurons each step to fight overfitting in very large networks. | `Dropout = 0.1` (10%) was tested in `v2_wide`, where it added noise on our small 5-feature dataset. |
| **Overfitting** | When a model memorizes quirks and noise in the training days instead of learning general physics, hurting accuracy on new days. | Prevented via compact architecture, validation checks, and Early Stopping. |
| **Early Stopping** | Watching validation error every epoch, halting training if it stops improving for `patience` rounds, and restoring the best snapshot. | Patience = `40` epochs; stopped `v1_compact` at 257 and rewound to Epoch `217`. |
| **StandardScaler** | A ruler that rescales every column to average `0` and standard spread `1` so large numbers don't drown out small numbers. | Fit **only** on the `2,209` training rows (`x_scaler.joblib`, `y_scaler.joblib`). |
| **Data Leakage** | Accidentally letting future or test-set information sneak into training or scaling, giving fake, overly optimistic accuracy scores. | Prevented by zero shuffling, strict date checks, and train-only scaling. |
| **Chronological Split** | Dividing time-ordered records strictly by date (earlier days to train, middle days to validate, final unseen days to test). | 70% Train (`May 15–Jun 08`), 15% Val (`Jun 08–Jun 13`), 15% Test (`Jun 13–Jun 17`). |
| **EDA** | *Exploratory Data Analysis* — inspecting raw data for bugs, missing slots, and anomalies before building any AI model. | Caught Plant 1's `DD-MM-YYYY` date mismatch and the 10× DC/AC scaling anomaly. |
| **NOCT** | *Nominal Operating Cell Temperature* — physics rule estimating solar panel temperature from air temperature and sunlight (`NOCT = 45 °C`). | `T_mod = T_amb + ((45 - 20)/800) × G_wm2`, used for live Open-Meteo forecasts & Tab 1 auto-temp. |
| **kW vs. kWh vs. MWh** | **kW** = instantaneous power right now (like car speed); **kWh** = energy produced over time (like distance); **1 MWh = 1,000 kWh**. | Peak power is `29,150 kW`; 5 unseen Plant 1 test days produced `753.20 MWh` of energy. |
| **MCP** | *Model Context Protocol* — an open standard letting an AI assistant discover and call real external Python tools cleanly. | `solar_mcp_server.py` exposes 5 real tools (`predict_pv_power`, etc.) over stdio JSON-RPC. |
| **RAG** | *Retrieval-Augmented Generation* — searching trusted local manuals first so an AI cites real facts instead of making things up. | Searches our 3 solar guides (`data/knowledge_base/`) and prints match scores + source files. |
| **ChromaDB** | A lightweight local vector database that stores document sections by meaning so RAG can find relevant paragraphs offline. | Stored locally in `data/chroma_db/`, indexing 13 sections across 3 engineering guides. |
| **`.venv`** | *Virtual Environment* — an isolated project folder holding the exact Python version and libraries needed so nothing conflicts. | Houses PyTorch, Streamlit, Plotly, MCP, ChromaDB, and scikit-learn (`.\.venv\Scripts\...`). |
| **API / RPM / RPD** | **API** = a doorway letting apps talk over the internet; **RPM** = requests per minute limit; **RPD** = requests per day limit. | Open-Meteo weather API (free) & Gemini API (free tier; fallback keeps demos running offline). |

---

## Section 6: Quick Team Q&A Cheat Sheet (For Live Demo & Defense)

1. **Q: Why did you pick the smaller neural network (`385` parameters) instead of the larger one (`3,009` parameters)?**  
   **A:** With only 5 clean physical inputs, the compact `5 → 16 → 16 → 1` network learned the true sunlight-and-heat curve smoothly and reached a lower validation error (`417.87 kW` RMSE at Epoch 217). The larger network used Dropout (`0.1`), which added random training jitter on a precise regression task and stalled higher (`524.45 kW` validation RMSE), so our pipeline objectively selected the compact winner without peeking at the test set.

2. **Q: How did you guarantee zero data leakage?**  
   **A:** We split Plant 1 strictly in calendar order—first 70% for training, next 15% for validation, and final 15% as untouched future test days—with automated code assertions confirming zero timestamp overlap. Both `StandardScaler` objects were fit exclusively on the `2,209` training rows, and model selection used only validation error.

3. **Q: Is Gemini predicting the solar power in your app?**  
   **A:** No—100% of solar power forecasts are computed locally by our own trained PyTorch neural network (`models/solar_ann_best.pt`). Gemini is only used inside optional Tab 4 as a coordinator that calls our real MCP tools (which run our PyTorch model) and reads our local ChromaDB manuals to write cited maintenance advice, with a built-in fallback planner when Gemini is unavailable.

4. **Q: Why did the model's error jump so sharply when tested on Plant 2?**  
   **A:** Plant 2 has ~10% daytime inverter-dropout anomalies (nearly half of its daytime readings have 1 to 21 inverters offline, plus `141` full `0/22` outages), whereas our model was trained on healthy Plant 1 weather physics. When all 22 inverters at Plant 2 are healthy, our model stays accurate (`754.60 kW` MAE); during partial inverter outages, the huge gap between predicted and actual power (`6,146.08 kW` MAE) turns our model into a reliable fault detector.

5. **Q: Why do you evaluate both Full-Day and Daytime-Only accuracy?**  
   **A:** Roughly 45% of all 15-minute readings happen at night when solar power is zero, which naturally makes full-day error look smaller and inflates `R²`. Reporting Daytime-Only metrics (`IRRADIATION > 0`) proves genuine forecasting skill during active sunlight—where our model still achieves `R² = 0.9934` and beats Linear Regression by `28.64%` RMSE.

6. **Q: What happens if the internet or Gemini API quota fails during a live demo?**  
   **A:** Tabs 1, 2, and 3 run completely offline using our saved PyTorch weights, so core forecasting and CSV batch evaluation are 100% unaffected. In Tab 4, our orchestrator catches missing keys, timeouts, or daily quota limits automatically and switches to our **Verified Tool Planner** (`deterministic_mcp_fallback`), executing the exact same real MCP tool calls, PyTorch inference, and local ChromaDB RAG search with full downloadable JSON traces.
