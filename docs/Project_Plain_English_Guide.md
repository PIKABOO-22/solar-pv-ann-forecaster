# SolarBrain PV Power Forecasting System — Plain-English Project Guide

**Course:** SMJE 3203 Artificial Intelligence (MJIIT, UTM · Sem I 2026/2027)  
**Group 4:** Loo Jia Jun (M1 — Data & Modeling), Kok Kar Leong (M2 — Dashboard & UI), Boey Zhong Han (M3 — AI Assistant, Evaluation & Docs)  
**Model:** Single compact PyTorch neural network — **`SolarBrain`** (`5 → 16 → 16 → 1`, `385` trainable parameters)  
**App:** **VOLTCAST** — clean **2-Tab** Streamlit Dashboard (**Tab 1:** Slider-only Live Forecast · **Tab 2:** Gemini-style AI Assistant)

> **Live Dashboard:** [Open on Streamlit Community Cloud](https://solar-pv-ann-forecaster-ukgtnao5ctjf2hvsnbjabb.streamlit.app/) *(zero installation required)*  
> Want to run it on your own laptop? Read the **[Teammate Setup Guide](Teammate_Setup_Guide.md)** or visit the **[repository README](../README.md)**.

---

## 1. Big-Picture Overview & How Deployment Works

### What Problem Does Our Project Solve?
Solar farms produce clean electricity, but output rises and falls every few minutes with sun angle, passing clouds, and panel heat. Our system answers two practical questions:

1. **Expected Power:** Given sunlight, air temperature, panel temperature, and time of day, how many kilowatts (kW) *should* a healthy 22-inverter solar plant produce right now?
2. **Fault Detection:** If the sky is bright and sunny yet actual plant output drops more than **15%** below expected, our dashboard flags a maintenance alert so engineers can check for tripped inverters or blown fuses.

### How the Whole System Fits Together

![System overview flowchart showing Raw Kaggle CSVs feeding the Local PyTorch SolarBrain model and the 2-Tab Streamlit Dashboard, with Gemini clearly marked as an optional Tab 2 tool coordinator only](guide_images/diagram_system_overview.png)

1. **Raw Kaggle CSVs (`data/raw/` → `data/processed/`):** 34 days of real 15-minute weather sensor logs paired with electricity produced by 22 inverters at Plant 1 (`3,157` plant-total rows), plus Plant 2 (`3,259` rows) kept separate to stress-test inverter outages.
2. **Local PyTorch `SolarBrain` (`models/solar_ann_best.pt`):** One clean, compact neural network we trained ourselves from scratch on Plant 1's earlier days. It takes 5 numbers and predicts plant `AC_POWER` in milliseconds—completely offline at RM 0 cost.
3. **2-Tab VOLTCAST Dashboard (`src/app/app.py`):** Loads our saved model so anyone can scrub weather sliders on Tab 1 or ask the **Tab 2 AI Assistant** for live worldwide forecasts (scaled to our 29.15 MW reference plant) and cited maintenance advice.

> **PyTorch vs. Gemini (Crucial Distinction):**  
> **Our local PyTorch `SolarBrain` model makes 100% of the solar power predictions.** Tab 1 never calls Gemini at all. Inside Tab 2 (**AI Assistant**), Gemini *never* invents power numbers—it only coordinates our 5 local MCP tools (which run our real PyTorch model and live Open-Meteo weather) and reads our 3 local engineering manuals, then summarizes the results. If no Gemini key is set or daily quota runs out, our built-in **Verified Tool Planner** runs the exact same tools with **0 Gemini API calls**.

### `.py` vs. `.pt` / `.joblib` — Recipe vs. Saved Memory
Newcomers often wonder why there are both Python code files and binary files inside `models/`:

| File Type | Plain-English Analogy | Actual Files in Our Repo |
| :--- | :--- | :--- |
| **`.py` (Python code)** | **The readable recipe.** Instructions telling the computer *how* to prepare data, build layers, train, and make predictions. | `src/model/prepare_data.py`, `train.py`, `predict.py`, `evaluate.py` |
| **`.pt` (PyTorch checkpoint)** | **The saved brain memory.** Stores the exact `385` trained numbers (weights & biases) learned during training—no retraining needed to use the app! | `models/solar_ann_best.pt` |
| **`.joblib` (Saved rulers)** | **The saved measuring rulers.** Stores the exact average and spread (`StandardScaler`) learned from the `2,209` training rows so new slider values are scaled identically. | `models/x_scaler.joblib`, `models/y_scaler.joblib`, `models/linear_baseline.joblib` |
| **`.json` (Readable logs)** | **The fact sheet.** Stores settings, seed (`42`), accuracy scores, and epoch-by-epoch training error. | `models/model_config.json`, `models/training_history.json` |

### How Streamlit Deploys Our Model in 4 Steps (When You Move a Slider)
Every time you drag a slider on Tab 1:
1. **Read the 5 inputs:** Streamlit grabs `Time` (converted to `hour_sin` and `hour_cos`), `Sunlight` (`IRRADIATION`), `Air Temp`, and `Panel Temp` (either auto-estimated by NOCT or set manually).
2. **Scale with frozen rulers:** `SolarPowerPredictor` (loaded once at startup via `@st.cache_resource`) runs `x_scaler.transform()` using the saved `models/x_scaler.joblib`.
3. **Run `SolarBrain`:** Those 5 scaled numbers pass through `models/solar_ann_best.pt` (`5 → 16 → 16 → 1`) in under 1 millisecond, and `y_scaler.inverse_transform()` converts the answer back into kilowatts (`kW`).
4. **Apply the safety guard & update screen:** `apply_physics_guard()` forces exact `0.0 kW` when sunlight is `≤ 0.0001 kW/m²` and clamps negatives to `0.0`, then updates the KPI cards, pixel solar scene, theme color, and 24-hour curve immediately.

### Why We Use Streamlit Instead of Google Colab
- **Colab is for experiments; Streamlit is a real app:** Colab notebooks show code cells, require manual re-runs, and shut down when idle—great for exploration, confusing for plant operators or lecturers.
- **Clean, shareable deployment:** Streamlit turns our exact Python `SolarPowerPredictor` into a point-and-click web dashboard that runs locally in `.venv` (100% offline for Tab 1) or online via a single Streamlit Community Cloud link.

---

## 2. Section-by-Section Code Walkthrough (`prepare_data.py`, `train.py`, `predict.py`)

We keep our modeling code in **4 short, single-purpose Python files** under `src/model/` so every team member can read and explain 100% of it during Q&A:

| File | Plain-English Job |
| :--- | :--- |
| `src/model/prepare_data.py` | Cleans raw Kaggle CSVs, fixes date mismatch, sums 22 inverters, adds cyclical time, splits chronologically (`70/15/15`). |
| `src/model/train.py` | Scales safely (train only), runs Persistence & Linear baselines, trains single `SolarBrain` model with early stopping, saves `.pt` + `.joblib`. |
| `src/model/predict.py` | Holds the single `SolarBrain` class, NOCT helper, nighttime physics guard, and reusable `SolarPowerPredictor` loader. |
| `src/model/evaluate.py` | Benchmarks Baselines vs. `SolarBrain` on Full-Day, Daytime-Only, and Plant 2 outage data; generates `docs/model_evaluation.md` and `docs/figures/` for our slides/report. |

Below is a section-by-section walkthrough using **real snippets copied directly from our files**.

---

### 2.1 Imports, Random Seed (`42`), and CPU Setup (`src/model/train.py`)

```python
# src/model/train.py
SEED = 42
HIDDEN_DIM = 16
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
MAX_EPOCHS = 300
EARLY_STOP_PATIENCE = 40

def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
```

- **Why set a random seed (`42`)?** Neural networks start with random starting guesses for their 385 weights and shuffle mini-batches during training. Fixing `SEED = 42` across Python, NumPy, and PyTorch means every teammate who re-runs `train.py` gets the **exact same results** (Epoch `217`, RMSE `481.45 kW`).
- **Why CPU?** Inside `train_solar_brain()`, we set `device = torch.device("cpu")`. Because `SolarBrain` only has `385` parameters and `2,209` training rows, training takes just a few seconds on any normal laptop CPU—no GPU required!

---

### 2.2 Data Loading, Date Parsing, Summing 22 Inverters & Cyclical Time (`src/model/prepare_data.py`)

Our EDA (`docs/eda_summary.md`) caught two critical traps in the raw Kaggle CSVs:
1. **Timestamp mismatch:** `Plant_1_Generation_Data.csv` uses day-first dates (`15-05-2020 00:00`), whereas the other 3 CSVs use year-first (`2020-05-15 00:00:00`). Passing explicit format strings prevents scrambled dates.
2. **DC scaling mismatch:** Plant 1's `DC_POWER` is ~`10.22×` larger than its `AC_POWER`, while Plant 2's ratio is ~`1.02×`. So we forecast plant-total **`AC_POWER`** (consistent kW units) and keep Plant 2 strictly as a separate outage test.

```python
# src/model/prepare_data.py
gen_df["DATE_TIME"] = pd.to_datetime(gen_df["DATE_TIME"], format=gen_dt_format)
weather_df["DATE_TIME"] = pd.to_datetime(
    weather_df["DATE_TIME"], format=weather_dt_format
)

gen_df["IS_ACTIVE"] = (gen_df["AC_POWER"] > 0).astype(int)

plant_gen = (
    gen_df.groupby("DATE_TIME", as_index=False)
    .agg(
        AC_POWER=("AC_POWER", "sum"),
        INVERTER_COUNT=("SOURCE_KEY", "nunique"),
        ACTIVE_INVERTERS=("IS_ACTIVE", "sum"),
    )
)

merged = pd.merge(plant_gen, weather_clean, on="DATE_TIME", how="inner")
merged = merged.sort_values("DATE_TIME").reset_index(drop=True)

fractional_hour = (
    merged["DATE_TIME"].dt.hour + merged["DATE_TIME"].dt.minute / 60.0
)
merged["hour_sin"] = np.sin(2.0 * np.pi * fractional_hour / 24.0)
merged["hour_cos"] = np.cos(2.0 * np.pi * fractional_hour / 24.0)
```

- **`groupby("DATE_TIME")...sum()`:** Plant 1 has 22 separate inverters reporting every 15 minutes (`68,778` rows). Summing them gives one clean plant-wide power total per timestamp (`3,157` aligned rows after dropping `1` gen-only and `25` weather-only missing slots).
- **`how="inner"`:** Keeps only timestamps where *both* power and weather sensors exist—we drop missing slots rather than inventing fake data across multi-hour gaps.
- **Why `hour_sin` and `hour_cos`?** With raw hour integers (`0–23`), `23:00` and `00:00` look far apart (`23` units), even though they are 1 hour apart on a clock! Sine and cosine place time smoothly onto a 24-hour circle, and using `hour + minute/60` preserves exact 15-minute steps (`13:30` = `13.5`).

---

### 2.3 Chronological 70/15/15 Split & Train-Only `StandardScaler`

If we randomly shuffled time-series rows before splitting, the model could peek at `12:15` and `12:45` to cheat on `12:30` (**data leakage**). Instead, we slice strictly by calendar order and assert zero overlap:

![Chronological timeline bar showing 70% Train (2,209 rows), 15% Validation (474 rows), and 15% Unseen Test (474 rows) from May 15 to Jun 17, 2020 with StandardScaler fit strictly on Train only](guide_images/diagram_chronological_split.png)

```python
# src/model/prepare_data.py
train_end = int(n_total * train_ratio)              # 2,209 rows (69.97%)
val_end = int(n_total * (train_ratio + val_ratio))  # + 474 rows (15.01%)

train_df = df.iloc[:train_end].copy().reset_index(drop=True)
val_df = df.iloc[train_end:val_end].copy().reset_index(drop=True)
test_df = df.iloc[val_end:].copy().reset_index(drop=True)  # final 474 rows (15.01%)

assert train_df["DATE_TIME"].max() < val_df["DATE_TIME"].min()
assert val_df["DATE_TIME"].max() < test_df["DATE_TIME"].min()
```

Next, inside `src/model/train.py`, we put every column onto a balanced scale (average `0`, spread `1`) so sunlight (`0–1.2`) isn't drowned out by power (`0–29,150`). Crucially, `.fit()` runs **ONLY on `X_train` and `y_train`**, never on validation or test rows:

```python
# src/model/train.py
x_scaler = StandardScaler().fit(X_train)
y_scaler = StandardScaler().fit(y_train.reshape(-1, 1))

joblib.dump(x_scaler, MODELS_DIR / "x_scaler.joblib")
joblib.dump(y_scaler, MODELS_DIR / "y_scaler.joblib")

X_train_s = x_scaler.transform(X_train)
y_train_s = y_scaler.transform(y_train.reshape(-1, 1))
X_val_s = x_scaler.transform(X_val)
y_val_s = y_scaler.transform(y_val.reshape(-1, 1))
X_test_s = x_scaler.transform(X_test)
```

- **`.fit()`** learns the ruler (mean & standard deviation) from past training days only.
- **`.transform()`** applies that exact frozen ruler unchanged to validation and unseen future test days.

---

### 2.4 The `SolarBrain` Class (`src/model/predict.py`)

We keep exactly **one** clean neural network class (`SolarBrain`) instead of juggling multiple architectures. It is small enough to draw on a whiteboard and defend line by line:

![SolarBrain neural network architecture diagram showing 5 inputs, 16 ReLU hidden neurons, 16 ReLU hidden neurons, and 1 output totaling 385 trainable weights and biases, plus the .py to .pt/.joblib to Streamlit deployment and nighttime guard flow](guide_images/diagram_solarbrain_architecture.png)

```python
# src/model/predict.py
class SolarBrain(nn.Module):
    def __init__(self, input_dim: int = 5, hidden_dim: int = 16) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.network = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
```

- **Layer math (`385` total weights & biases):**
  - `Linear(5, 16)`: `5 × 16` weights + `16` biases = **`96`**
  - `Linear(16, 16)`: `16 × 16` weights + `16` biases = **`272`**
  - `Linear(16, 1)`: `16 × 1` weights + `1` bias = **`17`**
  - **Total:** `96 + 272 + 17 = 385` learnable knobs!
- **What `nn.ReLU()` does:** ReLU (*Rectified Linear Unit*, `max(0, x)`) turns negative intermediate numbers into `0`. Stacking simple bends lets `SolarBrain` learn smooth curves—like panels losing efficiency when very hot—that a straight line cannot capture.
- **Why only 385 parameters?** With 5 clean physical features and `2,209` training rows, a compact network learns the real sunlight-to-power physics smoothly with minimal risk of memorizing noise (**overfitting**).

---

### 2.5 The Training Loop & Early Stopping (`src/model/train.py`)

```python
# src/model/train.py
for epoch in range(1, MAX_EPOCHS + 1):
    # 1. Training pass over mini-batches
    model.train()
    for xb, yb in train_loader:
        optimizer.zero_grad()          # Clear gradients from the previous batch
        preds = model(xb)              # Forward pass: guess AC_POWER
        loss = criterion(preds, yb)    # Measure squared error (MSE)
        loss.backward()                # Backprop: see how each knob caused the error
        optimizer.step()               # Adam nudges the 385 knobs slightly (lr=0.001)

    # 2. Validation pass (no gradient updates)
    model.eval()
    with torch.no_grad():
        val_preds = model(X_val_t)
        epoch_val_loss = float(criterion(val_preds, y_val_t).item())

    # 3. Best-validation checkpointing & early stopping
    if epoch_val_loss < best_val_loss - 1e-7:
        best_val_loss = epoch_val_loss
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= EARLY_STOP_PATIENCE:
        break

model.load_state_dict(best_state)      # Rewind to best Epoch 217!
```

| Line | Plain-English Meaning |
| :--- | :--- |
| `for epoch in range(1, MAX_EPOCHS + 1)` | One **epoch** = one full study pass over all `2,209` training rows (in mini-batches of `64`). |
| `optimizer.zero_grad()` | Wipes the scratchpad clean so gradients from the previous batch don't stack up. |
| `preds = model(xb)` | **Forward pass:** feeds 64 weather snapshots through `SolarBrain` to get 64 guesses. |
| `loss = criterion(preds, yb)` | Measures **MSE** (average squared difference between guesses and real power). |
| `loss.backward()` | Works backward to calculate which of the 385 knobs pushed the guess too high or low. |
| `optimizer.step()` | Nudges every knob slightly in the better direction using **Adam** (`learning_rate = 0.001`). |
| `with torch.no_grad():` | Grades `SolarBrain` on the **474 unseen validation rows** *without* letting it learn from them. |
| `copy.deepcopy(model.state_dict())` | Saves a photo of the weights whenever validation error hits a new record low. |
| `if epochs_without_improvement >= 40: break` | Stops early after 40 stale epochs (halted at Epoch `257`), then **rewinds to best Epoch `217`** (`Val RMSE = 417.87 kW`, `Val MSE = 0.00228301`). |

---

### 2.6 Baselines & Saving `.pt` + `.joblib` (`src/model/train.py`)

Before trusting a neural network, we compare it against two simple baselines on the exact same untouched `474` future test days:

```python
# src/model/train.py
# Persistence: P_hat(t) = P(t - 1), seeded at t=0 by last validation timestamp
y_test_persist = np.concatenate([[val_df[TARGET_COL].iloc[-1]], y_test[:-1]])
persist_test_metrics = compute_metrics(y_test, y_test_persist)

# Linear Regression (OLS)
lin_reg = LinearRegression().fit(X_train_s, y_train)
joblib.dump(lin_reg, MODELS_DIR / "linear_baseline.joblib")
...
best_model_path = MODELS_DIR / "solar_ann_best.pt"
torch.save(model.state_dict(), best_model_path)
```

| Model (`Plant 1` Untouched Test Set) | Full-Day MAE | Full-Day RMSE | Full-Day R² | Daytime RMSE | Daytime R² |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Persistence** (`guess = 15 min ago`) | 1,218.70 kW | 2,325.33 kW | 0.9200 | 3,121.74 kW | 0.8456 |
| **Linear Regression** (straight-line fit) | 448.03 kW | 686.68 kW | 0.9930 | 905.79 kW | 0.9870 |
| **`SolarBrain` (385 params — Our Model)** | **232.76 kW** | **481.45 kW** | **0.9966** | **646.35 kW** | **0.9934** |

- Cuts full-day RMSE by **79.30% vs. Persistence** and **29.89% vs. Linear Regression** (and **28.64%** daytime-only vs. Linear Regression).
- Full Plant 1 + Plant 2 diagnostics and report-ready plots stay saved in **[docs/model_evaluation.md](model_evaluation.md)** and `docs/figures/` for our presentation slides and final report.

---

### 2.7 Live Prediction & the Nighttime Physics Guard (`src/model/predict.py`)

Without a physics rule, even a well-trained neural network can output small "ghost" power at midnight (up to **`123.96 kW`** raw drift in our test set; Linear Regression drifted up to **`467.21 kW`**!). Real solar panels cannot produce electricity in darkness or produce negative power. `apply_physics_guard()` enforces both laws of physics cleanly:

```python
# src/model/predict.py
def apply_physics_guard(
    predictions_kw: np.ndarray,
    irradiation: np.ndarray,
    irrad_threshold: float = DEFAULT_IRRAD_THRESHOLD,
) -> np.ndarray:
    preds = np.maximum(preds, 0.0)
    preds = np.where(irrad <= irrad_threshold, 0.0, preds)
    return preds
```

- **Line 1:** Clamps any negative guess to `0.0 kW`.
- **Line 2:** Whenever sunlight is `≤ 0.0001 kW/m²` (all `215` dark/twilight test rows), forces the output to **exact `0.0 kW`** (`0.0000 kW` maximum night error!).
- At the end of `train.py`, a built-in smoke test checks that `SolarPowerPredictor` reproduces every test prediction to `0.00e+00 kW` difference and returns `0.0 kW` at `02:15`.

---

## 3. VOLTCAST 2-Tab Dashboard User Manual

### Launching & Stopping the App

> New to Python or GitHub? Follow the full step-by-step **[Teammate Setup Guide](Teammate_Setup_Guide.md)** (online link, Windows/Mac setup, optional key, and safe Git pushing).

```powershell
# Start locally (Windows PowerShell)
cd C:\Users\User\Downloads\ai_mini_project
.\.venv\Scripts\streamlit.exe run src/app/app.py
```

Your browser opens at **`http://localhost:8501`**. To stop the app, click inside the PowerShell window and press **`Ctrl + C`**.

### VOLTCAST Top Navigation Bar & Dynamic Weather Themes
- **Left (2 clean pixel icon buttons — hover for labels):**
  1. **Sun Icon** → **Tab 1: Live Forecast** (slider-only operator screen)
  2. **Robot Icon** → **Tab 2: AI Assistant** (Gemini-style MCP + RAG chat)
- **Center:** Crisp **`VOLTCAST`** brand title.
- **Right:** Live system status pill (updates automatically when Tab 2 runs an analysis in the background!).
- **4 Automatic Weather Themes (with smooth radial ripple transition):**
  - **Day (Warm Cream & Amber):** Normal daytime sunlight (`06:00–19:30`, comfortable temperatures, no fault).
  - **High Heat (Warm Peach & Deep Orange):** Triggered whenever Air Temp `≥ 35 °C` or Panel Temp `≥ 64 °C`.
  - **Night (Dark Starry Navy & Solar Gold):** Triggered at night hours or whenever Sunlight drops to `0.00 kW/m²` (`Night Standby` mode).
  - **Dropout Alert (Dark Charcoal & Signal Orange):** Triggered when **Check for Inverter Faults** is turned on and actual daytime power drops `>15%` below `SolarBrain`'s expected output.

---

### Tab 1 — Live Forecast (Slider-Only Operator Workspace)

![VOLTCAST Tab 1 Live Forecast at 12:30 daytime showing the VOLTCAST header, dynamic sky, amber sliders, NOCT card, collapsed Check for Inverter Faults, and 24-hour cycle curve](guide_images/tab1_live_day.png)

*Tab 1 at **`12:30` (Day Theme)** — dynamic time-synced pixel sky, amber sliders with smart hour-based sunlight caps, NOCT auto panel-temp card, collapsed **`Check for Inverter Faults`**, and instant local PyTorch prediction (`0` Gemini calls).*

![VOLTCAST Tab 1 Live Forecast at 03:00 Night Standby showing starry dark navy theme, Night Locked (0.00) sunlight slider, exact 0.0 kW output, and visible 24-hour cycle curve with 03:00 marker](guide_images/tab1_live_night.png)

*Tab 1 at **`03:00` (Night Standby Theme)** — moving `Time of Day` into nighttime automatically locks Sunlight to **`Night Locked (0.00)`**, enforces exact **`0.0 kW`** via the Nighttime Physics Guard, switches the UI to starry dark navy, and keeps the 24-hour cycle curve visible with the **`03:00`** marker.*

- **Left Column (Dynamic Pixel Solar Farm Scene):**
  - Live pixel sky and solar farm illustration synchronized smoothly with the **Time of Day** slider (dawn, bright midday sun, golden afternoon, starry night moon, plus hot/fault cues) with floating **Output (kW)** and **Sunlight (kW/m²)** badges.
  - No clutter: the old preset buttons and CSV drawer were removed from Tab 1 so every demo stays focused on live physics sliders.
- **Right Column (KPI Cards, Smart Amber Sliders & 24-Hour Curve):**
  - **Predicted Power Card** (tabular `Oxanium` readout + `%` of `29,150 kW` peak) and **Panel Temp / NOCT Card** (thermometer graphic + `NORMAL DAYTIME` / `NIGHT STANDBY` / `FAULT ALERT` badge).
  - **`Time of Day` Slider (`00:00–23:45`, 15-min steps):** Automatically adjusts the realistic maximum sunlight cap based on solar elevation!
  - **`Sunlight Irradiance` Slider (Smart Hour-Based Cap):** Daytime shows `Max X.XX kW/m²` matched to your chosen hour; nighttime locks automatically to **`Night Locked (0.00)`** so you can never accidentally dial impossible noon sunlight at `03:00`.
  - **`Ambient Air Temp` Slider (`15.0–45.0 °C`) & `Auto-calculate panel temp` Toggle:** When **ON**, estimates panel heat using the NOCT equation (`T_mod = T_amb + ((45 − 20)/800) × G_wm2`). Turn **OFF** to unlock the **Manual Panel Temp** slider (`15–75 °C`).
  - **`Check for Inverter Faults` Expander:** Collapsed by default; turn on **Compare with actual observed output** to enter any measured `kW` and test the `>15%` daytime inverter fault alert.
  - **24-Hour Cycle Curve:** Always visible—tracing expected power across the whole 24-hour day with a clear marker at your selected time (including `03:00` during Night Standby).

---

### Tab 2 — AI Assistant (Gemini-Style Robot Chat + Worldwide MCP & RAG)

![VOLTCAST Tab 2 Gemini-style Landing view showing the interactive pixel robot above the rounded pill chat bar, 4 quick questions below, and the How it works popover in the top-right corner](guide_images/tab2_landing.png)

*Tab 2 **Landing View** — centered Gemini-inspired layout featuring the theme-synced animated pixel robot above the rounded pill chat bar, 4 quick-question chips, and the compact **`How it works`** popover in the top-right corner.*

![VOLTCAST Tab 2 expanded chat view after running a Penang 6-hour forecast in deterministic fallback mode showing the hourly forecast table, friendly guide titles, and collapsed Sources Used and MCP Tool Steps drawers](guide_images/tab2_chat_expanded.png)

*Tab 2 **Expanded Chat View** (`"Forecast solar output for Penang over the next 6 hours"` in **`Verified Tool Planner`** fallback mode, **0 Gemini API calls!**) — live Open-Meteo geocoding + local `SolarBrain` hourly table, friendly guide citations, and collapsed **`Sources Used`** / **`MCP Tool Steps & Trace`** drawers.*

- **Top-Right Utility Controls:**
  - **`How it works` Popover:** Compact explanation of MCP + ChromaDB RAG, active model chain, and the **`Verify MCP Handshake`** button to confirm all 5 tools are live without spending Gemini quota.
  - **`New Chat` Button:** Appears automatically once a conversation starts so you can reset back to the clean centered Landing view anytime.
- **4 Quick Questions (Plus Free-Text Pill Chat Bar):**
  - **`Live 6-Hr Forecast (Any City / KL)`** — fetches live weather, estimates panel temp via NOCT, runs `SolarBrain`, and advises on daytime self-consumption.
  - **`Diagnose Inverter Fault`** — compares observed vs. expected healthy output and prints cited O&M + LOTO safety steps.
  - **`High Heat Impact`** — compares midday power at `45 °C` vs. `68 °C` module temp and explains thermal derating physics.
  - **`Analyze My Tab 1 Scenario`** — silently reads your exact live Tab 1 sliders (`Time`, `Sunlight`, `Air Temp`, `Panel Temp`, `Predicted kW`, and optional `Actual kW`) so the assistant explains the exact reading you just simulated!
- **All-Malaysia & Worldwide Open-Meteo Geocoding:**
  - Ask about **any city in Malaysia** (e.g., *Penang*, *Johor Bahru*, *Kuching*, *Kota Kinabalu*, *Kuala Lumpur*) or **worldwide** (e.g., *Tokyo*, *London*, *Sydney*). `fetch_weather_forecast` resolves coordinates live via Open-Meteo Geocoding (with built-in coordinate fallbacks for major Malaysian cities).
- **Non-Blocking Background Execution Across Tab Switches:**
  - When you send a question, Tab 2 runs the MCP agent in a **background worker thread** (`ThreadPoolExecutor` + lightweight `@st.fragment` poller). You can freely switch back to **Tab 1**, drag sliders, and check the top-right status pill while Tab 2 finishes in the background—then jump back to read the completed answer.
- **Friendly Citations & Auditable Trace Drawers:**
  - Prints clean human-readable guide titles (*PV Inverter Fault & Maintenance Guide*, *Solar Panel Heat & NOCT Physics Guide*, *Malaysia Solar ATAP & NEM Dispatch Guide*) instead of raw `.md` filenames.
  - Expand **`Sources Used`** to view matched ChromaDB sections and relevance scores, or **`MCP Tool Steps & Trace`** to inspect exact tool inputs, outputs, latencies, and click **`Download Trace JSON`**.
- **Automatic Quota-Free Fallback:** Whenever `GEMINI_API_KEY` is missing, offline, or out of quota, Tab 2 seamlessly runs our **`Verified Tool Planner`**—executing the **exact same 5 MCP tools, PyTorch `SolarBrain` model, and ChromaDB guides** with **0 Gemini API calls**.
- **2-Layer Solar/Energy Domain Guardrail:** A fast local scope classifier (`classify_query_scope`) and strict Gemini system-prompt boundary keep Tab 2 focused strictly on solar PV, energy, inverter diagnostics, and plant weather—politely declining off-topic questions (e.g., recipes, sports, trivia) with **0 tool calls** and **0 Gemini API quota**.

---

## 4. Honest Limitations

1. **Single 34-Day Plant Window:** Trained on one dry-season month of Plant 1 data (`2020-05-15` to `2020-06-17`). It has not seen monsoon seasons, long-term dust buildup, or multi-year panel aging; moving to a different-sized farm requires scaling or retraining.
2. **Plant 2 Hardware Dropouts vs. Weather Forecasting:** Weather sensors cannot foresee tripped breakers or blown fuses. On Plant 2 (~`10%` daytime zero-AC anomalies), high overall error happens during partial/full outages—healthy `22/22`-inverter slots stay accurate (`754.60 kW` MAE), while `1–21`-active dropout slots jump to `6,146.08 kW` MAE, proving the gap works as a fault detector.
3. **NOCT Panel Temperature Estimate:** Public weather APIs give air temperature and sunlight, not panel surface temperature. The NOCT formula (`NOCT = 45 °C`) bridges that gap reliably, though it ignores local wind cooling and mounting differences.
4. **Sub-15-Minute Cloud Spikes:** One weather sensor represents 22 widespread inverter arrays every 15 minutes. A fast cumulus cloud shading the sensor while arrays stay sunlit (or vice versa) causes brief spikes—accounting for Plant 1's single worst test error (`-3,861.30 kW` at `2020-06-14 14:00`, combined with a temporary `20/22` inverter drop).
5. **Free-Tier Gemini Daily Limits:** Tab 1 is **100% offline**. Tab 2 needs internet only for live Open-Meteo city weather/geocoding and optional Gemini phrasing. Free-tier Gemini models enforce **20 requests per day (RPD) per model** (resetting daily at **4:00 PM MYT**). Our orchestrator automatically fails over to the **Verified Tool Planner** so live demos never crash.
6. **Worldwide City Reference Scale:** Worldwide forecasts in Tab 2 estimate expected output for our reference **`29.15 MW` (22-inverter) Plant 1 scale** under that city's live Open-Meteo weather, rather than modeling a custom rooftop size in that city.

---

## 5. Plain-English Acronym & Term Glossary

| Term | Plain-English Meaning | In Our Project |
| :--- | :--- | :--- |
| **ANN** | *Artificial Neural Network* — software that learns curved patterns directly from examples rather than hard-coded rules. | Our PyTorch `SolarBrain` model trained on Plant 1. |
| **MLP** | *Multi-Layer Perceptron* — the classic feedforward ANN built from stacked layers of connected neurons. | `5 → 16 → 16 → 1` (`SolarBrain`). |
| **MAE** | *Mean Absolute Error* — average size of prediction misses in plain `kW` (treats every miss equally). | `232.76 kW` full-day (`419.49 kW` daytime). |
| **MSE** | *Mean Squared Error* — average of squared misses; penalizes big spikes heavily and serves as the training loss math. | Best scaled validation MSE: `0.00228301` (Epoch `217`). |
| **RMSE** | *Root Mean Squared Error* — square root of MSE, back in `kW` units, still penalizing large spikes more than MAE. | `481.45 kW` full-day (`646.35 kW` daytime). |
| **R²** | *Coefficient of Determination* — `0` to `1` score showing what share of real power swings the model explains. | `0.9966` full-day (`99.66%`); `0.9934` daytime-only. |
| **Epoch** | One full study pass through every training row. | Stopped at `257`; rewound to best **Epoch `217`**. |
| **Weights & Biases** | Learned multiplier knobs (weights) and starting offsets (biases) inside each layer. | `SolarBrain` has exactly **`385`** total. |
| **ReLU** | *Rectified Linear Unit* (`max(0, x)`) — turns negative signals to `0` so the network can bend into smooth curves. | Placed after both 16-neuron hidden layers. |
| **Early Stopping** | Halts training once validation error stops improving for `patience` epochs, and restores the best snapshot. | `patience = 40` → restored Epoch `217`. |
| **Overfitting** | Memorizing noise/quirks of past training days instead of general physics, hurting accuracy on new days. | Prevented via compact `385`-param design & early stopping. |
| **StandardScaler** | A ruler rescaling each column to mean `0` and spread `1` so big numbers don't drown out small ones. | Fit strictly on `2,209` training rows (`*.joblib`). |
| **Data Leakage** | Accidentally letting future/test information sneak into training or scaling, producing fake high scores. | Zero: chronological split + train-only scalers + asserts. |
| **Chronological Split** | Splitting time-ordered data strictly by date (past → middle → future, zero shuffling). | `70%` Train / `15%` Val / `15%` Test (`May 15–Jun 17`). |
| **EDA** | *Exploratory Data Analysis* — inspecting raw CSVs for bugs and anomalies before modeling. | Caught `DD-MM-YYYY` mismatch & `10×` DC/AC anomaly. |
| **NOCT** | *Nominal Operating Cell Temperature* — formula estimating panel heat from air temp & sunlight (`NOCT = 45 °C`). | `T_mod = T_amb + ((45 − 20)/800) × G_wm2`. |
| **kW vs. kWh vs. MWh** | **kW** = instantaneous power (speed); **kWh** = energy over time (distance); **1 MWh = 1,000 kWh**. | Peak `29,150 kW`; 5 unseen test days = `753.20 MWh`. |
| **MCP** | *Model Context Protocol* — open standard letting an AI agent discover and invoke real Python tools cleanly. | `solar_mcp_server.py` (5 tools + 1 resource, stdio). |
| **RAG** | *Retrieval-Augmented Generation* — searching trusted local documents first so answers cite real facts. | Retrieves top sections from 3 local solar guides. |
| **ChromaDB** | Lightweight local vector database storing document chunks by meaning for offline semantic search. | Saved locally in `data/chroma_db/` (13 chunks). |
| **`.venv`** | *Virtual Environment* — isolated folder keeping this project's exact Python libraries separate from your system. | Holds PyTorch, Streamlit, Plotly, MCP & ChromaDB. |
| **`.py` vs. `.pt`** | `.py` = readable Python recipe code; `.pt` = saved binary PyTorch weights learned during training. | `train.py` creates `models/solar_ann_best.pt`. |
| **API / RPM / RPD** | **API** = online service doorway; **RPM** = requests/minute limit; **RPD** = requests/day limit. | Free Gemini: `20 RPD/model` (resets `4:00 PM MYT`). |

---

## 6. Team Q&A Cheat Sheet (6 Likely Lecturer Questions)

1. **Q: Why use a single compact neural network (`5 → 16 → 16 → 1`, 385 parameters) instead of a huge deep network?**  
   **A:** Our problem has only 5 clean physical inputs and `2,209` training rows with a very smooth weather-to-power relationship (`R² = 0.9966`). Keeping one compact 385-parameter `SolarBrain` avoids overfitting, trains in seconds on any CPU, beats Linear Regression by `29.89%` RMSE, and stays easy for every team member to inspect and defend.

2. **Q: How did you guarantee zero data leakage?**  
   **A:** We split Plant 1 strictly in calendar order (`70%` Train / `15%` Val / `15%` Test) with automated code assertions proving zero timestamp overlap and zero shuffling. Both `StandardScaler` objects were `.fit()` exclusively on the `2,209` training rows, and the untouched final 5 days were used only for final evaluation.

3. **Q: Is Gemini predicting the solar power?**  
   **A:** No—100% of solar power predictions are calculated locally by our own trained PyTorch `SolarBrain` checkpoint (`models/solar_ann_best.pt`). Gemini is only an optional coordinator inside Tab 2 that calls our local MCP tools (which run our PyTorch model) and summarizes our 3 local engineering guides with citations.

4. **Q: Why is the error much higher when you test on Plant 2?**  
   **A:** Plant 2 contains ~`10%` daytime inverter-dropout anomalies (nearly half of its daytime intervals have `1–21` inverters offline, plus `141` complete `0/22` outages), whereas `SolarBrain` learned healthy 22-inverter physics from Plant 1. On healthy `22/22` Plant 2 periods our model stays accurate (`754.60 kW` MAE), and on outage periods the large gap (`6,146.08 kW` MAE) turns our model into a calibrated fault detector.

5. **Q: Why do you report both Full-Day and Daytime-Only metrics?**  
   **A:** Roughly `45%` of all 15-minute readings happen at night when real power is zero, which artificially shrinks full-day error and inflates `R²`. Reporting Daytime-Only accuracy (`IRRADIATION > 0`) proves true active-sunlight skill—where `SolarBrain` still reaches `R² = 0.9934` and cuts RMSE by `28.64%` versus Linear Regression.

6. **Q: What happens if the internet drops or Gemini hits its free-tier daily limit during our presentation?**  
   **A:** Tab 1 (Live Forecast, dynamic sky, smart sliders, NOCT card, and 24h curve) runs 100% offline with zero API calls. Inside Tab 2, our orchestrator detects missing keys, timeouts, or 20-RPD quota limits automatically and switches to our **Verified Tool Planner**, executing the exact same 5 local MCP tools, PyTorch inference, and ChromaDB guide citations with downloadable JSON traces.
