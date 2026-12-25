# Teammate Setup Guide (Online, Local Setup & Safe GitHub Sync)

Welcome! This beginner-friendly guide is written for teammates who may be **new to GitHub or Python**. Choose the option you need:

- **Just want to view & demo the 2-tab dashboard?** → **[Option 1: Use the Live Streamlit Cloud Link](#option-1-use-the-live-streamlit-cloud-link-zero-setup)**
- **Want to run it on your own laptop?** → **[Option 2: Clone and Run Locally](#option-2-clone-and-run-locally)**
- **Want to edit code, test, and push updates to GitHub?** → **[Option 3: Edit, Test & Sync Updates Safely](#option-3-edit-test--sync-updates-safely)**

---

## Option 1: Use the Live Streamlit Cloud Link (Zero Setup)

No Python, Git, or installation is needed just to use or demo the app:

1. Open our live link in any browser:  
   **`https://solar-pv-ann-forecaster-ukgtnao5ctjf2hvsnbjabb.streamlit.app/`**
2. If the app was asleep, wait ~15–30 seconds for it to wake up.
3. Click the **2 icons** in the top-left **VOLTCAST** bar:
   - **Sun** → **Live Forecast** (slider-only workspace with dynamic time-synced sky, smart hour-based sunlight caps / `Night Locked (0.00)`, NOCT card, collapsed `Check for Inverter Faults` drawer, and 24-hour cycle curve)
   - **Robot** → **AI Assistant** (Gemini-style robot chat with all-Malaysia & worldwide Open-Meteo weather, `Analyze My Tab 1 Scenario`, `How it works` popover, and non-blocking background execution — works even with no Gemini key via our **Verified Tool Planner**!)

---

## Option 2: Clone and Run Locally

Running locally lets you edit the dashboard or model, run tests, and use **Tab 1 (Live Forecast)** **100% offline**.

### One-Time Prerequisites
- **Python 3.11 or 3.12** from [python.org/downloads](https://www.python.org/downloads/)  
  *(Windows tip: tick **"Add Python to PATH"** during setup!)*
- **Git** from [git-scm.com/downloads](https://git-scm.com/downloads/)

### Step 1: Clone the Repository

**Windows (PowerShell):**
```powershell
cd $HOME\Downloads
git clone https://github.com/PIKABOO-22/solar-pv-ann-forecaster.git
cd solar-pv-ann-forecaster
```

**macOS / Linux (Terminal):**
```bash
cd ~/Downloads
git clone https://github.com/PIKABOO-22/solar-pv-ann-forecaster.git
cd solar-pv-ann-forecaster
```

### Step 2: Create & Activate `.venv`
A **`.venv`** keeps this project's packages neatly isolated from the rest of your computer.

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(If PowerShell blocks activation with red text, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, type `Y`, then re-run `.\.venv\Scripts\Activate.ps1`.)*

**macOS / Linux (Terminal):**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

When active, your terminal prompt starts with **`(.venv)`**.

### Step 3: Install Packages
```bash
pip install -r requirements.txt
```
*(First install takes ~2–5 minutes because it downloads PyTorch, Streamlit, Plotly, ChromaDB, and MCP.)*

### Step 4: (Optional) Add a Free RM 0 `GEMINI_API_KEY` in `.env`
**You do NOT need a Gemini key to run the project!**
- Our local PyTorch `SolarBrain` model makes **100% of power predictions**.
- Tab 1 (`Live Forecast`) **never** calls Gemini.
- Even Tab 2 (**AI Assistant**) works with no key using our built-in **Verified Tool Planner** (exact same 5 MCP tools, same PyTorch model, same 3 local manuals).

If you *want* live Gemini phrasing in Tab 2 (free tier = RM 0, `20` requests/day per model resetting at `4:00 PM MYT`):
1. Sign in at [aistudio.google.com](https://aistudio.google.com/) and click **Get API key → Create API key**.
2. Create a plain text file named **`.env`** in the project root folder with exactly one line (no quotes, no spaces around `=`):
   ```text
   GEMINI_API_KEY=paste_your_copied_key_here
   ```
3. **Never commit `.env` to GitHub!** Our `.gitignore` already hides `.env`, `.venv/`, and `data/chroma_db/`.

### Step 5: Launch the Dashboard
```bash
streamlit run src/app/app.py
```
Wait ~3–5 seconds for **`http://localhost:8501`** to open. Press **`Ctrl + C`** in the terminal to stop it.

---

## Option 3: Edit, Test & Sync Updates Safely

Follow this exact flow whenever you edit the app or model code:

### 1. Pull Latest Updates First
```bash
git pull
```

### 2. Edit the Right File
- **Dashboard layout, text, themes, charts:** `src/app/app.py` (or alert/batch math in `src/app/logic.py`)
- **Single neural network & training:** `src/model/train.py` and `src/model/predict.py`
  *(If you edit and re-run `python -m src.model.train`, also re-run `python -m src.model.evaluate` to refresh `docs/model_evaluation.md` and `docs/figures/`.)*
- **Docs & guides:** `README.md` or Markdown files inside `docs/`

### 3. Run Tests (Always Before Pushing — 0 Gemini API Calls!)
```bash
python -m unittest discover -s tests -v
```
Confirm you see **`OK`** (`9` tests passing). Tests use deterministic fallback mode so they spend **zero** Gemini quota.

### 4. Check Status & Push Cleanly
```bash
git status
```
Double-check that `.env`, `.venv/`, and `data/chroma_db/` do **NOT** appear in the list. Then commit and push:
```bash
git add -A
git commit -m "Describe your change clearly"
git push
```

---

## Quick Troubleshooting

| Issue | Fix |
| :--- | :--- |
| `'streamlit' is not recognized` (Windows) | Activate `.venv` first (`.\.venv\Scripts\Activate.ps1`), or run `.\.venv\Scripts\streamlit.exe run src/app/app.py`. |
| `'python' is not recognized` (Mac) | Use `python3` instead of `python` when creating `.venv`. |
| `git push` rejected ("non-fast-forward") | A teammate pushed first. Run `git pull`, fix any conflict if prompted, re-run tests, then `git push`. |
| Tab 2 shows `Verified Tool Planner` | Normal! No Gemini key is set or daily quota is reached; all 5 MCP tools, PyTorch inference, worldwide Open-Meteo weather, and cited manuals still ran locally. |
| Port `8501` already in use | Press `Ctrl + C` in the old terminal, or run `streamlit run src/app/app.py --server.port 8502`. |

---

## Related Guides
- **[Plain-English Project Guide](Project_Plain_English_Guide.md)** — diagrams, `train.py` walkthrough, 2-tab manual, glossary & Q&A cheat sheet.
- **[Repository README](../README.md)** — GitHub landing page & headline test results.
