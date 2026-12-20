# Teammate Setup Guide (Zero-to-Running on GitHub, Windows & Mac)

Welcome! This plain-English guide is written for teammates who may be **new to GitHub or Python**. Pick the option that fits what you need to do:

- **Just want to view & demo the dashboard?** → Go straight to **[Option 1: Use It Online](#option-1-use-the-live-dashboard-online-zero-coding)**.
- **Want to run it on your own laptop?** → Follow **[Option 2: Run It Locally](#option-2-clone-and-run-locally-on-your-laptop)**.
- **Want to edit code and save changes to GitHub safely?** → Follow **[Option 3: Make Improvements, Test & Push Safely](#option-3-make-improvements-run-tests--push-safely)**.

---

## Option 1: Use the Live Dashboard Online (Zero Coding)

No installation, Python, or GitHub account is required just to use or demo the app:

1. Click our live dashboard link:  
   **`https://solar-pv-ann-forecaster-ukgtnao5ctjf2hvsnbjabb.streamlit.app/`** *(live on Streamlit Community Cloud — free, zero installation!)*
2. If the app was asleep, wait ~15–30 seconds for Streamlit Cloud to wake it up.
3. Click the **4 pixel icons** in the top bar:
   - **Sun** → Live Forecast sliders & presets (`Clear Noon`, `High Heat`, `Night`, `Dropout`)
   - **Bar Chart** → Test on Real Data (1-click Plant 1 / Plant 2 or upload a CSV)
   - **Chip** → Model Accuracy benchmark table & charts
   - **Robot** → AI Assistant (works even without a Gemini key via our built-in Verified Tool Planner!)

> **Tip:** Bookmark the link on your laptop or phone for presentation day.

---

## Option 2: Clone and Run Locally on Your Laptop

Running locally lets you edit the dashboard, inspect the model code, run tests, and use the app **even without internet** (Tabs 1, 2, and 3 work 100% offline!).

### Before You Start (One-Time Tools)
Make sure you have:
- **Python 3.11 or 3.12** installed from [python.org/downloads](https://www.python.org/downloads/)  
  *(Windows tip: tick **"Add Python to PATH"** on the first installer screen!)*
- **Git** installed from [git-scm.com/downloads](https://git-scm.com/downloads/) *(or use GitHub Desktop if you prefer buttons instead of commands).*

---

### Step 1: Download (`git clone`) the Repository

**Windows (PowerShell):**
```powershell
cd $HOME\Downloads
git clone https://github.com/PIKABOO-22/solar-pv-ann-forecaster.git
cd solar-pv-ann-forecaster
```

**Mac (Terminal):**
```bash
cd ~/Downloads
git clone https://github.com/PIKABOO-22/solar-pv-ann-forecaster.git
cd solar-pv-ann-forecaster
```

---

### Step 2: Create a Clean `.venv` Virtual Environment

A **`.venv`** (virtual environment) keeps this project's Python libraries neatly inside one folder so they never clash with anything else on your laptop.

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(If PowerShell shows a red "execution policy" message, run this once and try activating again: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`)*

**Mac (Terminal):**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

When active, you will see **`(.venv)`** at the start of your terminal line!

---

### Step 3: Install Required Packages

With `(.venv)` active:

```bash
pip install -r requirements.txt
```

*(First install can take 2–5 minutes because it downloads PyTorch, Streamlit, Plotly, ChromaDB, and MCP. That is totally normal!)*

---

### Step 4: (Optional) Set Up Your Free RM 0 `GEMINI_API_KEY`

**You do NOT need a Gemini key to run the solar forecasting model!**
- Our local PyTorch neural network does **100% of solar power forecasting**.
- Tabs 1, 2, and 3 **never** use Gemini.
- Even Tab 4 (**AI Assistant**) works without a key using our built-in **Verified Tool Planner** (same 5 MCP tools, same PyTorch model, same 3 local engineering guides).

If you *want* live Gemini phrasing in Tab 4 (free tier = RM 0):
1. Visit [aistudio.google.com](https://aistudio.google.com/) and sign in with a Google account.
2. Click **Get API key** → **Create API key** and copy it.
3. In the project root folder (`ai_mini_project/`), create a plain text file named **`.env`** containing exactly one line:
   ```text
   GEMINI_API_KEY=paste_your_copied_key_here
   ```
   *(No quotes, no spaces around `=`.)*
4. **Never share or upload `.env`!** Our `.gitignore` file automatically hides `.env` and `.venv/` from GitHub so your private key stays safe on your own laptop.

---

### Step 5: Launch the Dashboard

With `(.venv)` active:

```bash
streamlit run src/app/app.py
```

Wait ~3–5 seconds. Your browser opens at **`http://localhost:8501`**.

**To stop the dashboard:** Click inside the terminal/PowerShell window and press **`Ctrl + C`**.

---

## Option 3: Make Improvements, Run Tests & Push Safely

Follow this exact mini-checklist every time you edit code so we never break the app or overwrite each other's work:

### 1. Pull the Latest Team Updates First
Before editing anything, grab the newest version from GitHub:
```bash
git pull
```

### 2. Make Your Changes
- **Dashboard look, text, charts, layout:** edit `src/app/app.py` or `src/app/dark_figures.py`.
- **Batch scoring / alert math:** edit `src/app/logic.py`.
- **Docs & guides:** edit files inside `docs/` or `README.md`.
- **Remember:** Do not alter model math or overwrite `models/` unless the team agrees to retrain.

### 3. Run the Automated Test Suite (Always Before Pushing!)
With `(.venv)` active:
```bash
python -m unittest discover -s tests -v
```
Wait until you see **`OK`** at the bottom (all tests passing). If a test fails, fix the issue (or ask in the team chat) before pushing!

*(Bonus tip: `tests/` uses deterministic checks and does not burn Gemini quota when running standard assertions.)*

### 4. Check What Files Will Be Uploaded (`git status`)
Before committing, **always** check the file list:
```bash
git status
```
**Safety check — you should NEVER see:**
- `.env` (contains your secret API key!)
- `.venv/` (huge local Python folder, already in `.gitignore`)
- `data/chroma_db/` (rebuilt automatically locally, already in `.gitignore`)

### 5. Stage, Commit & Push Safely
```bash
git add .
git commit -m "Describe your change clearly in a few words"
git push
```

Example commit messages:
- `git commit -m "Update Tab 1 tooltip wording for clarity"`
- `git commit -m "Add Streamlit Cloud URL to README"`

---

## Quick Troubleshooting FAQ

| Problem | Easy Fix |
| :--- | :--- |
| `'streamlit' is not recognized` (Windows) | Your `.venv` is not active. Run `.\.venv\Scripts\Activate.ps1` (or launch directly with `.\.venv\Scripts\streamlit.exe run src/app/app.py`). |
| `'python' is not recognized` (Mac) | Use `python3` instead of `python` when creating `.venv`. |
| `Permission denied` or PowerShell red text on `Activate.ps1` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, type `Y`, then re-run `.\.venv\Scripts\Activate.ps1`. |
| `git push` rejected ("fetch first" / "non-fast-forward") | A teammate pushed first. Run `git pull` first, resolve any conflict if shown, re-run tests, then `git push`. |
| Tab 4 shows `Verified Tool Planner` instead of `Live AI` | Totally normal! It means no `GEMINI_API_KEY` was found or free-tier quota was reached—all 5 MCP tools, PyTorch predictions, and cited manuals still ran accurately. |
| Port `8501` is already in use | Press `Ctrl + C` in the old terminal window, or run `streamlit run src/app/app.py --server.port 8502`. |

---

## Need More Context?
- **[Plain-English Project Handbook](Project_Plain_English_Guide.md)** — diagrams, model code walkthrough, full Tab 1–4 manual, glossary, and Q&A cheat sheet.
- **[Repository README](../README.md)** — homepage overview and headline accuracy table.
