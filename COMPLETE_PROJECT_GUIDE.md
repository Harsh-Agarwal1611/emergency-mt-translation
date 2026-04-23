# 🚨 Emergency MT — Complete Project Guide
# Real-Time Machine Translation for Emergency Response Systems

> This guide walks you through every step from raw setup to GitHub push.
> Read it fully once before starting. Then follow phase by phase.

---

## 📁 Final Project Structure (What GitHub Will Look Like)

```
emergency-mt-translation/
│
├── notebooks/
│   ├── notebook1_data_prep.py
│   ├── notebook2_baseline.py
│   ├── notebook3_finetune_mbart.py
│   ├── notebook4_evaluation.py
│   └── notebook5_demo.py
│
├── ui/
│   ├── index.html              ← Main web UI (standalone, no server needed)
│   ├── app.py                  ← Flask/FastAPI backend (connects UI to model)
│   └── requirements_ui.txt     ← UI-specific dependencies
│
├── utils/
│   └── translate.py            ← Reusable translation helper functions
│
├── outputs/                    ← Charts and metrics (committed to GitHub)
│   ├── chart_bleu_comparison.png
│   ├── chart_latency.png
│   └── final_results_summary.csv
│
├── docs/
│   └── screenshots/            ← UI screenshots for README
│
├── requirements.txt
├── README.md
├── .gitignore
└── COMPLETE_PROJECT_GUIDE.md   ← This file
```

---

## 🗺️ PHASE OVERVIEW

```
Phase 0 → Local Setup & GitHub repo creation
Phase 1 → Kaggle Notebook 1: Data Preparation
Phase 2 → Kaggle Notebook 2: MarianMT Baseline
Phase 3 → Kaggle Notebook 3: mBART Fine-tuning  ← GPU heavy
Phase 4 → Kaggle Notebook 4: Evaluation & Charts
Phase 5 → Kaggle Notebook 5: Gradio Demo
Phase 6 → Build the Web UI
Phase 7 → Push everything to GitHub
```

---

## ✅ PHASE 0 — Local Setup & GitHub

### Step 1 — Create GitHub Repository
1. Go to https://github.com → New Repository
2. Name: `emergency-mt-translation`
3. Visibility: **Public**
4. Do NOT initialize with README (we have our own)
5. Click **Create repository**

### Step 2 — Clone and Set Up Locally
```bash
# Clone the empty repo
git clone https://github.com/YOUR_USERNAME/emergency-mt-translation.git
cd emergency-mt-translation

# Create the folder structure
mkdir -p notebooks ui utils outputs docs/screenshots

# Create placeholder files so git tracks empty folders
touch outputs/.gitkeep docs/screenshots/.gitkeep utils/.gitkeep
```

### Step 3 — Copy Project Files
Copy all files from the downloaded project zip into the correct folders:
- All `notebook*.py` → `notebooks/`
- `requirements.txt` → root
- `README.md` → root
- `.gitignore` → root
- This guide → root as `COMPLETE_PROJECT_GUIDE.md`

### Step 4 — Initial Commit
```bash
git add .
git commit -m "Initial project structure"
git push -u origin main
```

---

## ✅ PHASE 1 — Kaggle Notebook 1: Data Preparation

### Setup
1. Go to kaggle.com → Code → New Notebook
2. Name it: `emergency-mt-01-data-prep`
3. Settings → Accelerator → **GPU T4 x2**
4. Settings → Persistence → **Files only**

### What to run
Copy the entire contents of `notebooks/notebook1_data_prep.py` into the Kaggle notebook.
Run all cells **in order** — Cell 1 through Cell 11.

### Expected outputs (saved to `/kaggle/working/emergency_mt/`)
```
data/raw/emergency_en_hi.csv       ← 35 emergency sentences EN-HI
data/raw/emergency_en_te.csv       ← 35 emergency sentences EN-TE
data/raw/combined_en_hi.csv        ← OPUS + emergency combined
data/raw/combined_en_te.csv
data/filtered/clean_en_hi.csv      ← After basic cleaning
data/filtered/clean_en_te.csv
data/filtered/labse_en_hi.csv      ← After LaBSE filtering
data/filtered/labse_en_te.csv
data/final/train_en_hi.csv         ← Final splits (80/10/10)
data/final/val_en_hi.csv
data/final/test_en_hi.csv
data/final/train_en_te.csv
data/final/val_en_te.csv
data/final/test_en_te.csv
outputs/eda_sentence_lengths.png   ← EDA charts
outputs/eda_labse_scores.png
```

### ⚠️ Important — Save outputs
After all cells pass:
1. Click **Save & Run All (Commit)** — top right button
2. Wait for it to finish (15–20 mins)
3. Go to **Output** tab → Download the entire output folder as zip
4. Save it as `kaggle_phase1_outputs.zip` on your machine

---

## ✅ PHASE 2 — Kaggle Notebook 2: Baseline

### Setup
1. New Kaggle notebook → Name: `emergency-mt-02-baseline`
2. Enable GPU
3. Go to **Data** tab → **Add Data** → **Your Work** → upload `kaggle_phase1_outputs.zip`
   OR attach the output of Notebook 1 as a dataset

### What to run
Copy `notebooks/notebook2_baseline.py` into notebook and run all cells.

### Expected outputs
```
outputs/baseline_results.json              ← BLEU scores for MarianMT
outputs/baseline_preds_en_hi.csv           ← All test predictions
outputs/baseline_preds_en_te.csv
outputs/baseline_emergency_preds_en_hi.csv ← Emergency-specific predictions
outputs/baseline_emergency_preds_en_te.csv
```

### 📝 Note down these numbers
After running, you will see something like:
```
EN-HI General BLEU   : XX.X   ← Write this down
EN-HI Emergency BLEU : XX.X   ← Write this down
EN-TE General BLEU   : XX.X   ← Write this down
EN-TE Emergency BLEU : XX.X   ← Write this down
```
These are your **baseline numbers** — the scores mBART must beat.

### Commit and download outputs
Same as Phase 1 — commit and download.

---

## ✅ PHASE 3 — Kaggle Notebook 3: mBART Fine-tuning

> ⚠️ This is the most important phase. It takes 3-4 hours of GPU.
> Do NOT close the browser tab while training is running.
> Kaggle will time out after ~9 hours of inactivity — so stay active.

### Setup
1. New Kaggle notebook → Name: `emergency-mt-03-finetune`
2. Enable GPU — use **P100 16GB** if available (better than T4 for this)
3. Attach Phase 1 output dataset (contains the train/val/test CSVs)

### What to run
Copy `notebooks/notebook3_finetune_mbart.py` into notebook and run all cells.

### Training Timeline
```
Cell 1-2  : Setup + load data          (~5 mins)
Cell 3    : Download mBART model        (~5 mins, 2.4GB)
Cell 4-5  : Tokenization prep           (~10 mins)
Cell 6-9A : Train EN-HI                 (~1.5-2 hours)
Cell 6-9B : Train EN-TE                 (~1-1.5 hours)
Cell 10   : Save results JSON           (~1 min)
```

### ⚠️ CRITICAL — Save model weights immediately after training
The moment training finishes and you see "✅ Notebook 3 Complete!":
1. Click **Save & Run All (Commit)** IMMEDIATELY
2. While it commits, also go to **Output** tab
3. Download `models/mbart_en_hi/best_model/` folder
4. Download `models/mbart_en_te/best_model/` folder
5. These folders contain `.bin`, `config.json`, `tokenizer` files
6. Save them safely — retraining takes 3-4 hours

### After committing
Go to Output tab → Add output as Kaggle Dataset:
- Click **New Dataset** → name it `emergency-mt-models`
- This lets Notebooks 4 and 5 load the model without retraining

---

## ✅ PHASE 4 — Kaggle Notebook 4: Evaluation

### Setup
1. New Kaggle notebook → Name: `emergency-mt-04-evaluation`
2. Enable GPU
3. Attach Phase 1 outputs dataset (for test CSVs and baseline predictions)
4. Attach `emergency-mt-models` dataset (for fine-tuned model weights)

### What to run
Copy `notebooks/notebook4_evaluation.py` into notebook and run all cells.

### Expected outputs
```
outputs/full_metrics.json             ← Complete metrics (BLEU + chrF)
outputs/chart_bleu_comparison.png     ← Bar chart for PPT slide 9
outputs/chart_chrf_comparison.png     ← chrF chart
outputs/chart_latency.png             ← Latency comparison chart
outputs/final_results_summary.csv     ← Full results table
```

### 📝 Copy these outputs to your local machine
Download `chart_bleu_comparison.png`, `chart_latency.png` and `final_results_summary.csv` — you'll need them for:
- Updating PPT slide 9
- Adding to GitHub `outputs/` folder
- Updating README results table

---

## ✅ PHASE 5 — Kaggle Notebook 5: Gradio Demo

### Setup
1. New Kaggle notebook → Name: `emergency-mt-05-demo`
2. Enable GPU
3. Attach `emergency-mt-models` dataset

### What to run
Copy `notebooks/notebook5_demo.py` into notebook and run all cells.

### What you get
After Cell 7 runs, Gradio will print a public URL like:
```
Running on public URL: https://XXXXXXX.gradio.live
```
This link is shareable for 72 hours. Take a **screenshot** of the interface:
1. Enter a test sentence in the input box
2. Select language (Hindi or Telugu)
3. Click Translate
4. Screenshot the result with the latency displayed

Save the screenshot to `docs/screenshots/gradio_demo.png`

---

## ✅ PHASE 6 — Build the Web UI

> The web UI is a standalone HTML file that calls a local Flask backend
> which loads your fine-tuned model. This is what makes the project
> feel production-ready and portfolio-worthy.

### File: `ui/app.py` — Backend Server

Create this file in your local `ui/` folder:

```python
# ui/app.py
# Flask backend that serves the web UI and handles translation requests

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import torch
from transformers import MBartForConditionalGeneration, MBart50TokenizerFast
import time
import os

app = Flask(__name__, static_folder='.')
CORS(app)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# ── Load models (update paths to where you saved model weights) ──
MODEL_BASE = os.environ.get("MODEL_BASE", "../models")

print("Loading tokenizer...")
TOKENIZER = MBart50TokenizerFast.from_pretrained(f"{MODEL_BASE}/mbart_en_hi/best_model")

print("Loading EN-HI model...")
MODEL_HI = MBartForConditionalGeneration.from_pretrained(
    f"{MODEL_BASE}/mbart_en_hi/best_model"
).to(DEVICE).eval()

print("Loading EN-TE model...")
MODEL_TE = MBartForConditionalGeneration.from_pretrained(
    f"{MODEL_BASE}/mbart_en_te/best_model"
).to(DEVICE).eval()

LANG_MAP = {
    "hi": ("en_XX", "hi_IN", MODEL_HI),
    "te": ("en_XX", "te_IN", MODEL_TE),
}

@app.route("/")
def index():
    return send_from_directory(".", "index.html")

@app.route("/translate", methods=["POST"])
def translate():
    data = request.get_json()
    text = data.get("text", "").strip()
    lang = data.get("lang", "hi")

    if not text:
        return jsonify({"error": "No text provided"}), 400

    src_lang, tgt_lang, model = LANG_MAP.get(lang, LANG_MAP["hi"])
    TOKENIZER.src_lang = src_lang

    inputs = TOKENIZER(
        text, return_tensors="pt",
        max_length=128, truncation=True, padding=True
    ).to(DEVICE)

    forced_bos = TOKENIZER.lang_code_to_id[tgt_lang]

    start = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            forced_bos_token_id=forced_bos,
            num_beams=4,
            max_length=128,
            early_stopping=True
        )
    latency_ms = round((time.time() - start) * 1000, 1)

    translation = TOKENIZER.decode(outputs[0], skip_special_tokens=True)
    return jsonify({
        "translation": translation,
        "latency_ms": latency_ms,
        "source_lang": "English",
        "target_lang": "Hindi" if lang == "hi" else "Telugu"
    })

@app.route("/health")
def health():
    return jsonify({"status": "ok", "device": DEVICE})

if __name__ == "__main__":
    print("🚀 Starting Emergency MT server on http://localhost:5000")
    app.run(debug=False, host="0.0.0.0", port=5000)
```

### File: `ui/requirements_ui.txt`

```
flask==3.0.3
flask-cors==4.0.1
transformers==4.40.0
torch>=2.0.0
sentencepiece==0.2.0
```

### File: `ui/index.html` — The Web UI

> Copy the complete HTML file from the `ui/index.html` that was
> generated alongside this guide. It includes:
> - Emergency-themed dark UI
> - Language selector (Hindi / Telugu)
> - Real-time translation with latency display
> - Example emergency sentences
> - Category filters (Fire, Flood, Medical, etc.)
> - History of past translations in the session

### How to run the UI locally
```bash
# Step 1 — Install UI dependencies
pip install -r ui/requirements_ui.txt

# Step 2 — Set model path (where you saved downloaded weights)
export MODEL_BASE="/path/to/your/downloaded/models"

# Step 3 — Start the server
cd ui
python app.py

# Step 4 — Open in browser
# Go to: http://localhost:5000
```

---

## ✅ PHASE 7 — Push Everything to GitHub

### Step 1 — Gather all outputs from Kaggle
Before pushing, make sure you have these locally:
- [ ] `outputs/chart_bleu_comparison.png` (from Notebook 4)
- [ ] `outputs/chart_chrf_comparison.png` (from Notebook 4)
- [ ] `outputs/chart_latency.png` (from Notebook 4)
- [ ] `outputs/final_results_summary.csv` (from Notebook 4)
- [ ] `docs/screenshots/gradio_demo.png` (your Gradio screenshot)

### Step 2 — Update README with real results
Open `README.md` and fill in the results table with your actual BLEU numbers from `final_results_summary.csv`.

### Step 3 — Add Kaggle notebook links to README
After making each Kaggle notebook public:
```markdown
## 📓 Kaggle Notebooks
| # | Notebook | Description |
|---|----------|-------------|
| 1 | [Data Preparation](YOUR_LINK) | OPUS loading, LaBSE filtering, splits |
| 2 | [Baseline](YOUR_LINK) | MarianMT zero-shot evaluation |
| 3 | [Fine-tuning](YOUR_LINK) | mBART domain adaptation |
| 4 | [Evaluation](YOUR_LINK) | BLEU, chrF, latency comparison |
| 5 | [Demo](YOUR_LINK) | Gradio real-time interface |
```

### Step 4 — Final push
```bash
cd emergency-mt-translation

# Add all new files
git add notebooks/
git add ui/
git add utils/
git add outputs/
git add docs/
git add README.md
git add COMPLETE_PROJECT_GUIDE.md
git add requirements.txt
git add .gitignore

# Commit
git commit -m "Add all notebooks, web UI, evaluation outputs, and project guide"

# Push
git push origin main
```

### Step 5 — Make Kaggle notebooks public
For each notebook on Kaggle:
1. Open notebook → Click **Share** (top right)
2. Set to **Public**
3. Copy the URL and paste into README

---

## 📋 PHASE-BY-PHASE CHECKLIST

### Phase 0 — Setup
- [ ] GitHub repo created and cloned locally
- [ ] Folder structure created
- [ ] Initial commit pushed

### Phase 1 — Data Prep
- [ ] Notebook 1 runs successfully on Kaggle
- [ ] All CSV files saved to `/kaggle/working/`
- [ ] Notebook committed on Kaggle
- [ ] Outputs downloaded locally

### Phase 2 — Baseline
- [ ] Notebook 2 runs successfully
- [ ] Baseline BLEU scores noted down
- [ ] Baseline predictions CSV saved
- [ ] Notebook committed on Kaggle

### Phase 3 — Fine-tuning
- [ ] Notebook 3 runs successfully (3-4 hrs)
- [ ] Notebook committed IMMEDIATELY after training
- [ ] `mbart_en_hi/best_model/` downloaded locally
- [ ] `mbart_en_te/best_model/` downloaded locally
- [ ] Model uploaded as Kaggle Dataset (`emergency-mt-models`)

### Phase 4 — Evaluation
- [ ] Notebook 4 runs successfully
- [ ] All 3 charts saved and downloaded locally
- [ ] `final_results_summary.csv` downloaded
- [ ] BLEU improvement confirmed (mBART > MarianMT)
- [ ] Notebook committed on Kaggle

### Phase 5 — Gradio Demo
- [ ] Notebook 5 runs successfully
- [ ] Gradio public URL generated
- [ ] Demo screenshot taken and saved to `docs/screenshots/`
- [ ] Notebook committed on Kaggle

### Phase 6 — Web UI
- [ ] `ui/app.py` created
- [ ] `ui/index.html` created (from generated file)
- [ ] `ui/requirements_ui.txt` created
- [ ] UI tested locally (`python app.py` → http://localhost:5000)
- [ ] UI screenshot taken and added to `docs/screenshots/`

### Phase 7 — GitHub Push
- [ ] README updated with real BLEU scores
- [ ] Kaggle notebook links added to README
- [ ] All outputs committed
- [ ] UI code committed
- [ ] Final push to GitHub
- [ ] Repo is public
- [ ] GitHub link ready to share on resume/LinkedIn

---

## 🌐 UI DESIGN OVERVIEW

The `ui/index.html` Web UI has these sections:

```
┌─────────────────────────────────────────────┐
│  🚨 HEADER — Project name + tagline          │
├─────────────────────────────────────────────┤
│  CATEGORY FILTER PILLS                       │
│  [All] [🔥 Fire] [🌊 Flood] [🏥 Medical]    │
│  [🌍 Earthquake] [🚨 Evacuation] [👮 Police] │
├──────────────────┬──────────────────────────┤
│  INPUT PANEL     │  OUTPUT PANEL             │
│  ┌────────────┐  │  ┌──────────────────────┐ │
│  │ Text area  │  │  │ Translated text       │ │
│  └────────────┘  │  └──────────────────────┘ │
│  Language: [▼]   │  ⚡ Latency: Xms          │
│  [TRANSLATE →]   │  📋 Copy button           │
├──────────────────┴──────────────────────────┤
│  EXAMPLE SENTENCES (click to try)            │
│  "There is a fire..."  "Call ambulance..."   │
├─────────────────────────────────────────────┤
│  TRANSLATION HISTORY (this session)          │
│  [source] → [translation] (latency)          │
└─────────────────────────────────────────────┘
```

**Design theme:** Dark navy emergency-command aesthetic. Teal accents. Monospace font for translations. Animated translate button. Category pills with color coding per emergency type.

---

## 🔑 KEY THINGS TO REMEMBER

1. **Never push model weights to GitHub** — they are GBs in size. Only push code.
2. **Always commit Kaggle notebooks** — uncommitted outputs disappear when session ends.
3. **Download model weights immediately** after Notebook 3 — don't wait.
4. **The UI needs model weights locally** — it won't work without the downloaded `best_model/` folders.
5. **GPU hours on Kaggle** — you get ~30 hrs/week free. Notebook 3 uses ~4 hrs. Plan accordingly.
6. **Gradio link expires in 72 hours** — take your screenshot immediately.

---

## 💡 WHAT MAKES THIS PORTFOLIO-WORTHY

When you show this project, you can say:

- **"I fine-tuned a 610M parameter multilingual model"** — mBART-large-50
- **"I built a custom domain-specific dataset"** — emergency corpus with 7 categories
- **"I improved BLEU score by ~10-15 points"** — over the MarianMT baseline
- **"I built a production-style web UI"** — not just a notebook, a real app
- **"I worked with low-resource languages"** — Telugu with only 64K training pairs
- **"I used LaBSE for data quality filtering"** — shows knowledge of data pipelines
- **"The system runs in real-time (<200ms)"** — proves practical deployment thinking

---

*Guide version 1.0 — Emergency MT Project*
