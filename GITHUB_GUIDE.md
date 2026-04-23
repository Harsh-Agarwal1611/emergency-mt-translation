# 📤 GitHub Push Guide — Emergency MT Project

Follow these steps exactly to push your project to GitHub.

---

## PART 1 — Create the GitHub Repository

1. Go to https://github.com and sign in
2. Click the **+** icon (top right) → **New repository**
3. Fill in:
   - Repository name: `emergency-mt-translation`
   - Description: `Real-Time Machine Translation for Emergency Response Systems using mBART`
   - Visibility: **Public** (so recruiters can see it)
   - ✅ Check: **Add a README file** → NO (we already have one)
   - ✅ Check: **Add .gitignore** → Select **Python**
4. Click **Create repository**
5. Copy the repository URL — it looks like:
   `https://github.com/YOUR_USERNAME/emergency-mt-translation.git`

---

## PART 2 — Set Up Git on Your Local Machine

Open your terminal (Command Prompt / Git Bash / Terminal) and run:

### Step 1 — Check if Git is installed
```bash
git --version
```
If not installed → download from https://git-scm.com/downloads

### Step 2 — Configure Git (first time only)
```bash
git config --global user.name "Your Name"
git config --global user.email "your.email@gmail.com"
```

---

## PART 3 — Set Up the Project Folder Locally

### Step 1 — Create the folder structure on your machine
```
emergency-mt-translation/
├── notebooks/
│   ├── notebook1_data_prep.py
│   ├── notebook2_baseline.py
│   ├── notebook3_finetune_mbart.py
│   ├── notebook4_evaluation.py
│   └── notebook5_demo.py
├── data/
│   └── .gitkeep               ← empty placeholder
├── outputs/
│   └── .gitkeep               ← empty placeholder
├── requirements.txt
└── README.md
```

### Step 2 — Copy all project files into this folder
Copy all the .py files, requirements.txt, and README.md from the downloaded zip into the folder structure above.

> ⚠️ Do NOT push the `models/` folder — model weights are too large for GitHub (GBs).
> They belong on Kaggle Datasets or HuggingFace Hub instead.

---

## PART 4 — Initialize Git and Push

Open terminal inside your project folder:

```bash
# Navigate to your project folder
cd path/to/emergency-mt-translation

# Initialize git
git init

# Add all files
git add .

# First commit
git commit -m "Initial commit: Emergency MT project with mBART fine-tuning"

# Connect to your GitHub repo (replace YOUR_USERNAME)
git remote add origin https://github.com/YOUR_USERNAME/emergency-mt-translation.git

# Set main branch
git branch -M main

# Push to GitHub
git push -u origin main
```

Enter your GitHub username and password (or token) when prompted.

---

## PART 5 — GitHub Personal Access Token (if password fails)

GitHub no longer accepts passwords for git push. Use a token:

1. Go to GitHub → Settings → Developer Settings → Personal Access Tokens → **Tokens (classic)**
2. Click **Generate new token (classic)**
3. Give it a name: `emergency-mt-push`
4. Select scope: ✅ **repo**
5. Click **Generate token**
6. **COPY THE TOKEN NOW** — you won't see it again
7. Use this token as your password when git push asks for it

---

## PART 6 — Push Future Updates

Every time you make changes:

```bash
# Check what changed
git status

# Add changes
git add .

# Commit with a descriptive message
git commit -m "Add evaluation results and comparison charts"

# Push
git push
```

---

## PART 7 — Add Kaggle Notebook Links to README

After you commit your Kaggle notebooks, copy their public URLs and add them to your README like this:

```markdown
## 📓 Kaggle Notebooks
- [Notebook 1 — Data Prep](https://kaggle.com/your-notebook-link)
- [Notebook 2 — Baseline](https://kaggle.com/your-notebook-link)
- [Notebook 3 — Fine-tuning](https://kaggle.com/your-notebook-link)
- [Notebook 4 — Evaluation](https://kaggle.com/your-notebook-link)
- [Notebook 5 — Demo](https://kaggle.com/your-notebook-link)
```

---

## PART 8 — Make Kaggle Notebooks Public

So you can link them from GitHub:

1. Open each notebook on Kaggle
2. Click **Share** (top right)
3. Set to **Public**
4. Copy the link

---

## PART 9 — .gitignore (already added by GitHub)

Make sure these are in your .gitignore so large files don't get pushed:

```
# Model weights — too large for GitHub
models/
*.bin
*.pt
*.pth
*.safetensors

# Data files — too large
data/raw/
data/filtered/
data/final/
*.csv

# Python cache
__pycache__/
*.pyc
.ipynb_checkpoints/

# Environment
venv/
.env
```

---

## ✅ Final Checklist Before Sharing

- [ ] README.md has project description, results table, and how to run
- [ ] All 5 notebook .py files are pushed
- [ ] requirements.txt is pushed
- [ ] Kaggle notebook links added to README
- [ ] Repository is set to Public
- [ ] Your name and LinkedIn/Kaggle links are in README

---

## 🏆 Your GitHub Repository Will Show

```
📁 emergency-mt-translation
├── 📄 README.md          ← First thing recruiters see
├── 📁 notebooks/          ← 5 clean, well-commented notebooks
└── 📄 requirements.txt   ← Professional touch
```

This is a complete, professional portfolio project. Share the GitHub link on your resume and LinkedIn! 🚀
