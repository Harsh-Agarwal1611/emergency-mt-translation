# ============================================================
#  NOTEBOOK 2 — BASELINE : MarianMT (No Fine-tuning)
#  Project : Real-Time Machine Translation for Emergency Response
#  Purpose : Establish BLEU baseline before fine-tuning
#  Run on  : Kaggle GPU
# ============================================================

# ── CELL 1 : Setup ───────────────────────────────────────────
import torch, time, json
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm

from transformers import MarianMTModel, MarianTokenizer
import sacrebleu

SEED = 42
BASE_DIR  = Path("/kaggle/working/emergency_mt")
FINAL_DIR = BASE_DIR / "data/final"
OUT_DIR   = BASE_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device : {DEVICE}")
print(f"GPU    : {torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'None'}")


# ── CELL 2 : Load Test Sets ──────────────────────────────────
hi_test = pd.read_csv(FINAL_DIR / "test_en_hi.csv")
te_test = pd.read_csv(FINAL_DIR / "test_en_te.csv")

# Also load the raw emergency sentences for targeted evaluation
import os
EMERGENCY_HI = pd.read_csv(BASE_DIR / "data/raw/emergency_en_hi.csv")
EMERGENCY_TE = pd.read_csv(BASE_DIR / "data/raw/emergency_en_te.csv")

print(f"EN-HI test  : {len(hi_test):,} sentences")
print(f"EN-TE test  : {len(te_test):,} sentences")
print(f"Emergency HI: {len(EMERGENCY_HI)} sentences")
print(f"Emergency TE: {len(EMERGENCY_TE)} sentences")


# ── CELL 3 : Translation Helper ─────────────────────────────
def translate_batch(texts, model, tokenizer, device, batch_size=32):
    """Translate a list of texts using the given model."""
    translations = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        inputs = tokenizer(batch, return_tensors="pt",
                           padding=True, truncation=True,
                           max_length=128).to(device)
        with torch.no_grad():
            outputs = model.generate(**inputs,
                                     num_beams=4,
                                     max_length=128,
                                     early_stopping=True)
        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        translations.extend(decoded)
    return translations


def compute_bleu(hypotheses, references):
    """Compute corpus BLEU score."""
    result = sacrebleu.corpus_bleu(hypotheses, [references])
    return round(result.score, 2)


def measure_latency(texts, model, tokenizer, device, n=50):
    """Measure average translation latency per sentence."""
    sample = texts[:n]
    start = time.time()
    translate_batch(sample, model, tokenizer, device, batch_size=1)
    elapsed = time.time() - start
    return round((elapsed / n) * 1000, 2)  # ms per sentence


# ── CELL 4 : Baseline EN → HI (MarianMT) ────────────────────
print("📥 Loading MarianMT EN→HI model...")
marian_hi_name = "Helsinki-NLP/opus-mt-en-hi"
marian_hi_tok  = MarianTokenizer.from_pretrained(marian_hi_name)
marian_hi_model = MarianMTModel.from_pretrained(marian_hi_name).to(DEVICE)
marian_hi_model.eval()
print("✅ MarianMT EN-HI loaded!")

# Translate test set
print("\n🔄 Translating EN-HI test set...")
hi_preds = translate_batch(hi_test['en'].tolist(), marian_hi_model,
                            marian_hi_tok, DEVICE)
hi_bleu = compute_bleu(hi_preds, hi_test['hi'].tolist())

# Translate emergency sentences specifically
print("🚨 Translating emergency sentences EN-HI...")
hi_emrg_preds = translate_batch(EMERGENCY_HI['en'].tolist(),
                                  marian_hi_model, marian_hi_tok, DEVICE)
hi_emrg_bleu = compute_bleu(hi_emrg_preds, EMERGENCY_HI['hi'].tolist())

# Latency
hi_latency = measure_latency(hi_test['en'].tolist(), marian_hi_model,
                              marian_hi_tok, DEVICE)

print(f"\n📊 MarianMT EN-HI Results:")
print(f"   General BLEU    : {hi_bleu}")
print(f"   Emergency BLEU  : {hi_emrg_bleu}")
print(f"   Latency         : {hi_latency} ms/sentence")

# Show some examples
print("\n🔍 Sample translations (EN → HI):")
for i in range(5):
    print(f"\n  Source   : {hi_test['en'].iloc[i]}")
    print(f"  Reference: {hi_test['hi'].iloc[i]}")
    print(f"  MarianMT : {hi_preds[i]}")


# ── CELL 5 : Baseline EN → TE (MarianMT) ────────────────────
print("\n📥 Loading MarianMT EN→TE model...")
marian_te_name  = "Helsinki-NLP/opus-mt-en-mul"  # multilingual fallback for Telugu
# Note: Helsinki-NLP/opus-mt-en-te may not exist; we use multilingual model
# and check — if it exists, we prefer it
try:
    marian_te_tok   = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-te")
    marian_te_model = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-en-te").to(DEVICE)
    marian_te_name  = "Helsinki-NLP/opus-mt-en-te"
    print("✅ opus-mt-en-te loaded!")
except Exception:
    print("⚠️  opus-mt-en-te not found, using opus-mt-mul-en as fallback")
    marian_te_name  = "Helsinki-NLP/opus-mt-mul-en"
    marian_te_tok   = MarianTokenizer.from_pretrained(marian_te_name)
    marian_te_model = MarianMTModel.from_pretrained(marian_te_name).to(DEVICE)
    print(f"✅ {marian_te_name} loaded!")

marian_te_model.eval()

print("\n🔄 Translating EN-TE test set...")
te_preds = translate_batch(te_test['en'].tolist(), marian_te_model,
                            marian_te_tok, DEVICE)
te_bleu = compute_bleu(te_preds, te_test['te'].tolist())

print("🚨 Translating emergency sentences EN-TE...")
te_emrg_preds = translate_batch(EMERGENCY_TE['en'].tolist(),
                                  marian_te_model, marian_te_tok, DEVICE)
te_emrg_bleu = compute_bleu(te_emrg_preds, EMERGENCY_TE['te'].tolist())

te_latency = measure_latency(te_test['en'].tolist(), marian_te_model,
                              marian_te_tok, DEVICE)

print(f"\n📊 MarianMT EN-TE Results:")
print(f"   General BLEU    : {te_bleu}")
print(f"   Emergency BLEU  : {te_emrg_bleu}")
print(f"   Latency         : {te_latency} ms/sentence")


# ── CELL 6 : Save Baseline Results ──────────────────────────
baseline_results = {
    "model": "MarianMT (baseline - no fine-tuning)",
    "en_hi": {
        "model_name"    : marian_hi_name,
        "general_bleu"  : hi_bleu,
        "emergency_bleu": hi_emrg_bleu,
        "latency_ms"    : hi_latency,
        "test_size"     : len(hi_test)
    },
    "en_te": {
        "model_name"    : marian_te_name,
        "general_bleu"  : te_bleu,
        "emergency_bleu": te_emrg_bleu,
        "latency_ms"    : te_latency,
        "test_size"     : len(te_test)
    }
}

with open(OUT_DIR / "baseline_results.json", "w") as f:
    json.dump(baseline_results, f, indent=2)

# Save predictions for later comparison
pd.DataFrame({
    "source"    : hi_test['en'].tolist(),
    "reference" : hi_test['hi'].tolist(),
    "marian_pred": hi_preds
}).to_csv(OUT_DIR / "baseline_preds_en_hi.csv", index=False)

pd.DataFrame({
    "source"    : te_test['en'].tolist(),
    "reference" : te_test['te'].tolist(),
    "marian_pred": te_preds
}).to_csv(OUT_DIR / "baseline_preds_en_te.csv", index=False)

# Save emergency predictions
pd.DataFrame({
    "source"         : EMERGENCY_HI['en'].tolist(),
    "reference"      : EMERGENCY_HI['hi'].tolist(),
    "marian_pred"    : hi_emrg_preds
}).to_csv(OUT_DIR / "baseline_emergency_preds_en_hi.csv", index=False)

pd.DataFrame({
    "source"         : EMERGENCY_TE['en'].tolist(),
    "reference"      : EMERGENCY_TE['te'].tolist(),
    "marian_pred"    : te_emrg_preds
}).to_csv(OUT_DIR / "baseline_emergency_preds_en_te.csv", index=False)

print("\n" + "="*50)
print("📊 BASELINE SUMMARY")
print("="*50)
print(f"EN-HI General BLEU   : {hi_bleu}")
print(f"EN-HI Emergency BLEU : {hi_emrg_bleu}")
print(f"EN-HI Latency        : {hi_latency} ms/sentence")
print(f"EN-TE General BLEU   : {te_bleu}")
print(f"EN-TE Emergency BLEU : {te_emrg_bleu}")
print(f"EN-TE Latency        : {te_latency} ms/sentence")
print("="*50)
print("\n✅ Notebook 2 Complete! Commit and note these BLEU scores.")
print("   These are the numbers we need to BEAT with fine-tuned mBART.")
