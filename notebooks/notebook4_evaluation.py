# ============================================================
#  NOTEBOOK 4 — EVALUATION & COMPARISON
#  Project : Real-Time Machine Translation for Emergency Response
#  Purpose : Compare MarianMT baseline vs fine-tuned mBART
#            Generate all charts and metrics for the report
#  Run on  : Kaggle GPU
# ============================================================

# ── CELL 1 : Setup ───────────────────────────────────────────
import torch, json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path
import sacrebleu
import time

matplotlib_params = {
    'figure.dpi'    : 130,
    'font.size'     : 11,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
}
plt.rcParams.update(matplotlib_params)
sns.set_style("whitegrid")

BASE_DIR = Path("/kaggle/working/emergency_mt")
OUT_DIR  = BASE_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")


# ── CELL 2 : Load All Predictions ───────────────────────────
print("📥 Loading all prediction files...")

# Baseline (MarianMT)
base_hi = pd.read_csv(OUT_DIR / "baseline_preds_en_hi.csv")
base_te = pd.read_csv(OUT_DIR / "baseline_preds_en_te.csv")
base_emrg_hi = pd.read_csv(OUT_DIR / "baseline_emergency_preds_en_hi.csv")
base_emrg_te = pd.read_csv(OUT_DIR / "baseline_emergency_preds_en_te.csv")

# Fine-tuned mBART
mbart_hi = pd.read_csv(OUT_DIR / "mbart_preds_en_hi.csv")
mbart_te = pd.read_csv(OUT_DIR / "mbart_preds_en_te.csv")
mbart_emrg_hi = pd.read_csv(OUT_DIR / "mbart_emergency_preds_en_hi.csv")
mbart_emrg_te = pd.read_csv(OUT_DIR / "mbart_emergency_preds_en_te.csv")

# Load saved results JSONs
with open(OUT_DIR / "baseline_results.json") as f:
    baseline_res = json.load(f)
with open(OUT_DIR / "mbart_results.json") as f:
    mbart_res = json.load(f)

print("✅ All files loaded!")


# ── CELL 3 : Compute chrF Scores ────────────────────────────
# chrF is better than BLEU for morphologically rich languages like Hindi/Telugu

def compute_chrf(hypotheses, references):
    result = sacrebleu.corpus_chrf(hypotheses, [references])
    return round(result.score, 2)

metrics = {
    "en_hi": {
        "MarianMT": {
            "bleu_general"  : baseline_res["en_hi"]["general_bleu"],
            "bleu_emergency": baseline_res["en_hi"]["emergency_bleu"],
            "chrf_general"  : compute_chrf(base_hi["marian_pred"].tolist(),
                                            base_hi["reference"].tolist()),
            "chrf_emergency": compute_chrf(base_emrg_hi["marian_pred"].tolist(),
                                            base_emrg_hi["reference"].tolist()),
            "latency_ms"    : baseline_res["en_hi"]["latency_ms"],
        },
        "mBART (fine-tuned)": {
            "bleu_general"  : mbart_res["en_hi"]["general_bleu"],
            "bleu_emergency": mbart_res["en_hi"]["emergency_bleu"],
            "chrf_general"  : compute_chrf(mbart_hi["mbart_pred"].tolist(),
                                            mbart_hi["reference"].tolist()),
            "chrf_emergency": compute_chrf(mbart_emrg_hi["mbart_pred"].tolist(),
                                            mbart_emrg_hi["reference"].tolist()),
            "latency_ms"    : mbart_res["en_hi"]["latency_ms"],
        }
    },
    "en_te": {
        "MarianMT": {
            "bleu_general"  : baseline_res["en_te"]["general_bleu"],
            "bleu_emergency": baseline_res["en_te"]["emergency_bleu"],
            "chrf_general"  : compute_chrf(base_te["marian_pred"].tolist(),
                                            base_te["reference"].tolist()),
            "chrf_emergency": compute_chrf(base_emrg_te["marian_pred"].tolist(),
                                            base_emrg_te["reference"].tolist()),
            "latency_ms"    : baseline_res["en_te"]["latency_ms"],
        },
        "mBART (fine-tuned)": {
            "bleu_general"  : mbart_res["en_te"]["general_bleu"],
            "bleu_emergency": mbart_res["en_te"]["emergency_bleu"],
            "chrf_general"  : compute_chrf(mbart_te["mbart_pred"].tolist(),
                                            mbart_te["reference"].tolist()),
            "chrf_emergency": compute_chrf(mbart_emrg_te["mbart_pred"].tolist(),
                                            mbart_emrg_te["reference"].tolist()),
            "latency_ms"    : mbart_res["en_te"]["latency_ms"],
        }
    }
}

with open(OUT_DIR / "full_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("✅ All metrics computed and saved!")


# ── CELL 4 : Chart 1 — BLEU Comparison Bar Chart ────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("BLEU Score: MarianMT Baseline vs Fine-tuned mBART",
             fontsize=14, fontweight='bold')

colors = ['#4C72B0', '#DD8452']
labels = ['MarianMT\n(Baseline)', 'mBART\n(Fine-tuned)']

for ax, (lang, title) in zip(axes, [("en_hi", "English → Hindi"),
                                      ("en_te", "English → Telugu")]):
    general  = [metrics[lang]["MarianMT"]["bleu_general"],
                metrics[lang]["mBART (fine-tuned)"]["bleu_general"]]
    emergency= [metrics[lang]["MarianMT"]["bleu_emergency"],
                metrics[lang]["mBART (fine-tuned)"]["bleu_emergency"]]

    x = np.arange(2)
    w = 0.35
    bars1 = ax.bar(x - w/2, general,   w, label='General', color=colors, alpha=0.85)
    bars2 = ax.bar(x + w/2, emergency, w, label='Emergency', color=colors, alpha=0.5,
                   edgecolor=colors, linewidth=1.5, linestyle='--')

    ax.set_title(title, fontweight='bold')
    ax.set_ylabel("BLEU Score")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, max(general + emergency) * 1.25)
    ax.legend()

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'{bar.get_height():.1f}', ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'{bar.get_height():.1f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(OUT_DIR / "chart_bleu_comparison.png", bbox_inches='tight')
plt.show()
print("✅ BLEU comparison chart saved!")


# ── CELL 5 : Chart 2 — chrF Comparison ──────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("chrF Score: MarianMT Baseline vs Fine-tuned mBART",
             fontsize=14, fontweight='bold')

for ax, (lang, title) in zip(axes, [("en_hi", "English → Hindi"),
                                      ("en_te", "English → Telugu")]):
    gen  = [metrics[lang]["MarianMT"]["chrf_general"],
            metrics[lang]["mBART (fine-tuned)"]["chrf_general"]]
    emrg = [metrics[lang]["MarianMT"]["chrf_emergency"],
            metrics[lang]["mBART (fine-tuned)"]["chrf_emergency"]]

    x = np.arange(2); w = 0.35
    ax.bar(x - w/2, gen,  w, label='General',   color=['#4C72B0','#DD8452'], alpha=0.85)
    ax.bar(x + w/2, emrg, w, label='Emergency', color=['#4C72B0','#DD8452'], alpha=0.5,
           edgecolor=['#4C72B0','#DD8452'], linewidth=1.5)
    ax.set_title(title, fontweight='bold')
    ax.set_ylabel("chrF Score")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, max(gen + emrg) * 1.25)
    ax.legend()

plt.tight_layout()
plt.savefig(OUT_DIR / "chart_chrf_comparison.png", bbox_inches='tight')
plt.show()


# ── CELL 6 : Chart 3 — Latency Comparison ───────────────────
fig, ax = plt.subplots(figsize=(8, 5))
langs    = ['EN→HI', 'EN→TE']
marian_l = [metrics["en_hi"]["MarianMT"]["latency_ms"],
            metrics["en_te"]["MarianMT"]["latency_ms"]]
mbart_l  = [metrics["en_hi"]["mBART (fine-tuned)"]["latency_ms"],
            metrics["en_te"]["mBART (fine-tuned)"]["latency_ms"]]

x = np.arange(2); w = 0.35
ax.bar(x - w/2, marian_l, w, label='MarianMT',         color='#4C72B0', alpha=0.85)
ax.bar(x + w/2, mbart_l,  w, label='mBART (fine-tuned)', color='#DD8452', alpha=0.85)
ax.axhline(y=1000, color='red', linestyle='--', linewidth=1, label='1 second threshold')
ax.set_title("Translation Latency (ms/sentence)", fontweight='bold')
ax.set_ylabel("Latency (ms)")
ax.set_xticks(x); ax.set_xticklabels(langs)
ax.legend()

for bars, vals in [(ax.containers[0], marian_l), (ax.containers[1], mbart_l)]:
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                f'{val}ms', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(OUT_DIR / "chart_latency.png", bbox_inches='tight')
plt.show()


# ── CELL 7 : Qualitative Analysis Table ─────────────────────
print("\n" + "="*70)
print("QUALITATIVE ANALYSIS — Side-by-side Translation Examples")
print("="*70)

for lang, emrg_base, emrg_mbart, label in [
    ("EN→HI", base_emrg_hi, mbart_emrg_hi, "hi"),
    ("EN→TE", base_emrg_te, mbart_emrg_te, "te"),
]:
    print(f"\n{'─'*70}")
    print(f"  {lang} — Emergency Sentence Translations")
    print(f"{'─'*70}")
    for i in range(5):
        print(f"\n  [{i+1}] Source    : {emrg_base['source'].iloc[i]}")
        print(f"       Reference : {emrg_base['reference'].iloc[i]}")
        print(f"       MarianMT  : {emrg_base['marian_pred'].iloc[i]}")
        print(f"       mBART FT  : {emrg_mbart['mbart_pred'].iloc[i]}")


# ── CELL 8 : Final Summary Table ────────────────────────────
print("\n" + "="*70)
print("FINAL RESULTS SUMMARY")
print("="*70)

summary = []
for lang in ["en_hi", "en_te"]:
    for model_name in ["MarianMT", "mBART (fine-tuned)"]:
        m = metrics[lang][model_name]
        summary.append({
            "Language Pair": lang.upper().replace("_", "→"),
            "Model"        : model_name,
            "BLEU General" : m["bleu_general"],
            "BLEU Emergency": m["bleu_emergency"],
            "chrF General" : m["chrf_general"],
            "chrF Emergency": m["chrf_emergency"],
            "Latency (ms)" : m["latency_ms"],
        })

df_summary = pd.DataFrame(summary)
print(df_summary.to_string(index=False))
df_summary.to_csv(OUT_DIR / "final_results_summary.csv", index=False)

print("\n✅ Notebook 4 Complete! All charts and metrics saved.")
print("   Commit this notebook now.")
