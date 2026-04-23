# ============================================================
#  NOTEBOOK 3 — FINE-TUNING mBART-large-50
#  Project : Real-Time Machine Translation for Emergency Response
#  Purpose : Fine-tune mBART on emergency domain corpus
#  Run on  : Kaggle GPU (P100 / T4 — 16GB VRAM)
#  Time    : ~3-4 hours for both language pairs
# ============================================================

# ── CELL 1 : Setup ───────────────────────────────────────────
import torch, os, json, time
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

from transformers import (
    MBartForConditionalGeneration,
    MBart50TokenizerFast,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback
)
from datasets import Dataset
import sacrebleu

SEED   = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

BASE_DIR  = Path("/kaggle/working/emergency_mt")
FINAL_DIR = BASE_DIR / "data/final"
MODEL_DIR = BASE_DIR / "models"
OUT_DIR   = BASE_DIR / "outputs"
LOG_DIR   = BASE_DIR / "logs"

for d in [MODEL_DIR, OUT_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device : {DEVICE}")
print(f"GPU    : {torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'None'}")
print(f"VRAM   : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")


# ── CELL 2 : Load Data ───────────────────────────────────────
print("📥 Loading final datasets...")

hi_train = pd.read_csv(FINAL_DIR / "train_en_hi.csv")
hi_val   = pd.read_csv(FINAL_DIR / "val_en_hi.csv")
hi_test  = pd.read_csv(FINAL_DIR / "test_en_hi.csv")

te_train = pd.read_csv(FINAL_DIR / "train_en_te.csv")
te_val   = pd.read_csv(FINAL_DIR / "val_en_te.csv")
te_test  = pd.read_csv(FINAL_DIR / "test_en_te.csv")

EMERGENCY_HI = pd.read_csv(BASE_DIR / "data/raw/emergency_en_hi.csv")
EMERGENCY_TE = pd.read_csv(BASE_DIR / "data/raw/emergency_en_te.csv")

print(f"EN-HI  → Train: {len(hi_train):,} | Val: {len(hi_val):,} | Test: {len(hi_test):,}")
print(f"EN-TE  → Train: {len(te_train):,} | Val: {len(te_val):,} | Test: {len(te_test):,}")


# ── CELL 3 : Load mBART Model & Tokenizer ────────────────────
MODEL_NAME = "facebook/mbart-large-50-many-to-many-mmt"
print(f"\n📥 Loading mBART model: {MODEL_NAME}")
print("⏳ This takes ~3 minutes (~2.4 GB download)...\n")

tokenizer = MBart50TokenizerFast.from_pretrained(MODEL_NAME)
model     = MBartForConditionalGeneration.from_pretrained(MODEL_NAME)
model     = model.to(DEVICE)

print(f"✅ mBART loaded!")
print(f"   Parameters : {sum(p.numel() for p in model.parameters()):,}")
print(f"   Trainable  : {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")


# ── CELL 4 : Tokenization Function ──────────────────────────
MAX_INPUT_LEN  = 128
MAX_TARGET_LEN = 128

def tokenize_fn(examples, src_lang, tgt_lang, src_col, tgt_col):
    tokenizer.src_lang = src_lang
    inputs = tokenizer(
        examples[src_col],
        max_length=MAX_INPUT_LEN,
        truncation=True,
        padding=False
    )
    with tokenizer.as_target_tokenizer():
        targets = tokenizer(
            examples[tgt_col],
            max_length=MAX_TARGET_LEN,
            truncation=True,
            padding=False
        )
    inputs["labels"] = targets["input_ids"]
    return inputs


def df_to_hf_dataset(df, src_col, tgt_col, src_lang, tgt_lang):
    hf = Dataset.from_pandas(df[[src_col, tgt_col]].dropna())
    tokenized = hf.map(
        lambda x: tokenize_fn(x, src_lang, tgt_lang, src_col, tgt_col),
        batched=True,
        remove_columns=hf.column_names
    )
    return tokenized


# ── CELL 5 : BLEU Compute Function ──────────────────────────
def compute_metrics_factory(tgt_lang_code, tgt_col):
    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        if isinstance(preds, tuple):
            preds = preds[0]

        # Replace -100 in labels
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)

        decoded_preds  = tokenizer.batch_decode(preds,   skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels,  skip_special_tokens=True)

        decoded_preds  = [p.strip() for p in decoded_preds]
        decoded_labels = [l.strip() for l in decoded_labels]

        bleu = sacrebleu.corpus_bleu(decoded_preds, [decoded_labels])
        return {"bleu": round(bleu.score, 2)}
    return compute_metrics


# ============================================================
#  PART A — FINE-TUNE EN → HI
# ============================================================

# ── CELL 6A : Tokenize EN-HI ─────────────────────────────────
print("\n" + "="*50)
print("PART A: Fine-tuning EN → HI")
print("="*50)

SRC_LANG_HI = "en_XX"
TGT_LANG_HI = "hi_IN"

print("🔄 Tokenizing EN-HI datasets...")
hi_train_tok = df_to_hf_dataset(hi_train, "en", "hi", SRC_LANG_HI, TGT_LANG_HI)
hi_val_tok   = df_to_hf_dataset(hi_val,   "en", "hi", SRC_LANG_HI, TGT_LANG_HI)
print(f"✅ Train: {len(hi_train_tok):,} | Val: {len(hi_val_tok):,}")


# ── CELL 7A : Training Arguments EN-HI ──────────────────────
HI_MODEL_DIR = MODEL_DIR / "mbart_en_hi"

training_args_hi = Seq2SeqTrainingArguments(
    output_dir                  = str(HI_MODEL_DIR),
    num_train_epochs            = 5,
    per_device_train_batch_size = 16,
    per_device_eval_batch_size  = 16,
    warmup_steps                = 500,
    weight_decay                = 0.01,
    learning_rate               = 5e-5,
    fp16                        = True,          # Mixed precision — uses less VRAM
    predict_with_generate       = True,
    generation_max_length       = MAX_TARGET_LEN,
    evaluation_strategy         = "epoch",
    save_strategy               = "epoch",
    load_best_model_at_end      = True,
    metric_for_best_model       = "bleu",
    greater_is_better           = True,
    logging_dir                 = str(LOG_DIR / "hi"),
    logging_steps               = 100,
    save_total_limit            = 2,             # Keep only 2 checkpoints to save disk
    seed                        = SEED,
    report_to                   = "none",        # Disable wandb
)

data_collator_hi = DataCollatorForSeq2Seq(
    tokenizer, model=model, padding=True, pad_to_multiple_of=8
)

trainer_hi = Seq2SeqTrainer(
    model           = model,
    args            = training_args_hi,
    train_dataset   = hi_train_tok,
    eval_dataset    = hi_val_tok,
    tokenizer       = tokenizer,
    data_collator   = data_collator_hi,
    compute_metrics = compute_metrics_factory(TGT_LANG_HI, "hi"),
    callbacks       = [EarlyStoppingCallback(early_stopping_patience=2)]
)


# ── CELL 8A : Train EN-HI ────────────────────────────────────
print("\n🚀 Starting EN-HI fine-tuning...")
print("   Epochs    : 5 (early stopping patience=2)")
print("   Batch size: 16")
print("   FP16      : True")
print("   ETA       : ~1.5-2 hours\n")

start = time.time()
train_result_hi = trainer_hi.train()
elapsed = (time.time() - start) / 60

print(f"\n✅ EN-HI Training complete in {elapsed:.1f} minutes!")
print(f"   Final loss: {train_result_hi.training_loss:.4f}")

# Save model
trainer_hi.save_model(str(HI_MODEL_DIR / "best_model"))
tokenizer.save_pretrained(str(HI_MODEL_DIR / "best_model"))
print(f"✅ Model saved to {HI_MODEL_DIR / 'best_model'}")


# ── CELL 9A : Evaluate EN-HI ────────────────────────────────
print("\n📊 Evaluating fine-tuned EN-HI model...")
tokenizer.src_lang = SRC_LANG_HI
forced_bos = tokenizer.lang_code_to_id[TGT_LANG_HI]

def translate_mbart(texts, mdl, tok, forced_bos_id,
                    src_lang, batch_size=32):
    tok.src_lang = src_lang
    translations = []
    mdl.eval()
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        inputs = tok(batch, return_tensors="pt",
                     padding=True, truncation=True,
                     max_length=128).to(DEVICE)
        with torch.no_grad():
            outputs = mdl.generate(
                **inputs,
                forced_bos_token_id=forced_bos_id,
                num_beams=4,
                max_length=128,
                early_stopping=True
            )
        decoded = tok.batch_decode(outputs, skip_special_tokens=True)
        translations.extend(decoded)
    return translations

hi_mbart_preds = translate_mbart(
    hi_test['en'].tolist(), model, tokenizer, forced_bos, SRC_LANG_HI
)
hi_mbart_bleu = sacrebleu.corpus_bleu(
    hi_mbart_preds, [hi_test['hi'].tolist()]
).score

# Emergency evaluation
hi_emrg_mbart = translate_mbart(
    EMERGENCY_HI['en'].tolist(), model, tokenizer, forced_bos, SRC_LANG_HI
)
hi_emrg_mbart_bleu = sacrebleu.corpus_bleu(
    hi_emrg_mbart, [EMERGENCY_HI['hi'].tolist()]
).score

# Latency
start_lat = time.time()
translate_mbart(hi_test['en'].tolist()[:50], model, tokenizer,
                forced_bos, SRC_LANG_HI, batch_size=1)
hi_mbart_latency = round(((time.time() - start_lat) / 50) * 1000, 2)

print(f"\n📊 mBART EN-HI Fine-tuned Results:")
print(f"   General BLEU   : {round(hi_mbart_bleu, 2)}")
print(f"   Emergency BLEU : {round(hi_emrg_mbart_bleu, 2)}")
print(f"   Latency        : {hi_mbart_latency} ms/sentence")

# Save predictions
pd.DataFrame({
    "source"     : hi_test['en'].tolist(),
    "reference"  : hi_test['hi'].tolist(),
    "mbart_pred" : hi_mbart_preds
}).to_csv(OUT_DIR / "mbart_preds_en_hi.csv", index=False)

pd.DataFrame({
    "source"     : EMERGENCY_HI['en'].tolist(),
    "reference"  : EMERGENCY_HI['hi'].tolist(),
    "mbart_pred" : hi_emrg_mbart
}).to_csv(OUT_DIR / "mbart_emergency_preds_en_hi.csv", index=False)


# ============================================================
#  PART B — FINE-TUNE EN → TE
# ============================================================

# ── CELL 6B : Reload model fresh for EN-TE ───────────────────
print("\n" + "="*50)
print("PART B: Fine-tuning EN → TE")
print("="*50)

# Reload fresh model weights for EN-TE training
print("📥 Reloading mBART for EN-TE fine-tuning...")
model_te = MBartForConditionalGeneration.from_pretrained(MODEL_NAME).to(DEVICE)

SRC_LANG_TE = "en_XX"
TGT_LANG_TE = "te_IN"

print("🔄 Tokenizing EN-TE datasets...")
te_train_tok = df_to_hf_dataset(te_train, "en", "te", SRC_LANG_TE, TGT_LANG_TE)
te_val_tok   = df_to_hf_dataset(te_val,   "en", "te", SRC_LANG_TE, TGT_LANG_TE)
print(f"✅ Train: {len(te_train_tok):,} | Val: {len(te_val_tok):,}")


# ── CELL 7B : Training Arguments EN-TE ──────────────────────
TE_MODEL_DIR = MODEL_DIR / "mbart_en_te"

training_args_te = Seq2SeqTrainingArguments(
    output_dir                  = str(TE_MODEL_DIR),
    num_train_epochs            = 7,             # More epochs for low-resource TE
    per_device_train_batch_size = 16,
    per_device_eval_batch_size  = 16,
    warmup_steps                = 300,
    weight_decay                = 0.01,
    learning_rate               = 5e-5,
    fp16                        = True,
    predict_with_generate       = True,
    generation_max_length       = MAX_TARGET_LEN,
    evaluation_strategy         = "epoch",
    save_strategy               = "epoch",
    load_best_model_at_end      = True,
    metric_for_best_model       = "bleu",
    greater_is_better           = True,
    logging_dir                 = str(LOG_DIR / "te"),
    logging_steps               = 100,
    save_total_limit            = 2,
    seed                        = SEED,
    report_to                   = "none",
)

data_collator_te = DataCollatorForSeq2Seq(
    tokenizer, model=model_te, padding=True, pad_to_multiple_of=8
)

trainer_te = Seq2SeqTrainer(
    model           = model_te,
    args            = training_args_te,
    train_dataset   = te_train_tok,
    eval_dataset    = te_val_tok,
    tokenizer       = tokenizer,
    data_collator   = data_collator_te,
    compute_metrics = compute_metrics_factory(TGT_LANG_TE, "te"),
    callbacks       = [EarlyStoppingCallback(early_stopping_patience=2)]
)

# ── CELL 8B : Train EN-TE ────────────────────────────────────
print("\n🚀 Starting EN-TE fine-tuning...")
print("   Epochs    : 7 (low-resource, needs more epochs)")
print("   Batch size: 16")
print("   FP16      : True")
print("   ETA       : ~1-1.5 hours\n")

start = time.time()
train_result_te = trainer_te.train()
elapsed = (time.time() - start) / 60

print(f"\n✅ EN-TE Training complete in {elapsed:.1f} minutes!")
print(f"   Final loss: {train_result_te.training_loss:.4f}")

trainer_te.save_model(str(TE_MODEL_DIR / "best_model"))
tokenizer.save_pretrained(str(TE_MODEL_DIR / "best_model"))
print(f"✅ Model saved to {TE_MODEL_DIR / 'best_model'}")


# ── CELL 9B : Evaluate EN-TE ─────────────────────────────────
print("\n📊 Evaluating fine-tuned EN-TE model...")
forced_bos_te = tokenizer.lang_code_to_id[TGT_LANG_TE]

te_mbart_preds = translate_mbart(
    te_test['en'].tolist(), model_te, tokenizer, forced_bos_te, SRC_LANG_TE
)
te_mbart_bleu = sacrebleu.corpus_bleu(
    te_mbart_preds, [te_test['te'].tolist()]
).score

te_emrg_mbart = translate_mbart(
    EMERGENCY_TE['en'].tolist(), model_te, tokenizer, forced_bos_te, SRC_LANG_TE
)
te_emrg_mbart_bleu = sacrebleu.corpus_bleu(
    te_emrg_mbart, [EMERGENCY_TE['te'].tolist()]
).score

start_lat = time.time()
translate_mbart(te_test['en'].tolist()[:50], model_te, tokenizer,
                forced_bos_te, SRC_LANG_TE, batch_size=1)
te_mbart_latency = round(((time.time() - start_lat) / 50) * 1000, 2)

print(f"\n📊 mBART EN-TE Fine-tuned Results:")
print(f"   General BLEU   : {round(te_mbart_bleu, 2)}")
print(f"   Emergency BLEU : {round(te_emrg_mbart_bleu, 2)}")
print(f"   Latency        : {te_mbart_latency} ms/sentence")

pd.DataFrame({
    "source"     : te_test['en'].tolist(),
    "reference"  : te_test['te'].tolist(),
    "mbart_pred" : te_mbart_preds
}).to_csv(OUT_DIR / "mbart_preds_en_te.csv", index=False)

pd.DataFrame({
    "source"     : EMERGENCY_TE['en'].tolist(),
    "reference"  : EMERGENCY_TE['te'].tolist(),
    "mbart_pred" : te_emrg_mbart
}).to_csv(OUT_DIR / "mbart_emergency_preds_en_te.csv", index=False)


# ── CELL 10 : Save All Results ───────────────────────────────
results = {
    "model": "mBART-large-50 (fine-tuned)",
    "en_hi": {
        "general_bleu"  : round(hi_mbart_bleu, 2),
        "emergency_bleu": round(hi_emrg_mbart_bleu, 2),
        "latency_ms"    : hi_mbart_latency,
        "train_loss"    : round(train_result_hi.training_loss, 4),
    },
    "en_te": {
        "general_bleu"  : round(te_mbart_bleu, 2),
        "emergency_bleu": round(te_emrg_mbart_bleu, 2),
        "latency_ms"    : te_mbart_latency,
        "train_loss"    : round(train_result_te.training_loss, 4),
    }
}

with open(OUT_DIR / "mbart_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("\n" + "="*50)
print("📊 mBART FINE-TUNED SUMMARY")
print("="*50)
print(f"EN-HI General BLEU   : {round(hi_mbart_bleu, 2)}")
print(f"EN-HI Emergency BLEU : {round(hi_emrg_mbart_bleu, 2)}")
print(f"EN-HI Latency        : {hi_mbart_latency} ms/sentence")
print(f"EN-TE General BLEU   : {round(te_mbart_bleu, 2)}")
print(f"EN-TE Emergency BLEU : {round(te_emrg_mbart_bleu, 2)}")
print(f"EN-TE Latency        : {te_mbart_latency} ms/sentence")
print("="*50)
print("\n✅ Notebook 3 Complete! COMMIT THIS NOTEBOOK NOW.")
print("   Download model weights from Output tab before session ends!")
