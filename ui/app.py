# ui/app.py
# ============================================================
#  Emergency MT — Flask Backend
#  Serves the web UI and handles translation API requests
#  Run: python app.py
#  Open: http://localhost:5000
# ============================================================

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import torch
from transformers import MBartForConditionalGeneration, MBart50TokenizerFast
import time
import os
import sys

app = Flask(__name__, static_folder=".")
CORS(app)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── Model path config ──────────────────────────────────────
# Set MODEL_BASE env variable OR update the path below
# After running Notebook 3, download the model weights from
# Kaggle Output tab and point this to that folder.
MODEL_BASE = os.environ.get(
    "MODEL_BASE",
    os.path.join(os.path.dirname(__file__), "..", "models")
)

HI_MODEL_PATH = os.path.join(MODEL_BASE, "mbart_en_hi", "best_model")
TE_MODEL_PATH = os.path.join(MODEL_BASE, "mbart_en_te", "best_model")

print(f"\n{'='*55}")
print("  Emergency MT — Translation Server")
print(f"{'='*55}")
print(f"  Device      : {DEVICE}")
print(f"  Model base  : {MODEL_BASE}")
print(f"  HI model    : {HI_MODEL_PATH}")
print(f"  TE model    : {TE_MODEL_PATH}")
print(f"{'='*55}\n")

# ── Load models ────────────────────────────────────────────
def load_model(path, name):
    if not os.path.exists(path):
        print(f"⚠️  {name} model not found at: {path}")
        print(f"   Run Notebook 3 on Kaggle, download the weights,")
        print(f"   and place them at the path above.\n")
        return None
    print(f"📥 Loading {name} model...")
    start = time.time()
    model = MBartForConditionalGeneration.from_pretrained(path).to(DEVICE).eval()
    elapsed = round(time.time() - start, 1)
    print(f"✅ {name} loaded in {elapsed}s\n")
    return model

print("📥 Loading tokenizer...")
try:
    # Try loading tokenizer from either model path
    tok_path = HI_MODEL_PATH if os.path.exists(HI_MODEL_PATH) else TE_MODEL_PATH
    TOKENIZER = MBart50TokenizerFast.from_pretrained(tok_path)
    print("✅ Tokenizer loaded\n")
except Exception as e:
    print(f"⚠️  Could not load tokenizer: {e}")
    print("   Make sure model weights are downloaded from Kaggle.\n")
    TOKENIZER = None

MODEL_HI = load_model(HI_MODEL_PATH, "EN→Hindi")
MODEL_TE = load_model(TE_MODEL_PATH, "EN→Telugu")

MODELS_LOADED = MODEL_HI is not None or MODEL_TE is not None

if not MODELS_LOADED:
    print("⚠️  No models loaded. Server will run in DEMO MODE.")
    print("   Translations will be placeholder text.")
    print("   See COMPLETE_PROJECT_GUIDE.md for how to download model weights.\n")

LANG_CONFIG = {
    "hi": ("en_XX", "hi_IN", MODEL_HI, "Hindi"),
    "te": ("en_XX", "te_IN", MODEL_TE, "Telugu"),
}

# ── Routes ─────────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the main web UI"""
    return send_from_directory(".", "index.html")

@app.route("/health")
def health():
    """Health check — used by the UI to detect server status"""
    return jsonify({
        "status"       : "ok",
        "device"       : DEVICE,
        "models_loaded": MODELS_LOADED,
        "hi_model"     : MODEL_HI is not None,
        "te_model"     : MODEL_TE is not None,
    })

@app.route("/translate", methods=["POST"])
def translate():
    """Main translation endpoint"""
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Invalid JSON body"}), 400

    text = data.get("text", "").strip()
    lang = data.get("lang", "hi")

    if not text:
        return jsonify({"error": "No text provided"}), 400

    if len(text) > 512:
        return jsonify({"error": "Text too long (max 512 chars)"}), 400

    if lang not in LANG_CONFIG:
        return jsonify({"error": f"Unsupported language: {lang}"}), 400

    src_lang, tgt_lang, model, lang_name = LANG_CONFIG[lang]

    # ── Demo mode (no model loaded) ──
    if model is None or TOKENIZER is None:
        time.sleep(0.3)
        return jsonify({
            "translation" : f"[{lang_name} translation — model not loaded. See COMPLETE_PROJECT_GUIDE.md]",
            "latency_ms"  : 0,
            "source_lang" : "English",
            "target_lang" : lang_name,
            "demo_mode"   : True,
        })

    # ── Real translation ──
    try:
        TOKENIZER.src_lang = src_lang
        inputs = TOKENIZER(
            text,
            return_tensors="pt",
            max_length=128,
            truncation=True,
            padding=True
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
            "translation" : translation,
            "latency_ms"  : latency_ms,
            "source_lang" : "English",
            "target_lang" : lang_name,
            "demo_mode"   : False,
        })

    except Exception as e:
        print(f"Translation error: {e}")
        return jsonify({"error": f"Translation failed: {str(e)}"}), 500


# ── Entry point ────────────────────────────────────────────
if __name__ == "__main__":
    print(f"🚀 Server starting at http://localhost:5000\n")
    print(f"   Ctrl+C to stop\n")
    app.run(
        debug=False,
        host="0.0.0.0",
        port=5000,
        threaded=True
    )
