# ============================================================
#  NOTEBOOK 5 — GRADIO DEMO
#  Project : Real-Time Machine Translation for Emergency Response
#  Purpose : Interactive real-time translation demo
#  Run on  : Kaggle GPU
# ============================================================

# ── CELL 1 : Install Gradio ──────────────────────────────────
import subprocess
subprocess.run(["pip", "install", "-q", "gradio==4.26.0"])
print("✅ Gradio installed!")


# ── CELL 2 : Setup ───────────────────────────────────────────
import torch
import gradio as gr
from pathlib import Path
from transformers import MBartForConditionalGeneration, MBart50TokenizerFast
import time

BASE_DIR  = Path("/kaggle/working/emergency_mt")
MODEL_DIR = BASE_DIR / "models"
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")


# ── CELL 3 : Load Fine-tuned Models ─────────────────────────
print("📥 Loading fine-tuned models...")

TOKENIZER = MBart50TokenizerFast.from_pretrained(
    str(MODEL_DIR / "mbart_en_hi/best_model")
)

MODEL_HI = MBartForConditionalGeneration.from_pretrained(
    str(MODEL_DIR / "mbart_en_hi/best_model")
).to(DEVICE).eval()

MODEL_TE = MBartForConditionalGeneration.from_pretrained(
    str(MODEL_DIR / "mbart_en_te/best_model")
).to(DEVICE).eval()

LANG_CONFIG = {
    "English → Hindi"  : ("en_XX", "hi_IN", MODEL_HI),
    "English → Telugu" : ("en_XX", "te_IN", MODEL_TE),
}

print("✅ Models loaded and ready!")


# ── CELL 4 : Translation Function ───────────────────────────
def translate(text: str, language_pair: str) -> tuple[str, str]:
    """Translate text and return (translation, latency_info)."""
    if not text.strip():
        return "", "Please enter some text."

    src_lang, tgt_lang, model = LANG_CONFIG[language_pair]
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
    info = f"⚡ Translated in {latency_ms}ms | Model: mBART-large-50 (fine-tuned)"

    return translation, info


# ── CELL 5 : Example Sentences ──────────────────────────────
EXAMPLES = [
    ["There is a fire in the building, evacuate immediately.", "English → Hindi"],
    ["The patient is unconscious and not breathing.",          "English → Hindi"],
    ["Flash flood warning has been issued for this area.",     "English → Telugu"],
    ["Multiple people are trapped under the debris.",          "English → Telugu"],
    ["Perform CPR immediately.",                               "English → Hindi"],
    ["Move to higher ground immediately.",                     "English → Telugu"],
    ["Call the fire brigade immediately.",                     "English → Hindi"],
    ["Mandatory evacuation order has been issued.",            "English → Telugu"],
]


# ── CELL 6 : Gradio Interface ────────────────────────────────
CSS = """
.gradio-container { font-family: 'Segoe UI', sans-serif; }
.title-block { text-align: center; margin-bottom: 10px; }
.emergency-note { background: #fff3cd; border-left: 4px solid #ffc107;
                  padding: 10px 15px; border-radius: 4px; font-size: 13px; }
"""

with gr.Blocks(css=CSS, title="Emergency MT Demo") as demo:

    gr.HTML("""
        <div class='title-block'>
            <h1>🚨 Real-Time Machine Translation for Emergency Response</h1>
            <p style='color:#555; font-size:15px;'>
                Fine-tuned mBART-large-50 | English → Hindi & Telugu
            </p>
        </div>
    """)

    gr.HTML("""
        <div class='emergency-note'>
            ⚠️ This system is fine-tuned on emergency domain data including
            fire, flood, earthquake, medical, evacuation, and police scenarios.
            Translation latency is measured per sentence for real-time use.
        </div>
    """)

    with gr.Row():
        with gr.Column(scale=1):
            input_text = gr.Textbox(
                label="🔤 Input Text (English)",
                placeholder="Enter emergency message in English...",
                lines=4,
                max_lines=8
            )
            lang_pair = gr.Dropdown(
                choices=["English → Hindi", "English → Telugu"],
                value="English → Hindi",
                label="🌐 Target Language"
            )
            translate_btn = gr.Button("🔄 Translate", variant="primary", size="lg")
            clear_btn = gr.Button("🗑️ Clear", variant="secondary")

        with gr.Column(scale=1):
            output_text = gr.Textbox(
                label="📝 Translation",
                lines=4,
                max_lines=8,
                interactive=False
            )
            latency_info = gr.Textbox(
                label="⚡ Performance Info",
                interactive=False,
                lines=1
            )

    gr.Examples(
        examples=EXAMPLES,
        inputs=[input_text, lang_pair],
        label="🚨 Emergency Sentence Examples (click to try)"
    )

    gr.HTML("""
        <div style='margin-top:20px; padding:15px; background:#f8f9fa;
                    border-radius:8px; font-size:13px; color:#666;'>
            <b>About this project:</b> This translation system was built as a portfolio
            project demonstrating domain-specific fine-tuning of mBART-large-50 on
            emergency response sentences. Trained on OPUS100 corpus augmented with
            hand-crafted emergency domain sentences for EN↔HI and EN↔TE language pairs.
            Evaluated using BLEU and chrF metrics.
        </div>
    """)

    translate_btn.click(
        fn=translate,
        inputs=[input_text, lang_pair],
        outputs=[output_text, latency_info]
    )

    input_text.submit(
        fn=translate,
        inputs=[input_text, lang_pair],
        outputs=[output_text, latency_info]
    )

    clear_btn.click(
        fn=lambda: ("", "", ""),
        outputs=[input_text, output_text, latency_info]
    )


# ── CELL 7 : Launch ──────────────────────────────────────────
print("🚀 Launching demo...")
print("   The public URL will appear below.")
print("   Share it to show your portfolio!\n")

demo.launch(
    share=True,         # Creates a public gradio.live link
    debug=False,
    show_error=True,
    quiet=False
)
