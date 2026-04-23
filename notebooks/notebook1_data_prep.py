# ============================================================
#  NOTEBOOK 1 — DATA PREPARATION
#  Project : Real-Time Machine Translation for Emergency Response
#  Author  : Your Name
#  Run on  : Kaggle GPU (Tesla P100 / T4)
# ============================================================

# ── CELL 1 : GPU Check ──────────────────────────────────────
import torch
print("GPU available:", torch.cuda.is_available())
print("GPU name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")
print("PyTorch version:", torch.__version__)


# ── CELL 2 : Install Libraries ──────────────────────────────
# Run this cell first, then restart kernel if needed
import subprocess
subprocess.run(["pip", "install", "-q",
    "transformers==4.40.0",
    "datasets==2.19.0",
    "sentencepiece==0.2.0",
    "sacrebleu==2.4.0",
    "sentence-transformers==2.7.0",
    "tqdm"
])
print("✅ All libraries installed!")


# ── CELL 3 : Imports & Directory Setup ──────────────────────
import os, json, random
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['figure.dpi'] = 120

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

BASE_DIR = Path("/kaggle/working/emergency_mt")
dirs = {
    "raw"     : BASE_DIR / "data/raw",
    "filtered": BASE_DIR / "data/filtered",
    "final"   : BASE_DIR / "data/final",
    "models"  : BASE_DIR / "models",
    "logs"    : BASE_DIR / "logs",
    "outputs" : BASE_DIR / "outputs",
}
for name, path in dirs.items():
    path.mkdir(parents=True, exist_ok=True)
    print(f"✅ Created → {path}")

print("\n📁 Project directory structure ready!")


# ── CELL 4 : Load EN-HI OPUS Corpus ─────────────────────────
print("📥 Loading EN-HI dataset from OPUS...")
en_hi_dataset = load_dataset("opus100", "en-hi", trust_remote_code=True)
print("✅ EN-HI Dataset loaded!")
print(f"Train: {len(en_hi_dataset['train']):,} | Val: {len(en_hi_dataset['validation']):,} | Test: {len(en_hi_dataset['test']):,}")

for i in range(3):
    s = en_hi_dataset['train'][i]['translation']
    print(f"\n[{i+1}] EN: {s['en']}\n     HI: {s['hi']}")


# ── CELL 5 : Load EN-TE OPUS Corpus ─────────────────────────
print("📥 Loading EN-TE dataset from OPUS...")
en_te_dataset = load_dataset("opus100", "en-te", trust_remote_code=True)
print("✅ EN-TE Dataset loaded!")
print(f"Train: {len(en_te_dataset['train']):,} | Val: {len(en_te_dataset['validation']):,} | Test: {len(en_te_dataset['test']):,}")

for i in range(3):
    s = en_te_dataset['train'][i]['translation']
    print(f"\n[{i+1}] EN: {s['en']}\n     TE: {s['te']}")


# ── CELL 6 : Emergency Domain Sentences ─────────────────────
emergency_data = {
    "en_hi": [
        # Fire
        {"en": "There is a fire in the building, evacuate immediately.",        "hi": "इमारत में आग लगी है, तुरंत बाहर निकलें।"},
        {"en": "Call the fire brigade immediately.",                             "hi": "तुरंत दमकल विभाग को बुलाएं।"},
        {"en": "Do not use the elevator during a fire emergency.",               "hi": "आग की आपात स्थिति में लिफ्ट का उपयोग न करें।"},
        {"en": "The fire is spreading to the upper floors.",                     "hi": "आग ऊपरी मंजिलों तक फैल रही है।"},
        {"en": "Break the glass to activate the fire alarm.",                   "hi": "फायर अलार्म चालू करने के लिए शीशा तोड़ें।"},
        # Flood
        {"en": "Flash flood warning has been issued for this area.",            "hi": "इस क्षेत्र के लिए अचानक बाढ़ की चेतावनी जारी की गई है।"},
        {"en": "Move to higher ground immediately.",                            "hi": "तुरंत ऊंची जगह पर चले जाएं।"},
        {"en": "Do not attempt to cross flooded roads.",                        "hi": "बाढ़ग्रस्त सड़कों को पार करने की कोशिश न करें।"},
        {"en": "The river has breached its banks.",                             "hi": "नदी अपने किनारों से बाहर निकल गई है।"},
        {"en": "Rescue boats are on the way to your location.",                 "hi": "बचाव नावें आपके स्थान पर आ रही हैं।"},
        # Earthquake
        {"en": "Drop, cover and hold on during the earthquake.",                "hi": "भूकंप के दौरान झुकें, ढकें और पकड़े रहें।"},
        {"en": "Move away from windows and heavy furniture.",                   "hi": "खिड़कियों और भारी फर्नीचर से दूर हो जाएं।"},
        {"en": "Aftershocks may follow, stay alert.",                          "hi": "आफ्टरशॉक आ सकते हैं, सतर्क रहें।"},
        {"en": "Check for gas leaks after the earthquake.",                     "hi": "भूकंप के बाद गैस रिसाव की जांच करें।"},
        {"en": "Do not enter damaged buildings.",                               "hi": "क्षतिग्रस्त इमारतों में प्रवेश न करें।"},
        # Medical
        {"en": "The patient is unconscious and not breathing.",                 "hi": "मरीज बेहोश है और सांस नहीं ले रहा।"},
        {"en": "Perform CPR immediately.",                                      "hi": "तुरंत सीपीआर करें।"},
        {"en": "There has been a serious road accident, send ambulance.",       "hi": "एक गंभीर सड़क दुर्घटना हुई है, एम्बुलेंस भेजें।"},
        {"en": "The victim is bleeding heavily from the wound.",                "hi": "पीड़ित के घाव से बहुत खून बह रहा है।"},
        {"en": "Apply pressure to the wound to stop the bleeding.",            "hi": "खून बहना बंद करने के लिए घाव पर दबाव डालें।"},
        {"en": "The child has swallowed a poisonous substance.",               "hi": "बच्चे ने जहरीला पदार्थ निगल लिया है।"},
        {"en": "Rush the patient to the nearest hospital.",                    "hi": "मरीज को तुरंत निकटतम अस्पताल ले जाएं।"},
        # Evacuation
        {"en": "Mandatory evacuation order has been issued.",                  "hi": "अनिवार्य निकासी आदेश जारी किया गया है।"},
        {"en": "Proceed to the nearest evacuation shelter.",                   "hi": "निकटतम निकासी आश्रय की ओर बढ़ें।"},
        {"en": "Take only essential items when evacuating.",                   "hi": "निकासी के समय केवल जरूरी सामान लें।"},
        {"en": "Emergency shelters are open at the community center.",         "hi": "सामुदायिक केंद्र में आपातकालीन आश्रय खुले हैं।"},
        {"en": "Do not return home until authorities give the all clear.",     "hi": "जब तक अधिकारी अनुमति न दें, घर वापस न जाएं।"},
        # Police
        {"en": "Armed robbery in progress, stay indoors.",                    "hi": "सशस्त्र डकैती हो रही है, घर के अंदर रहें।"},
        {"en": "Suspicious package found, area has been cordoned off.",       "hi": "संदिग्ध पैकेज मिला, क्षेत्र को घेर लिया गया है।"},
        {"en": "Please cooperate with the security personnel.",               "hi": "कृपया सुरक्षा कर्मियों के साथ सहयोग करें।"},
        # General
        {"en": "I need help, this is an emergency.",                          "hi": "मुझे मदद चाहिए, यह एक आपात स्थिति है।"},
        {"en": "Please send help immediately to this location.",              "hi": "कृपया तुरंत इस स्थान पर मदद भेजें।"},
        {"en": "Multiple people are trapped under the debris.",               "hi": "कई लोग मलबे के नीचे फंसे हैं।"},
        {"en": "We are running out of food and water.",                       "hi": "हमारे पास खाना और पानी खत्म हो रहा है।"},
        {"en": "A woman is in labor and needs immediate medical help.",       "hi": "एक महिला प्रसव पीड़ा में है और उसे तुरंत चिकित्सा सहायता चाहिए।"},
    ],
    "en_te": [
        # Fire
        {"en": "There is a fire in the building, evacuate immediately.",        "te": "భవనంలో అగ్ని ప్రమాదం జరిగింది, వెంటనే బయటకు వెళ్ళండి."},
        {"en": "Call the fire brigade immediately.",                             "te": "వెంటనే అగ్నిమాపక దళాన్ని పిలవండి."},
        {"en": "Do not use the elevator during a fire emergency.",               "te": "అగ్ని అత్యవసర పరిస్థితిలో లిఫ్ట్ ఉపయోగించవద్దు."},
        {"en": "The fire is spreading to the upper floors.",                     "te": "అగ్ని పై అంతస్తులకు వ్యాపిస్తోంది."},
        {"en": "Break the glass to activate the fire alarm.",                   "te": "ఫైర్ అలారం మోగించడానికి గాజు పగలగొట్టండి."},
        # Flood
        {"en": "Flash flood warning has been issued for this area.",            "te": "ఈ ప్రాంతానికి హఠాత్తు వరద హెచ్చరిక జారీ చేయబడింది."},
        {"en": "Move to higher ground immediately.",                            "te": "వెంటనే ఎత్తైన ప్రదేశానికి వెళ్ళండి."},
        {"en": "Do not attempt to cross flooded roads.",                        "te": "వరద నీటిలో మునిగిన రోడ్లను దాటడానికి ప్రయత్నించవద్దు."},
        {"en": "The river has breached its banks.",                             "te": "నది తన గట్లను దాటింది."},
        {"en": "Rescue boats are on the way to your location.",                 "te": "మీ స్థానానికి రెస్క్యూ బోట్లు వస్తున్నాయి."},
        # Earthquake
        {"en": "Drop, cover and hold on during the earthquake.",                "te": "భూకంపం సమయంలో కింద పడండి, కప్పుకోండి మరియు పట్టుకోండి."},
        {"en": "Move away from windows and heavy furniture.",                   "te": "కిటికీలు మరియు భారీ ఫర్నిచర్ నుండి దూరంగా వెళ్ళండి."},
        {"en": "Aftershocks may follow, stay alert.",                          "te": "మరిన్ని భూకంప తరంగాలు రావచ్చు, అప్రమత్తంగా ఉండండి."},
        {"en": "Check for gas leaks after the earthquake.",                     "te": "భూకంపం తర్వాత గ్యాస్ లీకేజీని తనిఖీ చేయండి."},
        {"en": "Do not enter damaged buildings.",                               "te": "దెబ్బతిన్న భవనాలలోకి ప్రవేశించవద్దు."},
        # Medical
        {"en": "The patient is unconscious and not breathing.",                 "te": "రోగి స్పృహ కోల్పోయి శ్వాస తీసుకోవడం లేదు."},
        {"en": "Perform CPR immediately.",                                      "te": "వెంటనే సీపీఆర్ చేయండి."},
        {"en": "There has been a serious road accident, send ambulance.",       "te": "తీవ్రమైన రోడ్డు ప్రమాదం జరిగింది, యాంబులెన్స్ పంపండి."},
        {"en": "The victim is bleeding heavily from the wound.",                "te": "గాయం నుండి బాధితుడికి విపరీతంగా రక్తస్రావం అవుతోంది."},
        {"en": "Apply pressure to the wound to stop the bleeding.",            "te": "రక్తస్రావాన్ని ఆపడానికి గాయంపై ఒత్తిడి వేయండి."},
        {"en": "The child has swallowed a poisonous substance.",               "te": "పిల్లవాడు విషపూరిత పదార్థాన్ని మింగాడు."},
        {"en": "Rush the patient to the nearest hospital.",                    "te": "రోగిని వెంటనే సమీపంలోని ఆసుపత్రికి తీసుకెళ్ళండి."},
        # Evacuation
        {"en": "Mandatory evacuation order has been issued.",                  "te": "తప్పనిసరి తరలింపు ఆదేశం జారీ చేయబడింది."},
        {"en": "Proceed to the nearest evacuation shelter.",                   "te": "సమీపంలోని తరలింపు శిబిరానికి వెళ్ళండి."},
        {"en": "Take only essential items when evacuating.",                   "te": "తరలింపు సమయంలో అవసరమైన వస్తువులు మాత్రమే తీసుకెళ్ళండి."},
        {"en": "Emergency shelters are open at the community center.",         "te": "కమ్యూనిటీ సెంటర్లో అత్యవసర శిబిరాలు తెరవబడ్డాయి."},
        {"en": "Do not return home until authorities give the all clear.",     "te": "అధికారులు అనుమతి ఇచ్చే వరకు ఇంటికి తిరిగి వెళ్ళవద్దు."},
        # Police
        {"en": "Armed robbery in progress, stay indoors.",                    "te": "సాయుధ దోపిడీ జరుగుతోంది, లోపలే ఉండండి."},
        {"en": "Suspicious package found, area has been cordoned off.",       "te": "అనుమానాస్పద పొట్లం కనుగొనబడింది, ప్రాంతాన్ని చుట్టుముట్టారు."},
        {"en": "Please cooperate with the security personnel.",               "te": "దయచేసి భద్రతా సిబ్బందితో సహకరించండి."},
        # General
        {"en": "I need help, this is an emergency.",                          "te": "నాకు సహాయం కావాలి, ఇది అత్యవసర పరిస్థితి."},
        {"en": "Please send help immediately to this location.",              "te": "దయచేసి వెంటనే ఈ స్థానానికి సహాయం పంపండి."},
        {"en": "Multiple people are trapped under the debris.",               "te": "అనేక మంది వ్యక్తులు శిథిలాల కింద చిక్కుకుపోయారు."},
        {"en": "We are running out of food and water.",                       "te": "మాకు ఆహారం మరియు నీరు అయిపోతున్నాయి."},
        {"en": "A woman is in labor and needs immediate medical help.",       "te": "ఒక మహిళకు ప్రసవ వేదన కలుగుతోంది మరియు ఆమెకు తక్షణ వైద్య సహాయం అవసరం."},
    ]
}

df_emergency_hi = pd.DataFrame(emergency_data["en_hi"])
df_emergency_te = pd.DataFrame(emergency_data["en_te"])
df_emergency_hi.to_csv(dirs["raw"] / "emergency_en_hi.csv", index=False)
df_emergency_te.to_csv(dirs["raw"] / "emergency_en_te.csv", index=False)
print(f"✅ Emergency EN-HI: {len(df_emergency_hi)} | EN-TE: {len(df_emergency_te)}")


# ── CELL 7 : Combine OPUS + Emergency Data ───────────────────
OPUS_HI_SAMPLES = 50000
OPUS_TE_SAMPLES = len(en_te_dataset['train'])
EMERGENCY_REPEAT = 5

random.seed(SEED)
hi_indices = random.sample(range(len(en_hi_dataset['train'])), OPUS_HI_SAMPLES)

en_hi_opus = pd.DataFrame([
    {"en": en_hi_dataset['train'][i]['translation']['en'],
     "hi": en_hi_dataset['train'][i]['translation']['hi']}
    for i in tqdm(hi_indices, desc="EN-HI OPUS")
])

en_te_opus = pd.DataFrame([
    {"en": en_te_dataset['train'][i]['translation']['en'],
     "te": en_te_dataset['train'][i]['translation']['te']}
    for i in tqdm(range(OPUS_TE_SAMPLES), desc="EN-TE OPUS")
])

df_hi_combined = pd.concat([
    en_hi_opus,
    pd.concat([df_emergency_hi] * EMERGENCY_REPEAT, ignore_index=True)
], ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)

df_te_combined = pd.concat([
    en_te_opus,
    pd.concat([df_emergency_te] * EMERGENCY_REPEAT, ignore_index=True)
], ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)

df_hi_combined.to_csv(dirs["raw"] / "combined_en_hi.csv", index=False)
df_te_combined.to_csv(dirs["raw"] / "combined_en_te.csv", index=False)
print(f"✅ EN-HI combined: {len(df_hi_combined):,} | EN-TE combined: {len(df_te_combined):,}")


# ── CELL 8 : Basic Cleaning ──────────────────────────────────
def clean_dataframe(df, src_col, tgt_col):
    original = len(df)
    # Drop nulls
    df = df.dropna(subset=[src_col, tgt_col])
    # Drop duplicates
    df = df.drop_duplicates(subset=[src_col])
    # Remove very short sentences (< 3 words)
    df = df[df[src_col].str.split().str.len() >= 3]
    df = df[df[tgt_col].str.split().str.len() >= 2]
    # Remove very long sentences (> 100 words)
    df = df[df[src_col].str.split().str.len() <= 100]
    df = df[df[tgt_col].str.split().str.len() <= 100]
    # Strip whitespace
    df[src_col] = df[src_col].str.strip()
    df[tgt_col] = df[tgt_col].str.strip()
    df = df.reset_index(drop=True)
    print(f"  Before: {original:,} → After: {len(df):,} (removed {original - len(df):,})")
    return df

print("🧹 Cleaning EN-HI...")
df_hi_clean = clean_dataframe(df_hi_combined, "en", "hi")

print("🧹 Cleaning EN-TE...")
df_te_clean = clean_dataframe(df_te_combined, "en", "te")

df_hi_clean.to_csv(dirs["filtered"] / "clean_en_hi.csv", index=False)
df_te_clean.to_csv(dirs["filtered"] / "clean_en_te.csv", index=False)
print("✅ Cleaned datasets saved!")


# ── CELL 9 : LaBSE Quality Filtering ────────────────────────
# Use multilingual sentence embeddings to remove bad translations
# Keep only pairs with cosine similarity >= 0.75

print("📥 Loading LaBSE model...")
labse_model = SentenceTransformer('sentence-transformers/LaBSE')
print("✅ LaBSE loaded!")

def labse_filter(df, src_col, tgt_col, threshold=0.75, batch_size=512):
    print(f"  Running LaBSE on {len(df):,} pairs (batch_size={batch_size})...")
    src_texts = df[src_col].tolist()
    tgt_texts = df[tgt_col].tolist()

    src_embs = labse_model.encode(src_texts, batch_size=batch_size,
                                   show_progress_bar=True, convert_to_numpy=True)
    tgt_embs = labse_model.encode(tgt_texts, batch_size=batch_size,
                                   show_progress_bar=True, convert_to_numpy=True)

    scores = (src_embs * tgt_embs).sum(axis=1) / (
        np.linalg.norm(src_embs, axis=1) * np.linalg.norm(tgt_embs, axis=1) + 1e-9
    )
    df = df.copy()
    df['labse_score'] = scores
    before = len(df)
    df = df[df['labse_score'] >= threshold].reset_index(drop=True)
    print(f"  Before: {before:,} → After: {len(df):,} (removed {before - len(df):,} low-quality pairs)")
    return df

print("\n🔍 LaBSE filtering EN-HI (this takes ~5 mins)...")
df_hi_filtered = labse_filter(df_hi_clean, "en", "hi")

print("\n🔍 LaBSE filtering EN-TE (this takes ~3 mins)...")
df_te_filtered = labse_filter(df_te_clean, "en", "te")

df_hi_filtered.to_csv(dirs["filtered"] / "labse_en_hi.csv", index=False)
df_te_filtered.to_csv(dirs["filtered"] / "labse_en_te.csv", index=False)
print("✅ LaBSE filtered datasets saved!")


# ── CELL 10 : Train / Val / Test Split ──────────────────────
from sklearn.model_selection import train_test_split

def split_and_save(df, lang_col, lang_code, base_dir):
    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=SEED)
    val_df, test_df   = train_test_split(temp_df, test_size=0.5, random_state=SEED)

    train_df.to_csv(base_dir / f"train_en_{lang_code}.csv", index=False)
    val_df.to_csv(  base_dir / f"val_en_{lang_code}.csv",   index=False)
    test_df.to_csv( base_dir / f"test_en_{lang_code}.csv",  index=False)

    print(f"  EN-{lang_code.upper()} → Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")
    return train_df, val_df, test_df

print("✂️  Splitting datasets 80/10/10 ...")
hi_train, hi_val, hi_test = split_and_save(df_hi_filtered, "hi", "hi", dirs["final"])
te_train, te_val, te_test = split_and_save(df_te_filtered, "te", "te", dirs["final"])
print("✅ Final splits saved!")


# ── CELL 11 : EDA — Exploratory Data Analysis ────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Dataset EDA — Emergency MT Project", fontsize=15, fontweight='bold')

# EN-HI sentence length distribution
axes[0,0].hist(hi_train['en'].str.split().str.len(), bins=40, color='steelblue', alpha=0.8)
axes[0,0].set_title("EN-HI: English Sentence Length")
axes[0,0].set_xlabel("Word Count"); axes[0,0].set_ylabel("Frequency")

axes[0,1].hist(hi_train['hi'].str.split().str.len(), bins=40, color='tomato', alpha=0.8)
axes[0,1].set_title("EN-HI: Hindi Sentence Length")
axes[0,1].set_xlabel("Word Count"); axes[0,1].set_ylabel("Frequency")

# EN-TE sentence length distribution
axes[1,0].hist(te_train['en'].str.split().str.len(), bins=40, color='steelblue', alpha=0.8)
axes[1,0].set_title("EN-TE: English Sentence Length")
axes[1,0].set_xlabel("Word Count"); axes[1,0].set_ylabel("Frequency")

axes[1,1].hist(te_train['te'].str.split().str.len(), bins=40, color='seagreen', alpha=0.8)
axes[1,1].set_title("EN-TE: Telugu Sentence Length")
axes[1,1].set_xlabel("Word Count"); axes[1,1].set_ylabel("Frequency")

plt.tight_layout()
plt.savefig(dirs["outputs"] / "eda_sentence_lengths.png", bbox_inches='tight')
plt.show()

# LaBSE score distribution
fig2, axes2 = plt.subplots(1, 2, figsize=(12, 4))
fig2.suptitle("LaBSE Quality Score Distribution", fontsize=13, fontweight='bold')
axes2[0].hist(df_hi_filtered['labse_score'], bins=40, color='steelblue', alpha=0.8)
axes2[0].set_title("EN-HI LaBSE Scores"); axes2[0].set_xlabel("Cosine Similarity")
axes2[1].hist(df_te_filtered['labse_score'], bins=40, color='seagreen', alpha=0.8)
axes2[1].set_title("EN-TE LaBSE Scores"); axes2[1].set_xlabel("Cosine Similarity")
plt.tight_layout()
plt.savefig(dirs["outputs"] / "eda_labse_scores.png", bbox_inches='tight')
plt.show()

# Dataset summary
print("\n" + "="*50)
print("📊 FINAL DATASET SUMMARY")
print("="*50)
print(f"EN-HI  Train : {len(hi_train):,}")
print(f"EN-HI  Val   : {len(hi_val):,}")
print(f"EN-HI  Test  : {len(hi_test):,}")
print(f"EN-TE  Train : {len(te_train):,}")
print(f"EN-TE  Val   : {len(te_val):,}")
print(f"EN-TE  Test  : {len(te_test):,}")
print("="*50)
print("✅ Notebook 1 Complete! Commit this notebook now.")
print(f"📁 All files saved under: {BASE_DIR}")
