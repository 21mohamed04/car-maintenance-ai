"""
train_bert_nlp_model.py
========================
Fine-tune CAMeL-BERT على داتا مشاكل السيارات بالعربي المصري

⚡ شغّل على Google Colab (GPU مجاني):
   Runtime → Change runtime type → T4 GPU
   وقت التدريب: ~25 دقيقة
   Accuracy المتوقعة: 92-96%

الخطوات:
   1. ارفع الملف ده + car_problems_dataset_v6.csv على Colab
   2. شغّل كل الخلايا
   3. حمّل models/nlp/problem_analyzer_bert/ على Railway
"""

# ══════════════════════════════════════════════════════
# 0. INSTALL (Colab فقط)
# ══════════════════════════════════════════════════════
# !pip install transformers==4.40.0 datasets accelerate -q

import os, re, pickle, json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    DataCollatorWithPadding,
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.utils.class_weight import compute_class_weight

# ══════════════════════════════════════════════════════
# 1. CONFIG
# ══════════════════════════════════════════════════════
MODEL_NAME   = "aubmindlab/bert-base-arabertv02"
OUTPUT_DIR   = "models/nlp/problem_analyzer_bert"
CSV_PATH = "car_problems_dataset_v8.csv"
MAX_LEN      = 64          # جملنا max 65 حرف
BATCH_SIZE   = 32
EPOCHS       = 5           # early stopping هيوقفه لو الـ val بطّلت تتحسن
LR           = 3e-5
SEED         = 42
WARMUP_RATIO = 0.1

torch.manual_seed(SEED)
np.random.seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

# ══════════════════════════════════════════════════════
# 2. SERVICES MAP (نفس القديم — لازم يتطابق مع الـ DB)
# ══════════════════════════════════════════════════════
SERVICES_MAP = {
    "oil_change":          {"id": 1,  "name": "تغيير زيت المحرك"},
    "oil_leak":            {"id": 2,  "name": "إصلاح تسريب الزيت"},
    "brakes":              {"id": 3,  "name": "إصلاح الفرامل"},
    "tires":               {"id": 4,  "name": "تغيير إطارات"},
    "alignment_balancing": {"id": 5,  "name": "ضبط الزوايا والتوازن"},
    "suspension":          {"id": 6,  "name": "إصلاح نظام التعليق"},
    "steering":            {"id": 7,  "name": "إصلاح نظام التوجيه"},
    "transmission":        {"id": 8,  "name": "إصلاح ناقل الحركة"},
    "ac":                  {"id": 9,  "name": "فحص وإصلاح المكيف"},
    "cooling":             {"id": 10, "name": "إصلاح نظام التبريد"},
    "engine":              {"id": 11, "name": "فحص المحرك الإلكتروني"},
    "exhaust":             {"id": 12, "name": "إصلاح نظام العادم"},
    "starting":            {"id": 13, "name": "إصلاح مشاكل التشغيل"},
    "electrical":          {"id": 14, "name": "إصلاح الكهرباء"},
    "battery":             {"id": 15, "name": "إصلاح البطارية"},
    "cleaning":            {"id": 16, "name": "تنظيف وتلميع السيارة"},
    "unknown":             {"id": 17, "name": "غير ذلك"},
}
CONFIDENCE_THRESHOLD = 0.55   # BERT بيطلع أرقام مضغوطة — threshold أقل من TF-IDF

# ══════════════════════════════════════════════════════
# 3. PREPROCESSING
# ══════════════════════════════════════════════════════
def normalize(text: str) -> str:
    for a, b in [('ة','ه'),('ى','ي'),('أ','ا'),('إ','ا'),('آ','ا'),('ئ','ي'),('ؤ','و')]:
        text = text.replace(a, b)
    return text

def preprocess(text: str) -> str:
    text = normalize(str(text).lower().strip())
    text = re.sub(r'[،,؟?!.]', ' ', text)
    return re.sub(r'\s+', ' ', text)

# ══════════════════════════════════════════════════════
# 4. LOAD & PREPARE DATA
# ══════════════════════════════════════════════════════
df = pd.read_csv(CSV_PATH)
print(f"✅ Loaded {len(df)} records")
print(df['category'].value_counts())

df['clean'] = df['description'].apply(preprocess)

# Label encoding
LABEL_LIST = sorted(df['category'].unique().tolist())
label2id   = {l: i for i, l in enumerate(LABEL_LIST)}
id2label   = {i: l for l, i in label2id.items()}
df['label'] = df['category'].map(label2id)

print(f"\nLabels ({len(LABEL_LIST)}): {LABEL_LIST}")

# Stratified split
X_train, X_val, y_train, y_val = train_test_split(
    df['clean'].values, df['label'].values,
    test_size=0.15, random_state=SEED, stratify=df['label'].values
)
print(f"Train: {len(X_train)} | Val: {len(X_val)}")

# Class weights (للـ imbalance — engine 2772 vs unknown 87)
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train),
    y=y_train
)
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(device)
print(f"Class weights range: {class_weights.min():.2f} - {class_weights.max():.2f}")

# ══════════════════════════════════════════════════════
# 5. TOKENIZER & DATASET
# ══════════════════════════════════════════════════════
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

class CarProblemDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding=True,
            max_length=max_len,
            return_tensors="pt"
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            'input_ids':      self.encodings['input_ids'][idx],
            'attention_mask': self.encodings['attention_mask'][idx],
            'labels':         self.labels[idx]
        }

train_dataset = CarProblemDataset(X_train, y_train, tokenizer, MAX_LEN)
val_dataset   = CarProblemDataset(X_val,   y_val,   tokenizer, MAX_LEN)

# ══════════════════════════════════════════════════════
# 6. MODEL + WEIGHTED LOSS TRAINER
# ══════════════════════════════════════════════════════
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(LABEL_LIST),
    id2label=id2label,
    label2id=label2id,
    ignore_mismatched_sizes=True,
    hidden_dropout_prob=0.2,        # ← أضف الاتنين دول
    attention_probs_dropout_prob=0.2,
)
model.to(device)
print(f"✅ Model loaded: {MODEL_NAME}")
print(f"   Params: {sum(p.numel() for p in model.parameters()):,}")


class WeightedTrainer(Trainer):
    """Trainer بيحسب الـ loss بـ class weights علشان الـ imbalance"""
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits  = outputs.logits
        loss = torch.nn.functional.cross_entropy(
            logits, labels, weight=class_weights_tensor
        )
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, preds)}


# ══════════════════════════════════════════════════════
# 7. TRAINING ARGS
# ══════════════════════════════════════════════════════
os.makedirs(OUTPUT_DIR, exist_ok=True)

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=64,
    learning_rate=LR,
    warmup_ratio=WARMUP_RATIO,
    weight_decay=0.1,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    greater_is_better=True,
    logging_steps=50,
    fp16=torch.cuda.is_available(),   # استخدم fp16 لو في GPU
    seed=SEED,
    report_to="none",
)

trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
)

# ══════════════════════════════════════════════════════
# 8. TRAIN
# ══════════════════════════════════════════════════════
print("\n🚀 Training started...")
trainer.train()

# ══════════════════════════════════════════════════════
# 9. EVALUATE
# ══════════════════════════════════════════════════════
print("\n📊 Final Evaluation:")
preds_output = trainer.predict(val_dataset)
y_pred = np.argmax(preds_output.predictions, axis=-1)
y_true = y_val

acc = accuracy_score(y_true, y_pred)
print(f"✅ Accuracy: {acc:.2%}")
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=LABEL_LIST))

# ── مقارنة بالموديل القديم ────────────────────────────
print("\n" + "="*60)
print("COMPARISON: BERT vs Old TF-IDF")
print("="*60)
hard_cases = [
    ("الفرامل مش شغالة كويس",       "brakes"),
    ("الفرامل مش شغالة خالص",       "brakes"),
    ("العربية مش بتوقف كويس",       "brakes"),
    ("في صوت لما بضغط الفرامل",    "brakes"),
    ("الموتور بيسخن شوية",          "cooling"),
    ("الموتور بيسخن جداً",          "cooling"),
    ("الكاوتش اتهري",               "tires"),
    ("الإطار اتضغط",                "tires"),
    ("الدركسيون تقيل نوعاً ما",     "steering"),
    ("فيه صعوبة في الدوران",        "steering"),
    ("العربية مش بتدور من أول مرة", "starting"),
    ("صعوبة في تشغيل العربية",      "starting"),
]

model.eval()
correct = 0
print(f"\n{'النص':<40} {'الفئة الصح':<20} {'تنبؤ BERT':<20} {'✓'}")
print("-"*85)
for text, true_cat in hard_cases:
    enc = tokenizer(preprocess(text), return_tensors="pt",
                    truncation=True, max_length=MAX_LEN).to(device)
    with torch.no_grad():
        logits = model(**enc).logits
    proba = torch.softmax(logits, dim=-1)[0]
    pred_id  = proba.argmax().item()
    pred_cat = id2label[pred_id]
    conf     = proba[pred_id].item()
    ok       = "✅" if pred_cat == true_cat else "❌"
    if pred_cat == true_cat: correct += 1
    print(f"{text:<40} {true_cat:<20} {pred_cat}({conf:.0%}) {ok}")

print(f"\nHard cases: {correct}/{len(hard_cases)} ✅")
print("="*60)

# ══════════════════════════════════════════════════════
# 10. SAVE
# ══════════════════════════════════════════════════════
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

# Metadata للـ inference code
meta = {
    "model_type":            "camelbert-mix-did-finetuned",
    "version":               "7.0",
    "accuracy":              round(acc, 4),
    "confidence_threshold":  CONFIDENCE_THRESHOLD,
    "label_list":            LABEL_LIST,
    "label2id":              label2id,
    "id2label":              {str(k): v for k, v in id2label.items()},
    "services":              SERVICES_MAP,
    "max_len":               MAX_LEN,
    "base_model":            MODEL_NAME,
}
with open(f"{OUTPUT_DIR}/meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

print(f"\n✅ Model saved to: {OUTPUT_DIR}/")
print("   Files: config.json, model.safetensors, tokenizer*, meta.json")
print("\n📦 لرفعه على Railway:")
print(f"   zip -r problem_analyzer_bert.zip {OUTPUT_DIR}/")
print("   ارفع الـ zip وفك ضغطه في نفس المسار على Railway")
print("\n   أو استخدم Railway CLI:")
print("   railway run --service <service-name>")
