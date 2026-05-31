"""
train_classifier.py
────────────────────────────────────────────────────────────────────────────
Fine-tunes distilbert-base-uncased to classify resume bullet points as
quantified (1) or not quantified (0).

Deliberately avoids the HuggingFace `datasets` library to bypass the
NumPy 2.0 / pyarrow incompatibility on Windows.

Usage:
    python train_classifier.py

Output:
    ../quantification_model/
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)

# ── Config ────────────────────────────────────────────────────────────────────
# Resolve paths relative to this script file so the script works when called
# from any working directory (e.g. `python train/train_classifier.py` from root).
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(_SCRIPT_DIR, "bullets_clean.csv")
MODEL_NAME = "distilbert-base-uncased"
OUTPUT_DIR = os.path.join(_SCRIPT_DIR, "..", "quantification_model")
MAX_LENGTH = 128
EPOCHS     = 5
BATCH_SIZE = 16
LR         = 2e-5
SEED       = 42

torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

# ── Load data ─────────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH).dropna(subset=["text", "label"])
df["label"] = df["label"].astype(int)

print(f"Dataset: {len(df)} rows")
print(f"Class distribution:\n{df['label'].value_counts()}\n")

train_df, val_df = train_test_split(
    df, test_size=0.2, random_state=SEED, stratify=df["label"]
)
print(f"Train: {len(train_df)} | Val: {len(val_df)}")

# ── Class weights ─────────────────────────────────────────────────────────────
class_weights = compute_class_weight(
    "balanced", classes=np.array([0, 1]), y=train_df["label"].values
)
weight_tensor = torch.tensor(class_weights, dtype=torch.float).to(DEVICE)
print(f"Class weights: 0={class_weights[0]:.2f}  1={class_weights[1]:.2f}\n")

# ── Tokeniser ─────────────────────────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# ── PyTorch Dataset — no HuggingFace datasets library needed ─────────────────
class BulletDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(list(labels), dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids":      self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels":         self.labels[idx],
        }

print("Tokenising…")
train_dataset = BulletDataset(train_df["text"], train_df["label"], tokenizer, MAX_LENGTH)
val_dataset   = BulletDataset(val_df["text"],   val_df["label"],   tokenizer, MAX_LENGTH)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False)
print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}\n")

# ── Model ─────────────────────────────────────────────────────────────────────
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label={0: "not_quantified", 1: "quantified"},
    label2id={"not_quantified": 0, "quantified": 1},
)
model.to(DEVICE)

# ── Optimiser & scheduler ─────────────────────────────────────────────────────
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total_steps = len(train_loader) * EPOCHS
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=int(0.1 * total_steps),
    num_training_steps=total_steps,
)
loss_fn = torch.nn.CrossEntropyLoss(weight=weight_tensor)

# ── Training loop ─────────────────────────────────────────────────────────────
best_f1    = 0.0
best_epoch = 0

def evaluate(loader):
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0
    with torch.no_grad():
        for batch in loader:
            input_ids      = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels         = batch["labels"].to(DEVICE)
            outputs        = model(input_ids=input_ids, attention_mask=attention_mask)
            loss           = loss_fn(outputs.logits, labels)
            total_loss    += loss.item()
            preds          = torch.argmax(outputs.logits, dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    avg_loss = total_loss / len(loader)
    report   = classification_report(all_labels, all_preds, output_dict=True, zero_division=0)
    return avg_loss, report, all_preds, all_labels

print("Starting training…\n")
for epoch in range(1, EPOCHS + 1):
    model.train()
    total_train_loss = 0.0

    for step, batch in enumerate(train_loader, 1):
        optimizer.zero_grad()
        input_ids      = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels         = batch["labels"].to(DEVICE)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        loss    = loss_fn(outputs.logits, labels)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total_train_loss += loss.item()

        if step % 10 == 0 or step == len(train_loader):
            print(f"  Epoch {epoch} | Step {step}/{len(train_loader)} | Loss {loss.item():.4f}")

    avg_train_loss = total_train_loss / len(train_loader)
    val_loss, val_report, _, _ = evaluate(val_loader)
    val_f1        = val_report["1"]["f1-score"]
    val_precision = val_report["1"]["precision"]
    val_recall    = val_report["1"]["recall"]
    val_acc       = val_report["accuracy"]

    print(f"\nEpoch {epoch} Summary:")
    print(f"  Train loss : {avg_train_loss:.4f}")
    print(f"  Val loss   : {val_loss:.4f}")
    print(f"  Val acc    : {val_acc:.4f}")
    print(f"  Val F1 (1) : {val_f1:.4f}  |  Precision: {val_precision:.4f}  |  Recall: {val_recall:.4f}")

    if val_f1 > best_f1:
        best_f1    = val_f1
        best_epoch = epoch
        model.save_pretrained(OUTPUT_DIR)
        tokenizer.save_pretrained(OUTPUT_DIR)
        print(f"  ✓ New best model saved (F1={best_f1:.4f})")
    print()

# ── Final evaluation on best checkpoint ──────────────────────────────────────
print(f"\nBest epoch: {best_epoch}  |  Best val F1: {best_f1:.4f}")
print("\nLoading best checkpoint for final evaluation…")
model = AutoModelForSequenceClassification.from_pretrained(OUTPUT_DIR).to(DEVICE)

_, _, all_preds, all_labels = evaluate(val_loader)

print("\nConfusion matrix (rows=actual, cols=predicted):")
cm = confusion_matrix(all_labels, all_preds)
print(f"              pred_0  pred_1")
print(f"  actual_0:   {cm[0][0]:5d}   {cm[0][1]:5d}")
print(f"  actual_1:   {cm[1][0]:5d}   {cm[1][1]:5d}")

print("\nClassification report:")
print(classification_report(
    all_labels, all_preds,
    target_names=["not_quantified", "quantified"],
    zero_division=0,
))

print(f"\nModel saved to: {OUTPUT_DIR}")
print("Files:", [f for f in os.listdir(OUTPUT_DIR) if not f.startswith("checkpoint")])
print("""
Next step:
  The model has been saved to quantification_model/ in the project root.
  analyzer.py will use it automatically as a local fallback if the
  HuggingFace Hub version is unavailable (no internet / offline use).
  To publish: upload the folder contents to your HuggingFace Hub repo.
""")