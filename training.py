"""
TB Detection using DenseNet-121 — Cross-Dataset v5
====================================================
Strategy: Mix BOTH datasets in training with proper balance.
           Hold out 20% of Kaggle (both classes) for final test.

Train (80% of each):
  Mendeley Normal  : 514  (all, keep)
  Mendeley TB      : 514  (undersampled from 2494)
  Kaggle Normal    : 2800 (80% of 3500)
  Kaggle TB        : 560  (80% of 700)

Test (20% of Kaggle only — unseen during training):
  Kaggle Normal    : 700
  Kaggle TB        : 140

This gives the model cross-domain exposure to both classes,
while still testing on held-out Kaggle images it never saw.
"""

import time, random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve
)

# ──────────────────────────────────────────────
# 0.  CONFIG
# ──────────────────────────────────────────────
MENDELEY_DIR = "./Data/Mendeley"
KAGGLE_DIR   = "./Data/Kaggle"

IMG_SIZE    = 160
BATCH_SIZE  = 8
EPOCHS      = 15
LR          = 1e-4
LR_STEP     = 7
LR_GAMMA    = 0.1
NUM_WORKERS = 0
SEED        = 42
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP     = torch.cuda.is_available()

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

CLASS_NAMES = ["Normal", "Tuberculosis"]
N_CLASSES   = 2

print(f"\n{'='*60}")
print(f"  TB Detection v5 — DenseNet-121  |  Device: {DEVICE}")
print(f"{'='*60}\n")

# ──────────────────────────────────────────────
# 1.  TRANSFORMS
# ──────────────────────────────────────────────
train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE + 16, IMG_SIZE + 16)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ──────────────────────────────────────────────
# 2.  DATASET HELPER
# ──────────────────────────────────────────────
class SampleDataset(torch.utils.data.Dataset):
    def __init__(self, samples, transform):
        self.samples   = samples
        self.transform = transform
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label

def get_samples(dataset, label):
    """Return all (path, label) for a given class."""
    return [(p, l) for p, l in dataset.samples if l == label]

# ──────────────────────────────────────────────
# 3.  LOAD & SPLIT
# ──────────────────────────────────────────────
mendeley = datasets.ImageFolder(MENDELEY_DIR)
kaggle   = datasets.ImageFolder(KAGGLE_DIR)

# Get per-class samples
m_normal = get_samples(mendeley, 0)
m_tb     = get_samples(mendeley, 1)
k_normal = get_samples(kaggle,   0)
k_tb     = get_samples(kaggle,   1)

print(f"Raw counts:")
print(f"  Mendeley Normal={len(m_normal)}, TB={len(m_tb)}")
print(f"  Kaggle   Normal={len(k_normal)}, TB={len(k_tb)}\n")

# Shuffle all
for lst in [m_normal, m_tb, k_normal, k_tb]:
    random.shuffle(lst)

# Mendeley: undersample TB to match Normal, use all for train/val
m_tb = m_tb[:len(m_normal)]   # 514 TB

# Kaggle: 80% train, 20% test (held out)
def split80(lst):
    n = int(0.8 * len(lst))
    return lst[:n], lst[n:]

k_normal_train, k_normal_test = split80(k_normal)
k_tb_train,     k_tb_test     = split80(k_tb)

# Mendeley: 80% train, 20% val
m_normal_train, m_normal_val = split80(m_normal)
m_tb_train,     m_tb_val     = split80(m_tb)

# Build final sets
train_samples = m_normal_train + m_tb_train + k_normal_train + k_tb_train
val_samples   = m_normal_val   + m_tb_val
test_samples  = k_normal_test  + k_tb_test

random.shuffle(train_samples)
random.shuffle(val_samples)
random.shuffle(test_samples)

# Print final counts
tr_counts = np.bincount([l for _, l in train_samples])
va_counts = np.bincount([l for _, l in val_samples])
te_counts = np.bincount([l for _, l in test_samples])

print(f"Train → Normal: {tr_counts[0]}, TB: {tr_counts[1]}  (total={len(train_samples)})")
print(f"Val   → Normal: {va_counts[0]}, TB: {va_counts[1]}  (total={len(val_samples)})")
print(f"Test  → Normal: {te_counts[0]}, TB: {te_counts[1]}  (total={len(test_samples)})")
print(f"  ↑ Test set = held-out Kaggle — never seen in training\n")

train_ds = SampleDataset(train_samples, train_tf)
val_ds   = SampleDataset(val_samples,   eval_tf)
test_ds  = SampleDataset(test_samples,  eval_tf)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=False)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS, pin_memory=False)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS, pin_memory=False)

# ──────────────────────────────────────────────
# 4.  MODEL
# ──────────────────────────────────────────────
model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
for param in model.parameters():
    param.requires_grad = False

in_features      = model.classifier.in_features
model.classifier = nn.Sequential(
    nn.Linear(in_features, 256),
    nn.BatchNorm1d(256),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(256, N_CLASSES)
)
model = model.to(DEVICE)

for name, param in model.named_parameters():
    if any(x in name for x in ["denseblock4", "transition3", "classifier"]):
        param.requires_grad = True

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total     = sum(p.numel() for p in model.parameters())
print(f"Trainable params: {trainable:,} / {total:,}\n")

# ──────────────────────────────────────────────
# 5.  LOSS / OPTIMISER / SCHEDULER
# ──────────────────────────────────────────────
criterion = nn.CrossEntropyLoss()   # balanced dataset — no weighting needed
optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LR, weight_decay=1e-4
)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=LR_STEP, gamma=LR_GAMMA)
scaler    = torch.cuda.amp.GradScaler(enabled=USE_AMP)

# ──────────────────────────────────────────────
# 6.  EPOCH FUNCTION
# ──────────────────────────────────────────────
def run_epoch(loader, training=True):
    model.train() if training else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels, all_probs = [], [], []

    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            with torch.cuda.amp.autocast(enabled=USE_AMP):
                outputs = model(imgs)
                loss    = criterion(outputs, labels)
            if training:
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            probs = torch.softmax(outputs, dim=1)[:, 1].detach().cpu().numpy()
            preds = outputs.argmax(dim=1).cpu().numpy()
            lbls  = labels.cpu().numpy()
            total_loss += loss.item() * imgs.size(0)
            correct    += (preds == lbls).sum()
            total      += imgs.size(0)
            all_preds.extend(preds)
            all_labels.extend(lbls)
            all_probs.extend(probs)

    avg_loss = total_loss / total
    acc      = correct / total
    auc      = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.0
    return avg_loss, acc, auc, all_preds, all_labels, all_probs

# ──────────────────────────────────────────────
# 7.  TRAINING
# ──────────────────────────────────────────────
history = {k: [] for k in ["train_loss","val_loss","train_acc","val_acc","train_auc","val_auc"]}
best_val_auc    = 0.0
best_model_path = "best_densenet121_tb_v5.pth"

print(f"{'Epoch':>5}  {'Tr Loss':>8}  {'Tr Acc':>7}  {'Tr AUC':>7}  "
      f"{'Va Loss':>8}  {'Va Acc':>7}  {'Va AUC':>7}  {'Time':>6}")
print("-" * 70)

for epoch in range(1, EPOCHS + 1):
    t0 = time.time()
    tr_loss, tr_acc, tr_auc, _, _, _ = run_epoch(train_loader, training=True)
    va_loss, va_acc, va_auc, _, _, _ = run_epoch(val_loader,   training=False)
    scheduler.step()

    for k, v in zip(["train_loss","val_loss","train_acc","val_acc","train_auc","val_auc"],
                    [tr_loss, va_loss, float(tr_acc), float(va_acc), tr_auc, va_auc]):
        history[k].append(v)

    print(f"{epoch:>5}  {tr_loss:>8.4f}  {float(tr_acc):>7.4f}  {tr_auc:>7.4f}  "
          f"{va_loss:>8.4f}  {float(va_acc):>7.4f}  {va_auc:>7.4f}  {time.time()-t0:>5.1f}s")

    if va_auc > best_val_auc:
        best_val_auc = va_auc
        torch.save(model.state_dict(), best_model_path)
        print(f"         ✓ Best model saved (val AUC={best_val_auc:.4f})")

# ──────────────────────────────────────────────
# 8.  FINAL TEST — held-out Kaggle 20%
# ──────────────────────────────────────────────
print("\n" + "="*60)
print("  FINAL TEST — Held-out Kaggle (20%, never seen in training)")
print("="*60)

model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))
_, te_acc, te_auc, te_preds, te_labels, te_probs = run_epoch(test_loader, training=False)

print(f"\nTest Accuracy : {float(te_acc)*100:.2f}%")
print(f"Test AUC      : {te_auc:.4f}\n")
print("── Classification Report ──")
print(classification_report(te_labels, te_preds, target_names=CLASS_NAMES, digits=4))

# ──────────────────────────────────────────────
# 9.  PLOTS
# ──────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("DenseNet-121 — TB Detection v5 (Balanced Cross-Dataset)",
             fontsize=13, fontweight="bold")

axes[0].plot(history["train_loss"], label="Train", marker="o", markersize=3)
axes[0].plot(history["val_loss"],   label="Val",   marker="s", markersize=3)
axes[0].set_title("Loss per Epoch"); axes[0].set_xlabel("Epoch")
axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].plot(history["train_acc"], label="Train", marker="o", markersize=3)
axes[1].plot(history["val_acc"],   label="Val",   marker="s", markersize=3)
axes[1].set_title("Accuracy per Epoch"); axes[1].set_xlabel("Epoch")
axes[1].legend(); axes[1].grid(True, alpha=0.3)

cm = confusion_matrix(te_labels, te_preds)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=axes[2])
axes[2].set_title(f"Confusion Matrix (Kaggle 20% Test)\nAUC={te_auc:.4f}")
axes[2].set_xlabel("Predicted"); axes[2].set_ylabel("Actual")

plt.tight_layout()
plt.savefig("tb_results_v5.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved → tb_results_v5.png")

fpr, tpr, _ = roc_curve(te_labels, te_probs)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, color="steelblue", lw=2, label=f"AUC={te_auc:.4f}")
plt.plot([0,1],[0,1],"k--",lw=1)
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curve — Kaggle Held-out Test")
plt.legend(loc="lower right"); plt.grid(True, alpha=0.3)
plt.savefig("tb_roc_v5.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved → tb_roc_v5.png\n")
print(f"Done ✓  |  Best model: {best_model_path}")