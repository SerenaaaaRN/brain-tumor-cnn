# Jupyter Notebook

Notebook format: 4.4; Language: python

# Klasifikasi Tumor Otak dari Citra MRI

**Model:** EfficientNet-B0 · **Baseline:** ResNet-18 · **Eksekusi:** Kaggle Tesla T4

- **Dataset:**  `sartajbhuvaji/brain-tumor-classification-mri` — 3.264 gambar, 4 kelas
- **Tujuan:** Membandingkan dua arsitektur pretrained dengan config identik 
- **Metrik utama:** Macro-F1 dan recall per kelas, bukan akurasi tunggal
- **Environment:** PyTorch 2.11 · torchvision 0.26 · Python 3.13 · CUDA 13.0

## Setup Configuration

## Code cell 3 (execution 1)

```python
import kagglehub
import json
import random
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import transforms as T
from torchvision.datasets import ImageFolder
from tqdm.auto import tqdm

path = kagglehub.dataset_download("sartajbhuvaji/brain-tumor-classification-mri")
print("Path to dataset files:", path)
```

### Output 3.1

```text
Path to dataset files: /kaggle/input/datasets/sartajbhuvaji/brain-tumor-classification-mri

```

## Code cell 4 (execution 2)

```python
# ---- Reproducibility ----
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

CONFIG = {
    "seed": SEED,
    "img_size": 224,
    "batch_size": 32,
    "num_workers": 0,
    "epochs": 20,
    "patience": 5,
    "lr": 1e-4,
    "weight_decay": 1e-4,
    "label_smoothing": 0.1,
    "scheduler_factor": 0.2,
    "scheduler_patience": 2,
    "models": ["efficientnet_b0", "resnet18"],
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


DATA_DIR = Path(path)  
TRAIN_DIR = DATA_DIR / "Training"
TEST_DIR = DATA_DIR / "Testing"
assert TRAIN_DIR.is_dir() and TEST_DIR.is_dir(), f"Folder tidak ditemukan: {DATA_DIR}"

WORK_DIR = Path("/kaggle/working")
ARTIFACT_DIR = WORK_DIR / "artifacts"
FIGURE_DIR = ARTIFACT_DIR / "figures"
for d in (ARTIFACT_DIR, FIGURE_DIR):
    d.mkdir(parents=True, exist_ok=True)

print("device       :", device)
if device.type == "cuda":
    print("GPU          :", torch.cuda.get_device_name(0))
print("torch        :", torch.__version__)
print("torchvision  :", torchvision.__version__)
print("DATA_DIR     :", DATA_DIR)
print("TRAIN_DIR    :", TRAIN_DIR, "| exists:", TRAIN_DIR.is_dir())
print("TEST_DIR     :", TEST_DIR, "| exists:", TEST_DIR.is_dir())
print("CONFIG       :", json.dumps(CONFIG, indent=2))
```

### Output 4.1

```text
device       : cuda
GPU          : Tesla T4
torch        : 2.11.0+cu130
torchvision  : 0.26.0+cu130
DATA_DIR     : /kaggle/input/datasets/sartajbhuvaji/brain-tumor-classification-mri
TRAIN_DIR    : /kaggle/input/datasets/sartajbhuvaji/brain-tumor-classification-mri/Training | exists: True
TEST_DIR     : /kaggle/input/datasets/sartajbhuvaji/brain-tumor-classification-mri/Testing | exists: True
CONFIG       : {
  "seed": 42,
  "img_size": 224,
  "batch_size": 32,
  "num_workers": 0,
  "epochs": 20,
  "patience": 5,
  "lr": 0.0001,
  "weight_decay": 0.0001,
  "label_smoothing": 0.1,
  "scheduler_factor": 0.2,
  "scheduler_patience": 2,
  "models": [
    "efficientnet_b0",
    "resnet18"
  ],
  "mean": [
    0.485,
    0.456,
    0.406
  ],
  "std": [
    0.229,
    0.224,
    0.225
  ]
}

```

## Explanatory Data Analysis

## Code cell 6 (execution 3)

```python
# --- Struktur folder & distribusi kelas ---
counts = {}
for split, split_dir in (("Training", TRAIN_DIR), ("Testing", TEST_DIR)):
    counts[split] = {
        d.name: sum(1 for f in d.iterdir() if f.is_file())
        for d in sorted(split_dir.iterdir())
        if d.is_dir()
    }
    print(f"{split}: total {sum(counts[split].values())} gambar")
    for cls, n in counts[split].items():
        print(f"  {cls:12s} {n:5d}")

class_names = sorted(counts["Training"])
print("\nclass_names (urutan label ImageFolder):", class_names)
print("urutan kelas Testing konsisten:", sorted(counts["Testing"]) == class_names)

train_vals = list(counts["Training"].values())
print(f"imbalance ratio (max/min): {max(train_vals) / min(train_vals):.2f}x")

fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(len(class_names))
ax.bar(x - 0.2, [counts["Training"].get(c, 0) for c in class_names], 0.4, label="Training")
ax.bar(x + 0.2, [counts["Testing"].get(c, 0) for c in class_names], 0.4, label="Testing")
ax.set_xticks(x)
ax.set_xticklabels(class_names, rotation=15)
ax.set_ylabel("Jumlah gambar")
ax.set_title("Distribusi kelas")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURE_DIR / "eda_class_distribution.png", dpi=120)
plt.show()
```

### Output 6.1

```text
Training: total 2870 gambar
  glioma_tumor   826
  meningioma_tumor   822
  no_tumor       395
  pituitary_tumor   827
Testing: total 394 gambar
  glioma_tumor   100
  meningioma_tumor   115
  no_tumor       105
  pituitary_tumor    74

class_names (urutan label ImageFolder): ['glioma_tumor', 'meningioma_tumor', 'no_tumor', 'pituitary_tumor']
urutan kelas Testing konsisten: True
imbalance ratio (max/min): 2.09x

```

### Output 6.2

```text
<Figure size 800x400 with 1 Axes>
```

![Notebook output 6.2](asset:sha256:91f87593e08556ce5befa7c61bbc0ddca28ca623128c83b73138463f2314c7c0)

## Code cell 7 (execution 4)

```python
# --- Resolusi & channel (semua gambar training; file-nya kecil) ---
sizes, modes = Counter(), Counter()
for f in TRAIN_DIR.rglob("*.*"):
    if not f.is_file():
        continue
    with Image.open(f) as im:
        sizes[im.size] += 1
        modes[im.mode] += 1

print("\nResolusi dominan:", sizes.most_common(5))
print("Mode warna      :", modes.most_common())
```

### Output 7.1

```text

Resolusi dominan: [((512, 512), 2309), ((236, 236), 46), ((225, 225), 30), ((442, 442), 15), ((256, 256), 15)]
Mode warna      : [('RGB', 2870)]

```

## Code cell 8 (execution 5)

```python
rng = np.random.default_rng(SEED)
fig, axes = plt.subplots(len(class_names), 3, figsize=(9, 3 * len(class_names)))
for row, cls in enumerate(class_names):
    files = sorted((TRAIN_DIR / cls).glob("*.*"))
    picked = rng.choice(len(files), size=3, replace=False)
    for col, idx in enumerate(picked):
        with Image.open(files[idx]) as im:
            axes[row, col].imshow(im.convert("RGB"))
            size = im.size
        axes[row, col].set_title(f"{cls} {size}")
        axes[row, col].axis("off")
fig.tight_layout()
fig.savefig(FIGURE_DIR / "eda_sample_images.png", dpi=110)
plt.show()
```

### Output 8.1

```text
<Figure size 900x1200 with 12 Axes>
```

![Notebook output 8.1](asset:sha256:8325111454afba10874f1881827e84217d34c6732c9489a212d623d78bfcd67a)

### EDA Insight

| Split | glioma_tumor | meningioma_tumor | no_tumor | pituitary_tumor | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 826 (28,8%) | 822 (28,6%) | 395 (13,8%) | 827 (28,8%) | 2.870 |
| Testing | 100 (25,4%) | 115 (29,2%) | 105 (26,6%) | 74 (18,8%) | 394 |

- **Kelas minoritas:** `no_tumor` hanya 13,8% di training — **bukan mayoritas** seperti perkiraan awal. Ratio imbalance 2,09x. Ini bikin recall `no_tumor` rentan turun, jadi class weights dari train split + F1 macro penting.
- **Distribution shift:** proporsi `no_tumor` di test hampir **dua kali lipat** training (26,6% vs 13,8%), sementara `pituitary_tumor` turun (18,8% vs 28,8%). Akurasi tunggal bisa menyesatkan → pakai **F1 macro + recall per kelas**, dan jangan tuning pakai test set.
- **Resolusi & channel:** 2.309/2.870 (80,5%) gambar beresolusi 512×512, sisanya various (236, 225, 442, 256, ...). Semua `RGB`. Jadi `Resize(224)` wajib, tidak perlu konversi grayscale/RGBA.
- **Keputusan augmentasi:** flip horizontal + rotasi ±10° saja. Tidak pakai vertical flip / crop agresif / color jitter kuat karena MRI punya lateralitas dan intensitas jaringan yang bermakna.
- **Urutan label:** `Testing` konsisten dengan `Training` → confusion matrix index aman.

## Code cell 11 (execution 6)

```python
from sklearn.utils.class_weight import compute_class_weight

# ---- Transform ----
IMAGE_SIZE = CONFIG["img_size"]
train_tf = T.Compose([
    T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    T.RandomHorizontalFlip(p=0.5),
    T.RandomRotation(degrees=10),
    T.ToTensor(),
    T.Normalize(mean=CONFIG["mean"], std=CONFIG["std"]),
])
eval_tf = T.Compose([
    T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=CONFIG["mean"], std=CONFIG["std"]),
])

# Dua ImageFolder dengan root sama, transform berbeda -> index split identik.
train_base = ImageFolder(str(TRAIN_DIR), transform=train_tf)
val_base = ImageFolder(str(TRAIN_DIR), transform=eval_tf)
test_ds = ImageFolder(str(TEST_DIR), transform=eval_tf)

assert train_base.classes == val_base.classes == class_names, "Urutan kelas berubah!"
assert test_ds.classes == class_names, "Kelas Testing tidak konsisten!"

# ---- Stratified split 80/20 dari folder Training ----
train_idx, val_idx = train_test_split(
    list(range(len(train_base))),
    test_size=0.2,
    random_state=SEED,
    stratify=train_base.targets,
)
train_ds = Subset(train_base, train_idx)
val_ds = Subset(val_base, val_idx)

# ---- Class weights  ----
train_targets = np.array([train_base.targets[i] for i in train_idx])
val_targets = np.array([val_base.targets[i] for i in val_idx])
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(class_names)),
    y=train_targets,
)
class_weights_t = torch.tensor(class_weights, dtype=torch.float32, device=device)

# ---- DataLoader ----
loaders = {
    "train": DataLoader(
        train_ds, batch_size=CONFIG["batch_size"], shuffle=True,
        num_workers=CONFIG["num_workers"], pin_memory=True, drop_last=True,
    ),
    "val": DataLoader(
        val_ds, batch_size=CONFIG["batch_size"], shuffle=False,
        num_workers=CONFIG["num_workers"], pin_memory=True,
    ),
    "test": DataLoader(
        test_ds, batch_size=CONFIG["batch_size"], shuffle=False,
        num_workers=CONFIG["num_workers"], pin_memory=True,
    ),
}

print("classes          :", train_base.classes)
print("train / val / test:", len(train_ds), "/", len(val_ds), "/", len(test_ds))
for name, targets in (("train", train_targets), ("val", val_targets)):
    dist = {class_names[i]: int((targets == i).sum()) for i in range(len(class_names))}
    print(f"{name:5s} distribusi :", dist)
print("class weights    :", dict(zip(class_names, np.round(class_weights, 3))))
print("steps/epoch      :", len(loaders["train"]))
```

### Output 11.1

```text
classes          : ['glioma_tumor', 'meningioma_tumor', 'no_tumor', 'pituitary_tumor']
train / val / test: 2296 / 574 / 394
train distribusi : {'glioma_tumor': 661, 'meningioma_tumor': 657, 'no_tumor': 316, 'pituitary_tumor': 662}
val   distribusi : {'glioma_tumor': 165, 'meningioma_tumor': 165, 'no_tumor': 79, 'pituitary_tumor': 165}
class weights    : {'glioma_tumor': np.float64(0.868), 'meningioma_tumor': np.float64(0.874), 'no_tumor': np.float64(1.816), 'pituitary_tumor': np.float64(0.867)}
steps/epoch      : 71

```

## Code cell 12 (execution 7)

```python
def unnormalize(tensor, mean, std):
    """Tensor CxHxW sudah ternormalisasi -> kembalikan ke [0, 1] untuk ditampilkan."""
    out = tensor.clone()
    for c, (m, s) in enumerate(zip(mean, std)):
        out[c] = out[c] * s + m
    return out.clamp(0.0, 1.0)


images, labels = next(iter(loaders["train"]))
print("batch shape   :", tuple(images.shape), "| dtype:", images.dtype)
print("label shape   :", tuple(labels.shape))
print("label di batch:", {class_names[i]: int((labels == i).sum()) for i in range(len(class_names))})

grid = torchvision.utils.make_grid(images[:8], nrow=4)
fig, ax = plt.subplots(figsize=(12, 6))
ax.imshow(unnormalize(grid.cpu(), CONFIG["mean"], CONFIG["std"]).permute(1, 2, 0))
ax.set_title("Train batch — setelah unnormalize")
ax.axis("off")
fig.tight_layout()
fig.savefig(FIGURE_DIR / "pipeline_sample_batch.png", dpi=110)
plt.show()
```

### Output 12.1

```text
batch shape   : (32, 3, 224, 224) | dtype: torch.float32
label shape   : (32,)
label di batch: {'glioma_tumor': 10, 'meningioma_tumor': 7, 'no_tumor': 2, 'pituitary_tumor': 13}

```

### Output 12.2

```text
<Figure size 1200x600 with 1 Axes>
```

![Notebook output 12.2](asset:sha256:4781906c29e2aaa0ab83b6e23c6047f3ee7c4690c35814f8a602171770f1ff5f)

## Model Architecture

Dua arsitektur dipakai langsung dari `torchvision.models` (tidak ditulis manual). `build_model()` memakai if/elif sederhana — baru 2 model, belum perlu registry/factory. Strategi: full fine-tune dengan config identik untuk EfficientNet-B0 dan ResNet-18 supaya perbandingan adil: pertanyaannya adalah desain arsitektur.

## Code cell 14 (execution 8)

```python
from torchvision import models
from torch import nn


def build_model(name: str, num_classes: int) -> nn.Module:
    if name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT
        model = models.efficientnet_b0(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError(f"Model tidak dikenal: {name}")
    return model

print(f"{'model':18s} {'total params':>15s} {'trainable':>15s}")
print("-" * 50)
for name in CONFIG["models"]:
    m = build_model(name, len(class_names))
    total = sum(p.numel() for p in m.parameters())
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f"{name:18s} {total:15,d} {trainable:15,d}")
```

### Output 14.1

```text
model                 total params       trainable
--------------------------------------------------
Downloading: "https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth" to /root/.cache/torch/hub/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth

```

### Output 14.2

```text
100%|██████████| 20.5M/20.5M [00:00<00:00, 134MB/s] 

```

### Output 14.3

```text
efficientnet_b0          4,012,672       4,012,672
Downloading: "https://download.pytorch.org/models/resnet18-f37072fd.pth" to /root/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth

```

### Output 14.4

```text
100%|██████████| 44.7M/44.7M [00:00<00:00, 194MB/s] 
```

### Output 14.5

```text
resnet18                11,178,564      11,178,564

```

### Output 14.6

```text


```

## Training

## Code cell 16 (execution 9)

```python
from sklearn.metrics import f1_score


def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None):
    model.train()
    total_loss = 0.0
    preds, targets_all = [], []

    for images, targets in tqdm(loader, desc="train", leave=False):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=scaler is not None):
            logits = model(images)
            loss = criterion(logits, targets)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        total_loss += loss.item() * targets.size(0)
        preds.append(logits.argmax(dim=1).cpu())
        targets_all.append(targets.cpu())

    y_true = torch.cat(targets_all).numpy()
    y_pred = torch.cat(preds).numpy()
    return (
        total_loss / len(loader.dataset),
        float(f1_score(y_true, y_pred, average="macro")),
    )


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()  # disable dropout + pakai running BN stats
    total_loss = 0.0
    preds, targets_all = [], []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, targets)

        total_loss += loss.item() * targets.size(0)
        preds.append(logits.argmax(dim=1).cpu())
        targets_all.append(targets.cpu())

    y_true = torch.cat(targets_all).numpy()
    y_pred = torch.cat(preds).numpy()
    return (
        total_loss / len(loader.dataset),
        float(f1_score(y_true, y_pred, average="macro")),
    )


def train_one_model(name, cfg, loaders, class_weights_t, device):
    """Train satu model dari awal sampai early stopping. Return history + ringkasan."""
    model = build_model(name, len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights_t,
        label_smoothing=cfg["label_smoothing"],
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=cfg["scheduler_factor"],
        patience=cfg["scheduler_patience"],
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    history = {"train_loss": [], "val_loss": [], "train_f1": [], "val_f1": []}
    best_f1, best_epoch, stale = -1.0, -1, 0
    ckpt_path = ARTIFACT_DIR / f"best_{name}.pt"

    for epoch in range(1, cfg["epochs"] + 1):
        tr_loss, tr_f1 = train_one_epoch(
            model, loaders["train"], criterion, optimizer, device, scaler
        )
        va_loss, va_f1 = evaluate(model, loaders["val"], criterion, device)
        scheduler.step(va_f1)

        for key, value in (
            ("train_loss", tr_loss), ("val_loss", va_loss),
            ("train_f1", tr_f1), ("val_f1", va_f1),
        ):
            history[key].append(value)

        improved = va_f1 > best_f1 + 1e-4
        if improved:
            best_f1, best_epoch, stale = va_f1, epoch, 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_f1": va_f1,
                    "class_names": class_names,
                    "config": cfg,
                },
                ckpt_path,
            )
        else:
            stale += 1

        print(
            f"{name:16s} epoch {epoch:02d} | "
            f"loss {tr_loss:.4f}/{va_loss:.4f} | "
            f"F1 {tr_f1:.4f}/{va_f1:.4f} | "
            f"lr {optimizer.param_groups[0]['lr']:.2e}"
            f"{'  * best' if improved else ''}"
        )

        if stale >= cfg["patience"]:
            print(f"{name}: early stopping di epoch {epoch} (best epoch {best_epoch})")
            break

    return history, {"best_val_f1": best_f1, "best_epoch": best_epoch, "checkpoint": str(ckpt_path)}
```

## Code cell 17 (execution 10)

```python
histories, training_summary = {}, {}

for name in CONFIG["models"]:
    print(f"\n{'=' * 60}\nTraining: {name}\n{'=' * 60}")
    histories[name], training_summary[name] = train_one_model(
        name, CONFIG, loaders, class_weights_t, device
    )
    print(f"-> best val F1 {training_summary[name]['best_val_f1']:.4f} "
          f"@ epoch {training_summary[name]['best_epoch']}")

with open(ARTIFACT_DIR / "training_summary.json", "w", encoding="utf-8") as f:
    json.dump(training_summary, f, indent=2)

print("\nCheckpoint tersimpan:")
for name, info in training_summary.items():
    print(f"  {name:16s} {info['checkpoint']}")
```

### Output 17.1

```text

============================================================
Training: efficientnet_b0
============================================================

```

### Output 17.2

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.3

```text
efficientnet_b0  epoch 01 | loss 0.8751/0.6455 | F1 0.7541/0.8512 | lr 1.00e-04  * best

```

### Output 17.4

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.5

```text
efficientnet_b0  epoch 02 | loss 0.5886/0.5200 | F1 0.8861/0.9179 | lr 1.00e-04  * best

```

### Output 17.6

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.7

```text
efficientnet_b0  epoch 03 | loss 0.4999/0.4915 | F1 0.9474/0.9404 | lr 1.00e-04  * best

```

### Output 17.8

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.9

```text
efficientnet_b0  epoch 04 | loss 0.4604/0.4659 | F1 0.9596/0.9527 | lr 1.00e-04  * best

```

### Output 17.10

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.11

```text
efficientnet_b0  epoch 05 | loss 0.4470/0.4534 | F1 0.9697/0.9624 | lr 1.00e-04  * best

```

### Output 17.12

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.13

```text
efficientnet_b0  epoch 06 | loss 0.4305/0.4447 | F1 0.9772/0.9617 | lr 1.00e-04

```

### Output 17.14

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.15

```text
efficientnet_b0  epoch 07 | loss 0.4210/0.4581 | F1 0.9846/0.9547 | lr 1.00e-04

```

### Output 17.16

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.17

```text
efficientnet_b0  epoch 08 | loss 0.4150/0.4288 | F1 0.9851/0.9756 | lr 1.00e-04  * best

```

### Output 17.18

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.19

```text
efficientnet_b0  epoch 09 | loss 0.4044/0.4293 | F1 0.9921/0.9729 | lr 1.00e-04

```

### Output 17.20

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.21

```text
efficientnet_b0  epoch 10 | loss 0.4125/0.4314 | F1 0.9855/0.9677 | lr 1.00e-04

```

### Output 17.22

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.23

```text
efficientnet_b0  epoch 11 | loss 0.3955/0.4237 | F1 0.9950/0.9784 | lr 1.00e-04  * best

```

### Output 17.24

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.25

```text
efficientnet_b0  epoch 12 | loss 0.3962/0.4270 | F1 0.9952/0.9800 | lr 1.00e-04  * best

```

### Output 17.26

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.27

```text
efficientnet_b0  epoch 13 | loss 0.3947/0.4192 | F1 0.9962/0.9791 | lr 1.00e-04

```

### Output 17.28

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.29

```text
efficientnet_b0  epoch 14 | loss 0.3920/0.4235 | F1 0.9940/0.9739 | lr 1.00e-04

```

### Output 17.30

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.31

```text
efficientnet_b0  epoch 15 | loss 0.3907/0.4078 | F1 0.9967/0.9836 | lr 1.00e-04  * best

```

### Output 17.32

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.33

```text
efficientnet_b0  epoch 16 | loss 0.3877/0.4056 | F1 0.9965/0.9875 | lr 1.00e-04  * best

```

### Output 17.34

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.35

```text
efficientnet_b0  epoch 17 | loss 0.3871/0.4140 | F1 0.9971/0.9827 | lr 1.00e-04

```

### Output 17.36

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.37

```text
efficientnet_b0  epoch 18 | loss 0.3883/0.4066 | F1 0.9960/0.9837 | lr 1.00e-04

```

### Output 17.38

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.39

```text
efficientnet_b0  epoch 19 | loss 0.3818/0.4033 | F1 0.9977/0.9829 | lr 2.00e-05

```

### Output 17.40

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.41

```text
efficientnet_b0  epoch 20 | loss 0.3827/0.4036 | F1 0.9984/0.9799 | lr 2.00e-05
-> best val F1 0.9875 @ epoch 16

============================================================
Training: resnet18
============================================================

```

### Output 17.42

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.43

```text
resnet18         epoch 01 | loss 0.6911/0.5718 | F1 0.8479/0.8978 | lr 1.00e-04  * best

```

### Output 17.44

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.45

```text
resnet18         epoch 02 | loss 0.5051/0.5170 | F1 0.9441/0.9318 | lr 1.00e-04  * best

```

### Output 17.46

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.47

```text
resnet18         epoch 03 | loss 0.4482/0.5197 | F1 0.9777/0.9366 | lr 1.00e-04  * best

```

### Output 17.48

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.49

```text
resnet18         epoch 04 | loss 0.4353/0.4683 | F1 0.9809/0.9555 | lr 1.00e-04  * best

```

### Output 17.50

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.51

```text
resnet18         epoch 05 | loss 0.4189/0.4809 | F1 0.9875/0.9593 | lr 1.00e-04  * best

```

### Output 17.52

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.53

```text
resnet18         epoch 06 | loss 0.4122/0.4622 | F1 0.9923/0.9575 | lr 1.00e-04

```

### Output 17.54

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.55

```text
resnet18         epoch 07 | loss 0.4025/0.4652 | F1 0.9950/0.9624 | lr 1.00e-04  * best

```

### Output 17.56

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.57

```text
resnet18         epoch 08 | loss 0.3932/0.4714 | F1 0.9988/0.9583 | lr 1.00e-04

```

### Output 17.58

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.59

```text
resnet18         epoch 09 | loss 0.3901/0.4577 | F1 0.9981/0.9653 | lr 1.00e-04  * best

```

### Output 17.60

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.61

```text
resnet18         epoch 10 | loss 0.3859/0.4347 | F1 0.9990/0.9777 | lr 1.00e-04  * best

```

### Output 17.62

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.63

```text
resnet18         epoch 11 | loss 0.3881/0.4614 | F1 0.9985/0.9577 | lr 1.00e-04

```

### Output 17.64

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.65

```text
resnet18         epoch 12 | loss 0.3837/0.4436 | F1 0.9996/0.9699 | lr 1.00e-04

```

### Output 17.66

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.67

```text
resnet18         epoch 13 | loss 0.3843/0.4479 | F1 0.9988/0.9671 | lr 2.00e-05

```

### Output 17.68

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.69

```text
resnet18         epoch 14 | loss 0.3810/0.4312 | F1 0.9996/0.9762 | lr 2.00e-05

```

### Output 17.70

```text
train:   0%|          | 0/71 [00:00<?, ?it/s]
```

### Output 17.71

```text
resnet18         epoch 15 | loss 0.3794/0.4304 | F1 1.0000/0.9761 | lr 2.00e-05
resnet18: early stopping di epoch 15 (best epoch 10)
-> best val F1 0.9777 @ epoch 10

Checkpoint tersimpan:
  efficientnet_b0  /kaggle/working/artifacts/best_efficientnet_b0.pt
  resnet18         /kaggle/working/artifacts/best_resnet18.pt

```

## Learning Curve

### Analisis kurva (dari log training)

- **Overfit jelas:** train F1 naik sampai ~0,9984 (EffNet) dan **1,0000** (ResNet), tapi val F1 mentok di kisaran 0,9777–0,9875. ResNet lebih cepat menghafal data train; EfficientNet menyusul di epoch akhir.
- **Epoch terbaik:** EfficientNet 16 (val F1 0,9875), ResNet-18 10 (0,9777). **Early stopping hanya terpicu di ResNet** — stop di epoch 15, tepat 5 epoch tanpa improvement. EfficientNet jalan penuh 20 epoch karena perbaikannya masih terjadi di epoch 16.
- **Scheduler bekerja lebih lambat di run ini:** lr EffNet baru turun 1e-4 → 2e-5 di epoch 19; ResNet turun di epoch 13. Tidak ada penurunan kedua (4e-6) sebelum training selesai.
- **Kesimpulan:** EfficientNet val lebih tinggi dan jauh lebih ringan (4,0M vs 11,2M parameter), tapi di test ResNet sedikit lebih baik — lihat diskusi evaluasi.

## Code cell 19 (execution 11)

```python
colors = {"efficientnet_b0": "#1f77b4", "resnet18": "#d62728"}
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

for row, metric in enumerate(("loss", "f1")):
    for col, split in enumerate(("train", "val")):
        ax = axes[row, col]
        for name, hist in histories.items():
            epochs = np.arange(1, len(hist[f"{split}_{metric}"]) + 1)
            ax.plot(
                epochs, hist[f"{split}_{metric}"],
                marker="o", markersize=3, linewidth=1.5,
                color=colors[name], label=name,
            )
            ax.axvline(
                training_summary[name]["best_epoch"],
                color=colors[name], linestyle="--", alpha=0.35,
            )
        ax.set_title(f"{split} {metric}")
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.25)
        if col == 0:
            ax.legend(fontsize=8)

fig.suptitle("Learning curves — EfficientNet-B0 vs ResNet-18")
fig.tight_layout()
fig.savefig(FIGURE_DIR / "training_curves.png", dpi=120)
plt.show()
```

### Output 19.1

```text
<Figure size 1300x900 with 4 Axes>
```

![Notebook output 19.1](asset:sha256:9d15d3419359e7aed1e4e2f6754415f0d92cc6d3dfc36322dd353c25b500e79b)

## Test Set Evaluation

Evaluasi final di Testing/ (394 gambar) — data yang tidak dipakai saat training/early stopping. Checkpoint dibaca dengan weights_only=True. Sesuai EDA, metrik utama adalah macro-F1 dan recall per kelas, bukan akurasi tunggal.

## Code cell 21 (execution 12)

```python
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def load_best(name):
    ckpt = torch.load(
        ARTIFACT_DIR / f"best_{name}.pt",
        map_location=device,
        weights_only=True,
    )
    model = build_model(name, len(class_names)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict_all(model, loader):
    """Return (probabilities [N,4], labels [N]) untuk seluruh loader."""
    model.eval()
    probs, targets_all = [], []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs.append(torch.softmax(logits, dim=1).cpu())
        targets_all.append(targets)
    return torch.cat(probs).numpy(), torch.cat(targets_all).numpy()


test_results = {}
for name in CONFIG["models"]:
    model, ckpt = load_best(name)
    probs, y_true = predict_all(model, loaders["test"])
    y_pred = probs.argmax(axis=1)
    labels = list(range(len(class_names)))

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=class_names,
        output_dict=True, zero_division=0,
    )
    test_results[name] = {
        "best_epoch": ckpt["epoch"],
        "best_val_f1": float(ckpt["val_f1"]),
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "test_macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "confusion_matrix": cm.tolist(),
        "per_class": {
            c: {k: float(v) for k, v in report[c].items()} for c in class_names
        },
    }

    print(f"\n{'=' * 60}\n{name} | best val F1 {ckpt['val_f1']:.4f} (ep {ckpt['epoch']})")
    print(f"test accuracy {test_results[name]['test_accuracy']:.4f} | "
          f"test macro F1 {test_results[name]['test_macro_f1']:.4f}")
    print(classification_report(
        y_true, y_pred, labels=labels, target_names=class_names,
        digits=4, zero_division=0,
    ))
    print("Confusion matrix (baris=true, kolom=prediksi):")
    print(" " * 20 + " ".join(f"{c[:12]:>13s}" for c in class_names))
    for cls, row in zip(class_names, cm):
        print(f"{cls:20s}" + " ".join(f"{v:13d}" for v in row))

print("\nPerbandingan di test set (394 gambar):")
print(f"{'model':18s} {'accuracy':>9s} {'macro F1':>9s} {'val F1':>8s}")
for name, r in test_results.items():
    print(f"{name:18s} {r['test_accuracy']:9.4f} {r['test_macro_f1']:9.4f} "
          f"{r['best_val_f1']:8.4f}")

with open(ARTIFACT_DIR / "metrics.json", "w", encoding="utf-8") as f:
    json.dump(test_results, f, indent=2)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, name in zip(axes, CONFIG["models"]):
    cm = np.array(test_results[name]["confusion_matrix"])
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_yticks(range(len(class_names)))
    ax.set_yticklabels(class_names)
    ax.set_title(f"{name}\nacc={test_results[name]['test_accuracy']:.3f} | "
                 f"macroF1={test_results[name]['test_macro_f1']:.3f}")
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
fig.tight_layout()
fig.savefig(FIGURE_DIR / "test_confusion_matrices.png", dpi=120)
plt.show()
```

### Output 21.1

```text

============================================================
efficientnet_b0 | best val F1 0.9875 (ep 16)
test accuracy 0.7766 | test macro F1 0.7485
                  precision    recall  f1-score   support

    glioma_tumor     0.8929    0.2500    0.3906       100
meningioma_tumor     0.6461    1.0000    0.7850       115
        no_tumor     0.8279    0.9619    0.8899       105
 pituitary_tumor     0.9848    0.8784    0.9286        74

        accuracy                         0.7766       394
       macro avg     0.8379    0.7726    0.7485       394
    weighted avg     0.8208    0.7766    0.7398       394

Confusion matrix (baris=true, kolom=prediksi):
                     glioma_tumor  meningioma_t      no_tumor  pituitary_tu
glioma_tumor                   25            59            15             1
meningioma_tumor                0           115             0             0
no_tumor                        3             1           101             0
pituitary_tumor                 0             3             6            65

============================================================
resnet18 | best val F1 0.9777 (ep 10)
test accuracy 0.7792 | test macro F1 0.7564
                  precision    recall  f1-score   support

    glioma_tumor     0.9167    0.3300    0.4853       100
meningioma_tumor     0.7244    0.9826    0.8339       115
        no_tumor     0.7183    0.9714    0.8259       105
 pituitary_tumor     0.9833    0.7973    0.8806        74

        accuracy                         0.7792       394
       macro avg     0.8357    0.7703    0.7564       394
    weighted avg     0.8202    0.7792    0.7521       394

Confusion matrix (baris=true, kolom=prediksi):
                     glioma_tumor  meningioma_t      no_tumor  pituitary_tu
glioma_tumor                   33            37            29             1
meningioma_tumor                0           113             2             0
no_tumor                        3             0           102             0
pituitary_tumor                 0             6             9            59

Perbandingan di test set (394 gambar):
model               accuracy  macro F1   val F1
efficientnet_b0       0.7766    0.7485   0.9875
resnet18              0.7792    0.7564   0.9777

```

### Output 21.2

```text
<Figure size 1300x500 with 4 Axes>
```

![Notebook output 21.2](asset:sha256:a5b91e4c49653fb96d8b1506d08f00710e03a97d8d27b092f65692636eac7971)

## Code cell 22 (execution 13)

```python
# Misclassified paling confident — model final (EfficientNet-B0)
final_name = CONFIG["models"][0]
model, _ = load_best(final_name)
probs, y_true = predict_all(model, loaders["test"])
y_pred = probs.argmax(axis=1)
confidence = probs.max(axis=1)

wrong = np.where(y_pred != y_true)[0]
order = wrong[np.argsort(-confidence[wrong])][:8]

print(f"Total salah: {len(wrong)}/{len(y_true)}")
for i in order:
    print(f"  true={class_names[y_true[i]]:18s} "
          f"pred={class_names[y_pred[i]]:18s} conf={confidence[i]:.3f}")

pairs = Counter(
    (class_names[y_true[i]], class_names[y_pred[i]]) for i in wrong
)
print("\nPasangan salah paling sering:", pairs.most_common(5))

fig, axes = plt.subplots(2, 4, figsize=(13, 7))
for ax, i in zip(axes.ravel(), order):
    img, _ = test_ds[int(i)]  # eval_tf, tanpa augmentasi
    ax.imshow(unnormalize(img, CONFIG["mean"], CONFIG["std"]).permute(1, 2, 0))
    ax.set_title(
        f"T:{class_names[y_true[i]][:10]}\n"
        f"P:{class_names[y_pred[i]][:10]} {confidence[i]:.2f}",
        fontsize=8,
    )
    ax.axis("off")
fig.suptitle(f"Misclassified — {final_name} (top-8 confident errors)")
fig.tight_layout()
fig.savefig(FIGURE_DIR / "misclassified.png", dpi=110)
plt.show()
```

### Output 22.1

```text
Total salah: 88/394
  true=glioma_tumor       pred=meningioma_tumor   conf=0.966
  true=glioma_tumor       pred=no_tumor           conf=0.965
  true=glioma_tumor       pred=meningioma_tumor   conf=0.960
  true=glioma_tumor       pred=no_tumor           conf=0.959
  true=pituitary_tumor    pred=no_tumor           conf=0.954
  true=pituitary_tumor    pred=no_tumor           conf=0.954
  true=pituitary_tumor    pred=no_tumor           conf=0.954
  true=pituitary_tumor    pred=no_tumor           conf=0.951

Pasangan salah paling sering: [(('glioma_tumor', 'meningioma_tumor'), 59), (('glioma_tumor', 'no_tumor'), 15), (('pituitary_tumor', 'no_tumor'), 6), (('no_tumor', 'glioma_tumor'), 3), (('pituitary_tumor', 'meningioma_tumor'), 3)]

```

### Output 22.2

```text
<Figure size 1300x700 with 8 Axes>
```

![Notebook output 22.2](asset:sha256:253d36675d354762c0bec3a25789ab06e83035efd3674cc84fcff68663ebbe31)

### Diskusi evaluasi test

- **Val → test drop besar:** EfficientNet 0,9875 → 0,7485 (−0,239), ResNet 0,9777 → 0,7564 (−0,221). Split val diambil random dari `Training/`, jadi angka val mengukur interpolasi dalam satu distribusi. Folder `Testing/` jelas berasal dari distribusi citra yang berbeda — bukan sekadar beda proporsi kelas. Ini keterbatasan utama: **model belum siap pakai klinis**.
- **Test: ResNet unggul tipis, tapi dalam noise:** ResNet +0,0079 macro-F1 dan +0,0026 accuracy dibanding EfficientNet. EffNet tetap unggul +0,0098 di val dan ~2,8x lebih ringan. Karena selisih test sebesar itu mirip variasi antar-run, kedua model sebaiknya dibaca sebagai setara; EffNet tetap dipakai karena efisiensi.
- **`no_tumor` masih over-prediksi, tapi lebih ringan:** EffNet recall 0,9619 / precision 0,8279; ResNet recall 0,9714 / precision 0,7183. Efek class weight 1,816 + proporsi test 26,6% masih mendorong model ke kelas ini.
- **Kelas paling sulit: `glioma_tumor`.** EffNet recall 0,25 (25/100), ResNet 0,33 (33/100) — ResNet menyelamatkan 8 kasus lebih banyak. Confusi dominan EffNet: glioma→meningioma (59), glioma→no_tumor (15). Ini error paling berbahaya karena tumor primer terlewat.
- **Confident errors:** 88/394 salah di EffNet; 8 prediksi salah teratas confidence 0,951–0,966, sebagian besar `glioma → meningioma` dan `pituitary → no_tumor`. Model tidak ragu saat salah — interpretasi visual tidak dilakukan, jadi ini menjadi keterbatasan laporan.
- **Kesimpulan:** EfficientNet-B0 tetap dipakai sebagai artifact final karena efisiensi dan angka val, tapi keunggulan ResNet di test disebut terus terang. Disclaimer keterbatasan wajib di README dan UI Gradio.

## Save Artifacts

Semua file untuk deployment ditulis ke /kaggle/working/artifacts/ lalu di-zip supaya mudah di-download dari tab Output Kaggle. Model final = EfficientNet-B0 (checkpoint terbaik). model_scripted.pt dibuat via torch.jit.trace di CPU dengan input 224×224, supaya Gradio tinggal torch.jit.load() tanpa perlu definisi arsitektur.

## Code cell 25 (execution 14)

```python
import zipfile

model, _ = load_best(final_name)
model.eval().to("cpu")

dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
with torch.no_grad():
    scripted = torch.jit.trace(model, dummy)
scripted.save(str(ARTIFACT_DIR / "model_scripted.pt"))

with open(ARTIFACT_DIR / "class_names.json", "w", encoding="utf-8") as f:
    json.dump(class_names, f, indent=2)

deploy_config = {
    "model_name": final_name,
    "num_classes": len(class_names),
    "img_size": IMAGE_SIZE,
    "mean": CONFIG["mean"],
    "std": CONFIG["std"],
    "train_config": CONFIG,
}
with open(ARTIFACT_DIR / "config.json", "w", encoding="utf-8") as f:
    json.dump(deploy_config, f, indent=2)

zip_path = WORK_DIR / "brain_tumor_artifacts.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(ARTIFACT_DIR.rglob("*")):
        if f.is_file():
            zf.write(f, arcname=f.relative_to(ARTIFACT_DIR))

print("Artifacts di /kaggle/working/artifacts:")
for f in sorted(ARTIFACT_DIR.rglob("*")):
    if f.is_file():
        print(f"  {str(f.relative_to(ARTIFACT_DIR)):42s} {f.stat().st_size / 1024:9.1f} KB")
print(f"\nZip: {zip_path} ({zip_path.stat().st_size / 1024 / 1024:.2f} MB)")
```

### Output 25.1

```text
Artifacts di /kaggle/working/artifacts:
  best_efficientnet_b0.pt                      15971.2 KB
  best_resnet18.pt                             43745.0 KB
  class_names.json                                 0.1 KB
  config.json                                      0.6 KB
  figures/eda_class_distribution.png              37.3 KB
  figures/eda_sample_images.png                  698.0 KB
  figures/misclassified.png                      493.1 KB
  figures/pipeline_sample_batch.png              517.0 KB
  figures/test_confusion_matrices.png             64.5 KB
  figures/training_curves.png                    151.8 KB
  metrics.json                                     2.3 KB
  model_scripted.pt                            16499.2 KB
  training_summary.json                            0.3 KB

Zip: /kaggle/working/brain_tumor_artifacts.zip (70.56 MB)

```

## Inference Demo

`predict_image()` adalah fungsi yang nanti dipakai ulang oleh `app.py` Gradio. Transformasi harus **persis sama** dengan `eval_tf`; `config.json` jadi acuan untuk rebuild transform di Gradio.

## Code cell 27 (execution 15)

```python
def predict_image(image, model, transform, names):
    """image: path (str/Path) atau PIL.Image. Return dict label + confidences."""
    if isinstance(image, (str, Path)):
        image = Image.open(image).convert("RGB")
    else:
        image = image.convert("RGB")

    x = transform(image).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()

    pred = int(probs.argmax())
    return {
        "label": names[pred],
        "confidence": float(probs[pred]),
        "probabilities": {c: float(probs[i]) for i, c in enumerate(names)},
    }


demo_model, _ = load_best(final_name)

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, idx in zip(axes, [0, 3]):
    img_path, _ = test_ds.samples[idx]
    res = predict_image(img_path, demo_model, eval_tf, class_names)

    ax.imshow(Image.open(img_path).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE)))
    ax.set_title(f"{res['label']} | conf {res['confidence']:.3f}")
    ax.axis("off")

    print(f"\n{Path(img_path).name}")
    for cls, p in res["probabilities"].items():
        print(f"  {cls:18s} {p:.4f}")

fig.suptitle("Inference demo — EfficientNet-B0")
fig.tight_layout()
fig.savefig(FIGURE_DIR / "inference_demo.png", dpi=110)
plt.show()
```

### Output 27.1

```text

image(1).jpg
  glioma_tumor       0.5174
  meningioma_tumor   0.3145
  no_tumor           0.1241
  pituitary_tumor    0.0439

image(11).jpg
  glioma_tumor       0.1094
  meningioma_tumor   0.8069
  no_tumor           0.0563
  pituitary_tumor    0.0274

```

### Output 27.2

```text
<Figure size 1100x500 with 2 Axes>
```

![Notebook output 27.2](asset:sha256:b1016f5af7c14b8515b7ad41a841879482be2ab759e64f9b8277bc4a7b2c5226)

## Notebook metadata

```json
{
  "kernelspec": {
    "language": "python",
    "display_name": "Python 3",
    "name": "python3"
  },
  "language_info": {
    "name": "python",
    "version": "3.13.16",
    "mimetype": "text/x-python",
    "codemirror_mode": {
      "name": "ipython",
      "version": 3
    },
    "pygments_lexer": "ipython3",
    "nbconvert_exporter": "python",
    "file_extension": ".py"
  },
  "kaggle": {
    "accelerator": "nvidiaTeslaT4",
    "dataSources": [],
    "dockerImageVersionId": 28755,
    "isInternetEnabled": true,
    "language": "python",
    "sourceType": "notebook",
    "isGpuEnabled": true
  }
}
```