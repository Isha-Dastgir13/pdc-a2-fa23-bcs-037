"""Food-101 trainer for PDC Assignment 2 (FA23-BCS-037), runs as a Kaggle script kernel on GPU T4 x2.

Two cases, decided automatically:
  * FIRST RUN  - the checkpoint dataset has no model.pt yet:
      ImageNet-pretrained ResNet-50, trained on all of train.txt for FIRST_EPOCHS epochs.
      Epoch 1 runs on ONE GPU and the remaining epochs on BOTH GPUs (nn.DataParallel),
      so the log contains the 1-GPU vs 2-GPU epoch time needed for the Speedup section.
  * RETRAIN    - the checkpoint dataset already has model.pt:
      load it and train 5 more epochs on (new batch rows + 30,000 random train.txt images).

Outputs written to /kaggle/working (downloaded by Jenkins with `kaggle kernels output`):
  model.pt, metrics.json, training_log.json (+ train.txt / test.txt on the first run).
Accuracy is ALWAYS top-1 accuracy on test.txt; test images are never used for training.
"""
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

T_START = time.time()

# ----------------------------------------------------------------------------- config
STUDENT_ID = "FA23-BCS-037"
SEED = 1814569017            # from config/FA23-BCS-037.json
TRAIN_FRAC, TEST_FRAC = 0.7, 0.2
CKPT_SLUG = "fa23-bcs-037-checkpoint"   # private Kaggle dataset: model.pt + metrics.json
BATCH_SLUG = "fa23-bcs-037-batches"     # private Kaggle dataset: the newest data batch csv

INPUT = Path(os.environ.get("INPUT_ROOT", "/kaggle/input"))
OUT = Path(os.environ.get("OUT_DIR", "/kaggle/working"))

FIRST_EPOCHS = 18            # assignment: 15-20 epochs, about an hour
FIRST_LR = 0.03
RETRAIN_EPOCHS = 5
RETRAIN_EXTRA = 30000        # random train.txt images mixed with the new batch
RETRAIN_LR = 0.003
BATCH_SIZE = 192             # total batch (split over the GPUs by DataParallel)
NUM_WORKERS = max(2, os.cpu_count() or 2)
IMG = 224


def log(*a):
    print(f"[{(time.time() - T_START) / 60:6.2f} min]", *a, flush=True)


# ----------------------------------------------------------------------------- locate inputs
def walk_input():
    """os.walk over /kaggle/input without descending into the 101k-file images/ folder."""
    for root, dirs, files in os.walk(INPUT):
        yield Path(root), list(dirs), files
        dirs[:] = [d for d in dirs if d != "images"]


def find_food_root():
    for root, dirs, _ in walk_input():
        if "meta" in dirs and "images" in dirs and (root / "meta" / "classes.txt").exists():
            return root
    # Fallback: the dataset is mounted as the raw food-101.zip -> extract it to local disk (/tmp)
    zips = [r / f for r, _, files in walk_input() for f in files if f.lower() == "food-101.zip"]
    if zips:
        import zipfile
        dest = Path("/tmp/food101")
        if not dest.exists():
            log(f"extracting {zips[0]} to {dest} (one-time, a few minutes)")
            zipfile.ZipFile(zips[0]).extractall(dest)
        for root, dirs, _ in os.walk(dest):
            if "meta" in dirs and "images" in dirs:
                return Path(root)
            dirs[:] = [d for d in dirs if d != "images"]
    raise SystemExit("Food-101 folder (with meta/ and images/) not found under /kaggle/input")


def find_files(slug, suffix):
    hits = []
    for root, _, files in walk_input():
        if slug in str(root):
            hits += [root / f for f in files if f.endswith(suffix)]
    return sorted(hits)


# ----------------------------------------------------------------------------- split (same algorithm as split.py)
def split(seed, food_dir, tr=0.70, te=0.20):
    meta = Path(food_dir) / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):
        for l in open(meta / name):
            if l.strip():
                per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]; test += ids[a:b]; reserved += ids[b:]
    return train, test, reserved


# ----------------------------------------------------------------------------- data
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(IMG, scale=(0.35, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
# Must match app/main.py exactly, so /predict behaves like the reported accuracy.
TEST_TF = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMG),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class FoodDS(Dataset):
    def __init__(self, img_dir, items, tf, fast_decode):
        self.img_dir, self.items, self.tf, self.fast = img_dir, items, tf, fast_decode

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        image_id, y = self.items[i]
        img = Image.open(self.img_dir / f"{image_id}.jpg")
        if self.fast:                      # JPEG DCT down-scaling: much cheaper decode on the 4 CPUs
            img.draft("RGB", (256, 256))
        return self.tf(img.convert("RGB")), y


def loader(ds, shuffle):
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=NUM_WORKERS,
                      pin_memory=True, drop_last=shuffle, persistent_workers=True, prefetch_factor=4)


# ----------------------------------------------------------------------------- model / train / eval
def build_model(n_classes, pretrained):
    weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    m = torchvision.models.resnet50(weights=weights)
    m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m


try:
    GradScaler = lambda: torch.amp.GradScaler("cuda")
    GradScaler()
except Exception:  # older torch
    GradScaler = lambda: torch.cuda.amp.GradScaler()


def train_epoch(net, dl, opt, sched, scaler, crit):
    net.train()
    t0, seen, loss_sum, correct = time.time(), 0, 0.0, 0
    for x, y in dl:
        x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last)
        y = y.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            out = net(x)
            loss = crit(out, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        seen += y.size(0)
        loss_sum += loss.item() * y.size(0)
        correct += (out.argmax(1) == y).sum().item()
    torch.cuda.synchronize()
    return time.time() - t0, loss_sum / seen, correct / seen


@torch.no_grad()
def evaluate(net, dl):
    net.eval()
    correct = total = 0
    for x, y in dl:
        x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last)
        y = y.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            out = net(x)
        correct += (out.argmax(1) == y).sum().item()
        total += y.size(0)
    return correct / total


def make_opt(model, lr, epochs, steps_per_epoch, pct_start):
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs,
                                                steps_per_epoch=steps_per_epoch, pct_start=pct_start)
    return opt, sched


# ----------------------------------------------------------------------------- main
def main():
    n_gpu = torch.cuda.device_count()
    log(f"torch {torch.__version__}, torchvision {torchvision.__version__}")
    log(f"GPU count: {n_gpu} -> " + ", ".join(torch.cuda.get_device_name(i) for i in range(n_gpu)))
    if n_gpu == 0:
        raise SystemExit("No GPU! Enable GPU T4 x2 for this kernel.")
    if n_gpu < 2:
        log("WARNING: only 1 GPU visible - the assignment needs GPU T4 x2 (gpus must be 2).")
    torch.manual_seed(SEED % (2 ** 31))
    torch.backends.cudnn.benchmark = True

    food = find_food_root()
    img_dir = food / "images"
    log(f"Food-101 found at {food}")
    classes = sorted(l.strip() for l in open(food / "meta" / "classes.txt") if l.strip())
    cidx = {c: i for i, c in enumerate(classes)}
    train_ids, test_ids, _ = split(SEED, food, TRAIN_FRAC, TEST_FRAC)
    log(f"split: train={len(train_ids)} test={len(test_ids)} classes={len(classes)}")
    lab = lambda image_id: cidx[image_id.split("/")[0]]
    test_dl = loader(FoodDS(img_dir, [(i, lab(i)) for i in test_ids], TEST_TF, False), False)

    ckpts = find_files(CKPT_SLUG, "model.pt")
    first_run = len(ckpts) == 0
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = GradScaler()
    info = {"student_id": STUDENT_ID, "mode": "first_run" if first_run else "retrain",
            "gpus_visible": n_gpu, "batch_size": BATCH_SIZE, "epochs": []}

    if first_run:
        log("MODE: FIRST RUN (no model.pt in checkpoint dataset) -> ImageNet-pretrained ResNet-50")
        (OUT / "train.txt").write_text("\n".join(train_ids))
        (OUT / "test.txt").write_text("\n".join(test_ids))
        model = build_model(len(classes), pretrained=True).cuda().to(memory_format=torch.channels_last)
        train_dl = loader(FoodDS(img_dir, [(i, lab(i)) for i in train_ids], TRAIN_TF, True), True)
        opt, sched = make_opt(model, FIRST_LR, FIRST_EPOCHS, len(train_dl), 0.15)
        for ep in range(1, FIRST_EPOCHS + 1):
            # epoch 1 on a single GPU (timing baseline), the rest on all GPUs
            net = model if (ep == 1 or n_gpu < 2) else nn.DataParallel(model)
            used = 1 if net is model else n_gpu
            sec, loss, acc = train_epoch(net, train_dl, opt, sched, scaler, crit)
            info["epochs"].append({"epoch": ep, "gpus": used, "seconds": round(sec, 1),
                                   "loss": round(loss, 4), "train_acc": round(acc, 4)})
            log(f"epoch {ep:2d}/{FIRST_EPOCHS} on {used} GPU(s): {sec:7.1f} s  loss {loss:.4f}  train_acc {acc:.4f}")
        net = nn.DataParallel(model) if n_gpu > 1 else model
        test_acc = evaluate(net, test_dl)
        train_minutes = round((time.time() - T_START) / 60, 1)
        one = [e["seconds"] for e in info["epochs"] if e["gpus"] == 1]
        two = [e["seconds"] for e in info["epochs"] if e["gpus"] > 1]
        if one and two:
            info["epoch_sec_1gpu"] = one[0]
            info["epoch_sec_2gpu"] = round(sum(two) / len(two), 1)
            info["speedup"] = round(one[0] / info["epoch_sec_2gpu"], 2)
            log(f"SPEEDUP: 1 GPU epoch {one[0]} s vs {n_gpu} GPU epoch {info['epoch_sec_2gpu']} s "
                f"-> {info['speedup']}x")
        metrics = {"accuracy": round(test_acc, 4), "model_version": "initial",
                   "trained_on_batch": "none", "gpus": n_gpu, "train_minutes": train_minutes,
                   "student_id": STUDENT_ID}
    else:
        log(f"MODE: RETRAIN, loading {ckpts[0]}")
        ck = torch.load(ckpts[0], map_location="cpu", weights_only=True)
        assert list(ck["classes"]) == classes, "class list mismatch"
        prev_files = find_files(CKPT_SLUG, "metrics.json")
        prev = json.load(open(prev_files[0])) if prev_files else {}
        log(f"previous metrics: {prev}")

        csvs = find_files(BATCH_SLUG, ".csv")
        if not csvs:
            raise SystemExit("RETRAIN needs a batch csv in the batches dataset, none found")
        batch_csv = csvs[-1]
        batch_name = batch_csv.stem
        rows, skipped = [], 0
        with open(batch_csv, newline="") as f:
            for r in csv.DictReader(f):
                image_id = (r.get("image_id") or "").strip()
                label = (r.get("label") or "").strip()     # ALWAYS use the label column
                if label in cidx and (img_dir / f"{image_id}.jpg").exists():
                    rows.append((image_id, cidx[label]))
                else:
                    skipped += 1
        log(f"batch {batch_name}: {len(rows)} usable rows ({skipped} skipped) from {batch_csv}")

        extra = random.Random().sample(train_ids, min(RETRAIN_EXTRA, len(train_ids)))
        items = rows + [(i, lab(i)) for i in extra]
        log(f"retrain set: {len(rows)} batch rows + {len(extra)} train.txt images = {len(items)}")

        model = build_model(len(classes), pretrained=False)
        model.load_state_dict(ck["state_dict"])
        model = model.cuda().to(memory_format=torch.channels_last)
        net = nn.DataParallel(model) if n_gpu > 1 else model
        train_dl = loader(FoodDS(img_dir, items, TRAIN_TF, True), True)
        opt, sched = make_opt(model, RETRAIN_LR, RETRAIN_EPOCHS, len(train_dl), 0.2)
        for ep in range(1, RETRAIN_EPOCHS + 1):
            sec, loss, acc = train_epoch(net, train_dl, opt, sched, scaler, crit)
            info["epochs"].append({"epoch": ep, "gpus": n_gpu, "seconds": round(sec, 1),
                                   "loss": round(loss, 4), "train_acc": round(acc, 4)})
            log(f"retrain epoch {ep}/{RETRAIN_EPOCHS} on {n_gpu} GPU(s): {sec:6.1f} s  loss {loss:.4f}  train_acc {acc:.4f}")
        test_acc = evaluate(net, test_dl)
        info["retrain_minutes"] = round((time.time() - T_START) / 60, 1)
        info["batch"] = batch_name
        info["batch_rows"] = len(rows)
        # gpus / train_minutes always describe the FIRST full training run -> copy them unchanged
        metrics = {"accuracy": round(test_acc, 4), "model_version": "pending",
                   "trained_on_batch": batch_name, "gpus": prev.get("gpus", n_gpu),
                   "train_minutes": prev.get("train_minutes", 0.0), "student_id": STUDENT_ID}

    log(f"TEST top-1 accuracy on test.txt ({len(test_ids)} images): {test_acc:.4f}")
    torch.save({"arch": "resnet50", "classes": classes,
                "state_dict": {k: v.detach().float().cpu() for k, v in model.state_dict().items()}},
               OUT / "model.pt")
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    info["total_minutes"] = round((time.time() - T_START) / 60, 1)
    info["metrics"] = metrics
    (OUT / "training_log.json").write_text(json.dumps(info, indent=2))
    log("metrics.json:", json.dumps(metrics))
    log("done")


if __name__ == "__main__":
    main()
