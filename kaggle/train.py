"""Food-101 trainer for PDC Assignment 2 (FA23-BCS-037), runs as a Kaggle script kernel on GPU T4 x2.

Two cases, decided automatically:
  * FIRST RUN  - the checkpoint dataset has no model.pt yet:
      ImageNet-pretrained ResNet-50, trained on all of train.txt for 15-20 epochs.
      Epoch 1 runs on ONE GPU and the remaining epochs on BOTH GPUs (nn.DataParallel),
      so the log contains the 1-GPU vs 2-GPU epoch time needed for the Speedup section.
  * RETRAIN    - the checkpoint dataset already has model.pt:
      load it and train 5 more epochs on (new batch rows + 30,000 random train.txt images).

Speed: reading JPEGs from /kaggle/input is slow (~150 img/s), so every needed image is decoded
ONCE, resized to 240x240 and cached as uint8 in a local memmap. All epochs then read from that
cache and do augmentation (random 224 crop, flip, brightness) on the GPU, so the GPUs - not the
disk - set the speed.

Outputs written to /kaggle/working (downloaded by Jenkins with `kaggle kernels output`):
  model.pt, metrics.json, training_log.json (+ train.txt / test.txt on the first run).
Accuracy is ALWAYS top-1 accuracy on test.txt; test images are never used for training.
"""
import csv
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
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
CACHE_DIR = Path(os.environ.get("CACHE_DIR", "/tmp/food_cache"))

MIN_EPOCHS, MAX_EPOCHS = 15, 20   # assignment: 15-20 epochs
TARGET_MINUTES = 55               # aim for the middle of the required 30-90 min window
FIRST_LR = 0.03
RETRAIN_EPOCHS = 5
RETRAIN_EXTRA = 30000             # random train.txt images mixed with the new batch
RETRAIN_LR = 0.003
BATCH_SIZE = 192                  # total batch (split over the GPUs by DataParallel)
NUM_WORKERS = max(2, os.cpu_count() or 2)
CACHE_WORKERS = 16               # /kaggle/input is latency-bound: many parallel readers help
CHANNELS_LAST = False            # chosen by the start-up benchmark
STORE, CROP = 240, 224            # cached size / training+test crop (app: Resize 240 + CenterCrop 224)
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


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


# ----------------------------------------------------------------------------- one-time image cache
PRE = transforms.Compose([transforms.Resize(STORE), transforms.CenterCrop(STORE)])


class DecodeDS(Dataset):
    def __init__(self, img_dir, ids):
        self.img_dir, self.ids = img_dir, ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img = PRE(Image.open(self.img_dir / f"{self.ids[i]}.jpg").convert("RGB"))
        return torch.from_numpy(np.array(img, dtype=np.uint8)), i


def cache_images(img_dir, ids, tag):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    arr = np.lib.format.open_memmap(CACHE_DIR / f"{tag}.npy", mode="w+", dtype=np.uint8,
                                    shape=(len(ids), STORE, STORE, 3))
    dl = DataLoader(DecodeDS(img_dir, ids), batch_size=64, shuffle=False, num_workers=CACHE_WORKERS)
    t0, done, next_report = time.time(), 0, 10000
    for x, idx in dl:
        arr[idx.numpy()] = x.numpy()
        done += len(idx)
        if done >= next_report:
            log(f"  caching {tag}: {done}/{len(ids)} ({done / (time.time() - t0):.0f} img/s)")
            next_report += 10000
    arr.flush()
    sec = time.time() - t0
    log(f"cached {tag}: {len(ids)} images in {sec:.0f} s ({len(ids) / sec:.0f} img/s)")
    return arr, sec


# ----------------------------------------------------------------------------- GPU batches + augmentation
MEAN_T = STD_T = None


def gpu_batch(arr, idx, train, rng=None):
    x = torch.from_numpy(arr[idx]).pin_memory().cuda(non_blocking=True)   # B,240,240,3 uint8
    B = x.size(0)
    if train:
        m = STORE - CROP
        ar = torch.arange(CROP, device="cuda")
        oy = torch.randint(0, m + 1, (B, 1, 1), device="cuda")
        ox = torch.randint(0, m + 1, (B, 1, 1), device="cuda")
        bi = torch.arange(B, device="cuda").view(B, 1, 1)
        x = x[bi, oy + ar.view(1, CROP, 1), ox + ar.view(1, 1, CROP)]    # per-sample random crop
        x = x.permute(0, 3, 1, 2).float()
        flip = torch.rand(B, device="cuda") < 0.5
        x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
        x = (x * (0.8 + 0.4 * torch.rand(B, 1, 1, 1, device="cuda"))).clamp_(0, 255)   # brightness
    else:
        o = (STORE - CROP) // 2
        x = x[:, o:o + CROP, o:o + CROP].permute(0, 3, 1, 2).float()
    x = (x - MEAN_T) / STD_T
    return x.contiguous(memory_format=torch.channels_last) if CHANNELS_LAST else x.contiguous()


# ----------------------------------------------------------------------------- model / train / eval
def build_model(n_classes, pretrained):
    weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    m = torchvision.models.resnet50(weights=weights)
    m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m


class AmpWrap(nn.Module):
    """autocast INSIDE forward, so every DataParallel replica thread really runs in fp16."""
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        with torch.autocast("cuda", dtype=torch.float16):
            return self.m(x)


def wrap(model, multi):
    net = AmpWrap(model)
    return nn.DataParallel(net) if multi else net


def benchmark(n_gpu, n_classes):
    """~1 min synthetic test: 1 GPU vs DataParallel, NCHW vs channels_last. Picks the fastest setup."""
    crit = nn.CrossEntropyLoss()
    res = {}
    for cl in (False, True):
        m = build_model(n_classes, pretrained=False).cuda()
        if cl:
            m = m.to(memory_format=torch.channels_last)
        opt = torch.optim.SGD(m.parameters(), lr=0.0)
        sc = make_scaler()
        x = torch.randn(BATCH_SIZE, 3, CROP, CROP, device="cuda")
        x = x.contiguous(memory_format=torch.channels_last) if cl else x
        y = torch.randint(0, n_classes, (BATCH_SIZE,), device="cuda")
        for multi in ([False, True] if n_gpu > 1 else [False]):
            net = wrap(m, multi)
            for i in range(25):
                if i == 5:
                    torch.cuda.synchronize(); t0 = time.time()
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = crit(net(x), y)
                opt.zero_grad(set_to_none=True)
                sc.scale(loss).backward(); sc.step(opt); sc.update()
            torch.cuda.synchronize()
            ips = 20 * BATCH_SIZE / (time.time() - t0)
            res[(multi, cl)] = ips
            log(f"BENCH {'2 GPUs (DataParallel)' if multi else '1 GPU'}, "
                f"{'channels_last' if cl else 'NCHW'}: {ips:.0f} img/s")
        del m, opt, net, x, y
        torch.cuda.empty_cache()
    multi = n_gpu > 1
    best_cl = max((False, True), key=lambda c: res[(multi, c)])
    one, two = res[(False, best_cl)], res.get((True, best_cl))
    log(f"BENCH choice: {'channels_last' if best_cl else 'NCHW'}"
        + (f"; 2-GPU speedup {two / one:.2f}x" if two else ""))
    return best_cl, {f"{'2gpu' if k[0] else '1gpu'}_{'cl' if k[1] else 'nchw'}": round(v) for k, v in res.items()}


def make_scaler():
    try:
        return torch.amp.GradScaler("cuda")
    except Exception:  # older torch
        return torch.cuda.amp.GradScaler()


def train_epoch(net, arr, labels, opt, lr_fn, scaler, crit, rng):
    net.train()
    n = len(labels)
    perm = np.random.permutation(n)
    steps = n // BATCH_SIZE
    t0, seen, loss_sum, correct = time.time(), 0, 0.0, 0
    for s in range(steps):
        idx = perm[s * BATCH_SIZE:(s + 1) * BATCH_SIZE]
        for g in opt.param_groups:
            g["lr"] = lr_fn(s / steps)
        x = gpu_batch(arr, idx, True, rng)
        y = torch.from_numpy(labels[idx]).cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            out = net(x)
            loss = crit(out, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        seen += y.size(0)
        loss_sum += loss.item() * y.size(0)
        correct += (out.argmax(1) == y).sum().item()
    torch.cuda.synchronize()
    return time.time() - t0, loss_sum / seen, correct / seen


@torch.no_grad()
def evaluate(net, arr, labels):
    net.eval()
    correct = 0
    for s in range(0, len(labels), 384):
        idx = np.arange(s, min(s + 384, len(labels)))
        x = gpu_batch(arr, idx, False, None)
        y = torch.from_numpy(labels[idx]).cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            out = net(x)
        correct += (out.argmax(1) == y).sum().item()
    return correct / len(labels)


def cosine(lr, p):
    return lr * 0.5 * (1 + math.cos(math.pi * min(max(p, 0.0), 1.0)))


def system_info():
    try:
        mem = {l.split(":")[0]: l.split()[1] for l in open("/proc/meminfo")}
        ram = f"RAM {int(mem['MemTotal']) / 1e6:.1f} GB"
    except Exception:
        ram = "RAM ?"
    disk = shutil.disk_usage("/tmp")
    return f"{ram}, /tmp free {disk.free / 1e9:.0f} GB, CPUs {os.cpu_count()}"


# ----------------------------------------------------------------------------- main
def main():
    global MEAN_T, STD_T
    n_gpu = torch.cuda.device_count()
    log(f"torch {torch.__version__}, torchvision {torchvision.__version__}")
    log(f"GPU count: {n_gpu} -> " + ", ".join(torch.cuda.get_device_name(i) for i in range(n_gpu)))
    log(system_info())
    if n_gpu == 0:
        raise SystemExit("No GPU! Enable GPU T4 x2 for this kernel.")
    if n_gpu < 2:
        log("WARNING: only 1 GPU visible - the assignment needs GPU T4 x2 (gpus must be 2).")
    torch.manual_seed(SEED % (2 ** 31))
    np.random.seed(SEED % (2 ** 31))
    rng = random.Random(SEED)
    torch.backends.cudnn.benchmark = True
    MEAN_T = torch.tensor(MEAN, device="cuda").view(1, 3, 1, 1) * 255
    STD_T = torch.tensor(STD, device="cuda").view(1, 3, 1, 1) * 255
    global CHANNELS_LAST

    food = find_food_root()
    img_dir = food / "images"
    log(f"Food-101 found at {food}")
    classes = sorted(l.strip() for l in open(food / "meta" / "classes.txt") if l.strip())
    cidx = {c: i for i, c in enumerate(classes)}
    train_ids, test_ids, _ = split(SEED, food, TRAIN_FRAC, TEST_FRAC)
    log(f"split: train={len(train_ids)} test={len(test_ids)} classes={len(classes)}")
    lab = lambda image_id: cidx[image_id.split("/")[0]]

    ckpts = find_files(CKPT_SLUG, "model.pt")
    first_run = len(ckpts) == 0
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = make_scaler()
    info = {"student_id": STUDENT_ID, "mode": "first_run" if first_run else "retrain",
            "gpus_visible": n_gpu, "batch_size": BATCH_SIZE, "epochs": []}
    CHANNELS_LAST, info["benchmark_img_per_s"] = benchmark(n_gpu, len(classes))
    mf = torch.channels_last if CHANNELS_LAST else torch.contiguous_format

    if first_run:
        log("MODE: FIRST RUN (no model.pt in checkpoint dataset) -> ImageNet-pretrained ResNet-50")
        (OUT / "train.txt").write_text("\n".join(train_ids))
        (OUT / "test.txt").write_text("\n".join(test_ids))
        train_x, s1 = cache_images(img_dir, train_ids, "train")
        train_y = np.array([lab(i) for i in train_ids], dtype=np.int64)
        test_x, s2 = cache_images(img_dir, test_ids, "test")
        test_y = np.array([lab(i) for i in test_ids], dtype=np.int64)
        info["cache_seconds"] = round(s1 + s2, 1)

        model = build_model(len(classes), pretrained=True).cuda().to(memory_format=mf)
        opt = torch.optim.SGD(model.parameters(), lr=FIRST_LR, momentum=0.9, nesterov=True, weight_decay=1e-4)
        epochs = MAX_EPOCHS   # decided after epoch 2 from the measured 2-GPU epoch time
        ep = 0
        while ep < epochs:
            ep += 1
            if ep == 1:
                lr_fn = lambda f: FIRST_LR * (0.1 + 0.9 * f)          # warm-up
            elif ep == 2:
                lr_fn = lambda f: FIRST_LR
            else:
                lr_fn = lambda f, e=ep: cosine(FIRST_LR, ((e - 3) + f) / (epochs - 2))
            # epoch 1 on a single GPU (timing baseline), the rest on all GPUs
            used = 1 if (ep == 1 or n_gpu < 2) else n_gpu
            net = wrap(model, used > 1)
            sec, loss, acc = train_epoch(net, train_x, train_y, opt, lr_fn, scaler, crit, rng)
            info["epochs"].append({"epoch": ep, "gpus": used, "seconds": round(sec, 1),
                                   "loss": round(loss, 4), "train_acc": round(acc, 4)})
            log(f"epoch {ep:2d}/{epochs} on {used} GPU(s): {sec:7.1f} s  loss {loss:.4f}  train_acc {acc:.4f}")
            if ep == 2:
                left = TARGET_MINUTES - (time.time() - T_START) / 60 - 1.5
                epochs = int(min(MAX_EPOCHS, max(MIN_EPOCHS, 2 + round(left / (sec / 60)))))
                log(f"2-GPU epoch takes {sec / 60:.1f} min -> training {epochs} epochs in total")
        net = wrap(model, n_gpu > 1)
        test_acc = evaluate(net, test_x, test_y)
        train_minutes = round((time.time() - T_START) / 60, 1)
        one = [e["seconds"] for e in info["epochs"] if e["gpus"] == 1]
        two = [e["seconds"] for e in info["epochs"] if e["gpus"] > 1]
        if one and two:
            info["epoch_sec_1gpu"] = one[0]
            info["epoch_sec_2gpu"] = round(sum(two) / len(two), 1)
            info["speedup"] = round(one[0] / info["epoch_sec_2gpu"], 2)
            log(f"SPEEDUP: 1 GPU epoch {one[0]} s vs {n_gpu} GPU epoch {info['epoch_sec_2gpu']} s "
                f"-> {info['speedup']}x")
        info["total_epochs"] = epochs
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
        train_x, s1 = cache_images(img_dir, [i for i, _ in items], "retrain")
        train_y = np.array([y for _, y in items], dtype=np.int64)
        test_x, s2 = cache_images(img_dir, test_ids, "test")
        test_y = np.array([lab(i) for i in test_ids], dtype=np.int64)
        info["cache_seconds"] = round(s1 + s2, 1)

        model = build_model(len(classes), pretrained=False)
        model.load_state_dict(ck["state_dict"])
        model = model.cuda().to(memory_format=mf)
        net = wrap(model, n_gpu > 1)
        opt = torch.optim.SGD(model.parameters(), lr=RETRAIN_LR, momentum=0.9, nesterov=True, weight_decay=1e-4)
        for ep in range(1, RETRAIN_EPOCHS + 1):
            lr_fn = lambda f, e=ep: cosine(RETRAIN_LR, ((e - 1) + f) / RETRAIN_EPOCHS)
            sec, loss, acc = train_epoch(net, train_x, train_y, opt, lr_fn, scaler, crit, rng)
            info["epochs"].append({"epoch": ep, "gpus": n_gpu, "seconds": round(sec, 1),
                                   "loss": round(loss, 4), "train_acc": round(acc, 4)})
            log(f"retrain epoch {ep}/{RETRAIN_EPOCHS} on {n_gpu} GPU(s): {sec:6.1f} s  loss {loss:.4f}  train_acc {acc:.4f}")
        test_acc = evaluate(net, test_x, test_y)
        info["retrain_minutes"] = round((time.time() - T_START) / 60, 1)
        info["batch"] = batch_name
        info["batch_rows"] = len(rows)
        # gpus / train_minutes always describe the FIRST full training run -> copy them unchanged
        metrics = {"accuracy": round(test_acc, 4), "model_version": "pending",
                   "trained_on_batch": batch_name, "gpus": prev.get("gpus", n_gpu),
                   "train_minutes": prev.get("train_minutes", 0.0), "student_id": STUDENT_ID}

    log(f"TEST top-1 accuracy on test.txt ({len(test_ids)} images): {test_acc:.4f}")
    torch.save({"arch": "resnet50", "classes": classes,
                "state_dict": {k: v.detach().float().cpu().contiguous() for k, v in model.state_dict().items()}},
               OUT / "model.pt")
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    info["total_minutes"] = round((time.time() - T_START) / 60, 1)
    info["metrics"] = metrics
    (OUT / "training_log.json").write_text(json.dumps(info, indent=2))
    shutil.rmtree(CACHE_DIR, ignore_errors=True)
    log("metrics.json:", json.dumps(metrics))
    log("done")


if __name__ == "__main__":
    main()
