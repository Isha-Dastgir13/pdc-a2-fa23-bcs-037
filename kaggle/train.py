"""Food-101 trainer for PDC Assignment 2 (FA23-BCS-037), runs as a Kaggle script kernel on GPU T4 x2.

Two cases, decided automatically:
  * FIRST RUN  - the checkpoint dataset has no model.pt yet:
      ImageNet-pretrained ResNet-50, trained on all of train.txt for 15-20 epochs.
      Epoch 1 runs on ONE GPU (in this process) and the remaining epochs on BOTH GPUs with
      DistributedDataParallel (torchrun, one process per GPU, NCCL all-reduce of gradients),
      so the log contains the 1-GPU vs 2-GPU epoch time needed for the Speedup section.
      (nn.DataParallel was measured at 0.49x on this Kaggle image, so it is not used.)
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
import inspect
import subprocess
import sys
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

T_START = float(os.environ.get("FOOD_T0", time.time()))   # DDP workers share the parent clock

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
BATCH_SIZE = 192                  # global batch (96 per GPU under DDP)
NUM_WORKERS = max(2, os.cpu_count() or 2)
CACHE_WORKERS = 16               # /kaggle/input is latency-bound: many parallel readers help
CHANNELS_LAST = True             # 331 vs 278 img/s on one T4 (measured)
STORE, CROP = 240, 224            # cached size / training+test crop (app: Resize 240 + CenterCrop 224)
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


RANK = int(os.environ.get("RANK", "0"))


def log(*a):
    if RANK == 0:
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
    """Runs the wrapped model under fp16 autocast."""
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        with torch.autocast("cuda", dtype=torch.float16):
            return self.m(x)


def mformat():
    return torch.channels_last if CHANNELS_LAST else torch.contiguous_format


def make_scaler():
    try:
        return torch.amp.GradScaler("cuda")
    except Exception:  # older torch
        return torch.cuda.amp.GradScaler()


def cosine(lr, p):
    return lr * 0.5 * (1 + math.cos(math.pi * min(max(p, 0.0), 1.0)))


def lr_for(kind, ep, epochs):
    if kind == "first":
        if ep == 1:
            return lambda f: FIRST_LR * (0.1 + 0.9 * f)        # warm-up
        if ep == 2:
            return lambda f: FIRST_LR
        return lambda f: cosine(FIRST_LR, ((ep - 3) + f) / max(1, epochs - 2))
    return lambda f: cosine(RETRAIN_LR, ((ep - 1) + f) / RETRAIN_EPOCHS)


def train_epoch(net, arr, labels, order, bsz, opt, lr_fn, scaler, crit):
    """order = indices this process trains on (already shuffled); bsz = per-process batch."""
    net.train()
    steps = len(order) // bsz
    t0, seen, loss_sum, correct = time.time(), 0, 0.0, 0
    for s in range(steps):
        idx = order[s * bsz:(s + 1) * bsz]
        for g in opt.param_groups:
            g["lr"] = lr_fn(s / steps)
        x = gpu_batch(arr, idx, True)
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
    return time.time() - t0, loss_sum / max(1, seen), correct / max(1, seen)


@torch.no_grad()
def count_correct(net, arr, labels, order):
    net.eval()
    correct = 0
    for s in range(0, len(order), 256):
        idx = order[s:s + 256]
        x = gpu_batch(arr, idx, False)
        y = torch.from_numpy(labels[idx]).cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            out = net(x)
        correct += (out.argmax(1) == y).sum().item()
    return correct


def bench_1gpu(n_classes, steps=20):
    m = build_model(n_classes, pretrained=False).cuda().to(memory_format=mformat())
    net, opt, sc, crit = AmpWrap(m), torch.optim.SGD(m.parameters(), lr=0.0), make_scaler(), nn.CrossEntropyLoss()
    x = torch.randn(BATCH_SIZE, 3, CROP, CROP, device="cuda").contiguous(memory_format=mformat())
    y = torch.randint(0, n_classes, (BATCH_SIZE,), device="cuda")
    for i in range(steps + 5):
        if i == 5:
            torch.cuda.synchronize(); t0 = time.time()
        loss = crit(net(x).float(), y)
        opt.zero_grad(set_to_none=True); sc.scale(loss).backward(); sc.step(opt); sc.update()
    torch.cuda.synchronize()
    ips = steps * BATCH_SIZE / (time.time() - t0)
    del m, net, opt, x, y
    torch.cuda.empty_cache()
    return ips


def system_info():
    try:
        mem = {l.split(":")[0]: l.split()[1] for l in open("/proc/meminfo")}
        ram = f"RAM {int(mem['MemTotal']) / 1e6:.1f} GB"
    except Exception:
        ram = "RAM ?"
    disk = shutil.disk_usage("/tmp")
    return f"{ram}, /tmp free {disk.free / 1e9:.0f} GB, CPUs {os.cpu_count()}"


# ----------------------------------------------------------------------------- DDP (one process per GPU)
def script_path():
    p = Path(sys.argv[0]) if sys.argv and sys.argv[0] else None
    if p and p.is_file() and p.suffix == ".py":
        return str(p.resolve())
    try:
        f = Path(__file__)
        if f.is_file():
            return str(f.resolve())
    except NameError:
        pass
    copy = Path("/tmp/food_train_copy.py")          # last resort: dump our own source
    copy.write_text(inspect.getsource(sys.modules["__main__"]))
    return str(copy)


def run_ddp(cfg, n_gpu):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cfg_path = CACHE_DIR / f"ddp_{cfg['kind']}.json"
    cfg["out_json"] = str(CACHE_DIR / f"ddp_{cfg['kind']}_result.json")
    cfg_path.write_text(json.dumps(cfg))
    env = dict(os.environ, FOOD_DDP_ROLE="worker", FOOD_DDP_CFG=str(cfg_path), FOOD_T0=str(T_START),
               OMP_NUM_THREADS="2")
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
           f"--nproc_per_node={n_gpu}", script_path()]
    log(f"launching DDP ({cfg['kind']}): {' '.join(cmd)}")
    r = subprocess.run(cmd, env=env)
    if r.returncode != 0:
        raise SystemExit(f"DDP workers failed with exit code {r.returncode}")
    return json.loads(Path(cfg["out_json"]).read_text())


def ddp_worker():
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    global MEAN_T, STD_T
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    cfg = json.loads(Path(os.environ["FOOD_DDP_CFG"]).read_text())
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(SEED + rank)
    MEAN_T = torch.tensor(MEAN, device="cuda").view(1, 3, 1, 1) * 255
    STD_T = torch.tensor(STD, device="cuda").view(1, 3, 1, 1) * 255
    per = BATCH_SIZE // world
    n_classes = cfg["n_classes"]
    result = {}

    if cfg["kind"] == "bench":                                   # synthetic speed test + DDP smoke test
        m = build_model(n_classes, pretrained=False).cuda().to(memory_format=mformat())
        net = DDP(AmpWrap(m), device_ids=[local_rank])
        opt, sc, crit = torch.optim.SGD(m.parameters(), lr=0.0), make_scaler(), nn.CrossEntropyLoss()
        x = torch.randn(per, 3, CROP, CROP, device="cuda").contiguous(memory_format=mformat())
        y = torch.randint(0, n_classes, (per,), device="cuda")
        for i in range(25):
            if i == 5:
                torch.cuda.synchronize(); dist.barrier(); t0 = time.time()
            loss = crit(net(x).float(), y)
            opt.zero_grad(set_to_none=True); sc.scale(loss).backward(); sc.step(opt); sc.update()
        torch.cuda.synchronize(); dist.barrier()
        result["img_per_s"] = 20 * per * world / (time.time() - t0)
    else:
        kind = cfg["kind"]                                       # "first" (epochs 2..E) or "retrain"
        train_x = np.load(cfg["train_x"], mmap_mode="r")
        train_y = np.load(cfg["train_y"])
        test_x = np.load(cfg["test_x"], mmap_mode="r")
        test_y = np.load(cfg["test_y"])
        st = torch.load(cfg["state"], map_location="cpu", weights_only=False)
        model = build_model(n_classes, pretrained=False)
        model.load_state_dict(st["model"])
        model = model.cuda().to(memory_format=mformat())
        opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=0.9, nesterov=True, weight_decay=1e-4)
        scaler = make_scaler()
        if st.get("opt"):
            opt.load_state_dict(st["opt"])
        if st.get("scaler"):
            scaler.load_state_dict(st["scaler"])
        net = DDP(AmpWrap(model), device_ids=[local_rank])
        crit = nn.CrossEntropyLoss(label_smoothing=0.1)
        n = len(train_y)
        steps = (n // world) // per
        epochs, ep, logs = cfg["epochs"], cfg["start_epoch"] - 1, []
        while ep < epochs:
            ep += 1
            perm = np.random.RandomState((SEED + ep) % (2 ** 31)).permutation(n)
            order = perm[rank::world][:steps * per]
            dist.barrier()
            sec, loss, acc = train_epoch(net, train_x, train_y, order, per, opt,
                                         lr_for(kind, ep, epochs), scaler, crit)
            dist.barrier()
            logs.append({"epoch": ep, "gpus": world, "seconds": round(sec, 1),
                         "loss": round(loss, 4), "train_acc": round(acc, 4)})
            log(f"epoch {ep:2d}/{epochs} on {world} GPU(s) [DDP]: {sec:7.1f} s  loss {loss:.4f}  train_acc {acc:.4f}")
            if cfg.get("auto_epochs") and ep == cfg["start_epoch"]:
                t = torch.zeros(1, dtype=torch.long, device="cuda")
                if rank == 0:
                    left = TARGET_MINUTES - (time.time() - T_START) / 60 - 1.5
                    t[0] = int(min(MAX_EPOCHS, max(MIN_EPOCHS, ep + round(left / (sec / 60)))))
                dist.broadcast(t, 0)
                epochs = int(t.item())
                log(f"2-GPU (DDP) epoch takes {sec / 60:.1f} min -> training {epochs} epochs in total")
        # test accuracy: each GPU evaluates half of test.txt, counts are summed
        c = count_correct(AmpWrap(model), test_x, test_y, np.arange(len(test_y))[rank::world])
        t = torch.tensor([c], dtype=torch.long, device="cuda")
        dist.all_reduce(t)
        result.update(test_acc=t.item() / len(test_y), epochs=logs, total_epochs=epochs)
        if rank == 0:
            torch.save({k: v.detach().float().cpu().contiguous() for k, v in model.state_dict().items()},
                       cfg["out_model"])
    if rank == 0:
        Path(cfg["out_json"]).write_text(json.dumps(result))
    dist.barrier()
    dist.destroy_process_group()


# ----------------------------------------------------------------------------- main (parent process)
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
    torch.backends.cudnn.benchmark = True
    MEAN_T = torch.tensor(MEAN, device="cuda").view(1, 3, 1, 1) * 255
    STD_T = torch.tensor(STD, device="cuda").view(1, 3, 1, 1) * 255

    food = find_food_root()
    img_dir = food / "images"
    log(f"Food-101 found at {food}")
    classes = sorted(l.strip() for l in open(food / "meta" / "classes.txt") if l.strip())
    cidx = {c: i for i, c in enumerate(classes)}
    train_ids, test_ids, _ = split(SEED, food, TRAIN_FRAC, TEST_FRAC)
    log(f"split: train={len(train_ids)} test={len(test_ids)} classes={len(classes)}")
    lab = lambda image_id: cidx[image_id.split("/")[0]]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    ckpts = find_files(CKPT_SLUG, "model.pt")
    first_run = len(ckpts) == 0
    info = {"student_id": STUDENT_ID, "mode": "first_run" if first_run else "retrain",
            "gpus_visible": n_gpu, "global_batch": BATCH_SIZE, "multi_gpu": "DistributedDataParallel (NCCL)",
            "epochs": []}

    # quick synthetic speed test (also checks that DDP works before the long part starts)
    b1 = bench_1gpu(len(classes))
    log(f"BENCH 1 GPU: {b1:.0f} img/s")
    info["bench_1gpu_img_s"] = round(b1)
    if n_gpu > 1:
        b2 = run_ddp({"kind": "bench", "n_classes": len(classes)}, n_gpu)["img_per_s"]
        log(f"BENCH {n_gpu} GPUs (DDP): {b2:.0f} img/s -> speedup {b2 / b1:.2f}x")
        info["bench_ddp_img_s"] = round(b2)

    def save_arrays(tag, ids, labels):
        arr, sec = cache_images(img_dir, ids, tag)
        np.save(CACHE_DIR / f"{tag}_y.npy", np.asarray(labels, dtype=np.int64))
        return arr, sec

    if first_run:
        log("MODE: FIRST RUN (no model.pt in checkpoint dataset) -> ImageNet-pretrained ResNet-50")
        (OUT / "train.txt").write_text("\n".join(train_ids))
        (OUT / "test.txt").write_text("\n".join(test_ids))
        train_x, s1 = save_arrays("train", train_ids, [lab(i) for i in train_ids])
        test_x, s2 = save_arrays("test", test_ids, [lab(i) for i in test_ids])
        info["cache_seconds"] = round(s1 + s2, 1)
        train_y = np.load(CACHE_DIR / "train_y.npy")

        # epoch 1 on ONE GPU, here in the parent process (timing baseline)
        model = build_model(len(classes), pretrained=True).cuda().to(memory_format=mformat())
        opt = torch.optim.SGD(model.parameters(), lr=FIRST_LR, momentum=0.9, nesterov=True, weight_decay=1e-4)
        scaler = make_scaler()
        crit = nn.CrossEntropyLoss(label_smoothing=0.1)
        order = np.random.RandomState((SEED + 1) % (2 ** 31)).permutation(len(train_y))
        sec, loss, acc = train_epoch(AmpWrap(model), train_x, train_y, order, BATCH_SIZE, opt,
                                     lr_for("first", 1, MAX_EPOCHS), scaler, crit)
        info["epochs"].append({"epoch": 1, "gpus": 1, "seconds": round(sec, 1),
                               "loss": round(loss, 4), "train_acc": round(acc, 4)})
        log(f"epoch  1 on 1 GPU(s): {sec:7.1f} s  loss {loss:.4f}  train_acc {acc:.4f}")

        if n_gpu > 1:
            state = CACHE_DIR / "state_ep1.pt"
            torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()},
                        "opt": opt.state_dict(), "scaler": scaler.state_dict()}, state)
            del model, opt
            torch.cuda.empty_cache()
            res = run_ddp({"kind": "first", "n_classes": len(classes), "state": str(state), "lr": FIRST_LR,
                           "start_epoch": 2, "epochs": MAX_EPOCHS, "auto_epochs": True,
                           "train_x": str(CACHE_DIR / "train.npy"), "train_y": str(CACHE_DIR / "train_y.npy"),
                           "test_x": str(CACHE_DIR / "test.npy"), "test_y": str(CACHE_DIR / "test_y.npy"),
                           "out_model": str(CACHE_DIR / "final.pt")}, n_gpu)
            final_sd = torch.load(CACHE_DIR / "final.pt", map_location="cpu", weights_only=True)
            info["epochs"] += res["epochs"]
            info["total_epochs"] = res["total_epochs"]
            test_acc = res["test_acc"]
        else:   # 1-GPU fallback (not expected on T4 x2)
            for ep in range(2, MIN_EPOCHS + 1):
                order = np.random.RandomState((SEED + ep) % (2 ** 31)).permutation(len(train_y))
                sec, loss, acc = train_epoch(AmpWrap(model), train_x, train_y, order, BATCH_SIZE, opt,
                                             lr_for("first", ep, MIN_EPOCHS), scaler, crit)
                info["epochs"].append({"epoch": ep, "gpus": 1, "seconds": round(sec, 1)})
                log(f"epoch {ep:2d} on 1 GPU(s): {sec:7.1f} s  loss {loss:.4f}")
            test_y = np.load(CACHE_DIR / "test_y.npy")
            test_acc = count_correct(AmpWrap(model), test_x, test_y, np.arange(len(test_y))) / len(test_y)
            final_sd = {k: v.detach().float().cpu() for k, v in model.state_dict().items()}
            info["total_epochs"] = MIN_EPOCHS

        train_minutes = round((time.time() - T_START) / 60, 1)
        one = [e["seconds"] for e in info["epochs"] if e["gpus"] == 1]
        two = [e["seconds"] for e in info["epochs"] if e["gpus"] > 1]
        if one and two:
            info["epoch_sec_1gpu"] = one[0]
            info["epoch_sec_2gpu"] = round(sum(two) / len(two), 1)
            info["speedup"] = round(one[0] / info["epoch_sec_2gpu"], 2)
            log(f"SPEEDUP: 1 GPU epoch {one[0]} s vs {n_gpu} GPU (DDP) epoch {info['epoch_sec_2gpu']} s "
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
        train_x, s1 = save_arrays("retrain", [i for i, _ in items], [y for _, y in items])
        test_x, s2 = save_arrays("test", test_ids, [lab(i) for i in test_ids])
        info["cache_seconds"] = round(s1 + s2, 1)
        state = CACHE_DIR / "state_ckpt.pt"
        torch.save({"model": ck["state_dict"]}, state)
        if n_gpu > 1:
            res = run_ddp({"kind": "retrain", "n_classes": len(classes), "state": str(state), "lr": RETRAIN_LR,
                           "start_epoch": 1, "epochs": RETRAIN_EPOCHS, "auto_epochs": False,
                           "train_x": str(CACHE_DIR / "retrain.npy"), "train_y": str(CACHE_DIR / "retrain_y.npy"),
                           "test_x": str(CACHE_DIR / "test.npy"), "test_y": str(CACHE_DIR / "test_y.npy"),
                           "out_model": str(CACHE_DIR / "final.pt")}, n_gpu)
            final_sd = torch.load(CACHE_DIR / "final.pt", map_location="cpu", weights_only=True)
            info["epochs"] = res["epochs"]
            test_acc = res["test_acc"]
        else:   # 1-GPU fallback
            model = build_model(len(classes), pretrained=False)
            model.load_state_dict(ck["state_dict"])
            model = model.cuda().to(memory_format=mformat())
            opt = torch.optim.SGD(model.parameters(), lr=RETRAIN_LR, momentum=0.9, nesterov=True, weight_decay=1e-4)
            scaler, crit = make_scaler(), nn.CrossEntropyLoss(label_smoothing=0.1)
            train_y = np.load(CACHE_DIR / "retrain_y.npy")
            for ep in range(1, RETRAIN_EPOCHS + 1):
                order = np.random.permutation(len(train_y))
                sec, loss, acc = train_epoch(AmpWrap(model), train_x, train_y, order, BATCH_SIZE, opt,
                                             lr_for("retrain", ep, RETRAIN_EPOCHS), scaler, crit)
                log(f"retrain epoch {ep} on 1 GPU: {sec:6.1f} s  loss {loss:.4f}")
            test_y = np.load(CACHE_DIR / "test_y.npy")
            test_acc = count_correct(AmpWrap(model), test_x, test_y, np.arange(len(test_y))) / len(test_y)
            final_sd = {k: v.detach().float().cpu() for k, v in model.state_dict().items()}
        info["retrain_minutes"] = round((time.time() - T_START) / 60, 1)
        info["batch"] = batch_name
        info["batch_rows"] = len(rows)
        # gpus / train_minutes always describe the FIRST full training run -> copy them unchanged
        metrics = {"accuracy": round(test_acc, 4), "model_version": "pending",
                   "trained_on_batch": batch_name, "gpus": prev.get("gpus", n_gpu),
                   "train_minutes": prev.get("train_minutes", 0.0), "student_id": STUDENT_ID}

    log(f"TEST top-1 accuracy on test.txt ({len(test_ids)} images): {test_acc:.4f}")
    torch.save({"arch": "resnet50", "classes": classes,
                "state_dict": {k: v.float().contiguous() for k, v in final_sd.items()}}, OUT / "model.pt")
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    info["total_minutes"] = round((time.time() - T_START) / 60, 1)
    info["metrics"] = metrics
    (OUT / "training_log.json").write_text(json.dumps(info, indent=2))
    shutil.rmtree(CACHE_DIR, ignore_errors=True)
    log("metrics.json:", json.dumps(metrics))
    log("done")


if __name__ == "__main__":
    if os.environ.get("FOOD_DDP_ROLE") == "worker":
        ddp_worker()
    else:
        main()
