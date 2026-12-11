"""Food-101 classifier REST API (FA23-BCS-037).

GET  /accuracy -> values from metrics.json (written by the Kaggle training run, packaged in the image)
POST /predict  -> multipart form, file field "image" -> {"label": ..., "confidence": ...}
"""
import io
import json
import os
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from torchvision import transforms

HERE = Path(__file__).parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", HERE / "model.pt"))
METRICS_PATH = Path(os.environ.get("METRICS_PATH", HERE / "metrics.json"))
FIELDS = ["accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id"]

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))

ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
CLASSES = list(ckpt["classes"])
model = torchvision.models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
model.load_state_dict(ckpt["state_dict"])
model.eval()

METRICS = json.loads(METRICS_PATH.read_text())

# Same preprocessing as the test-set evaluation in kaggle/train.py (resize 240, centre 224)
TF = transforms.Compose([
    transforms.Resize(240),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

app = FastAPI(title="Food-101 classifier - FA23-BCS-037")


@app.get("/")
def root():
    return {"service": "food101-classifier", "student_id": METRICS.get("student_id"),
            "endpoints": ["GET /accuracy", "POST /predict (multipart field 'image')"]}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/accuracy")
def accuracy():
    return {k: METRICS[k] for k in FIELDS}


@app.post("/predict")
def predict(image: UploadFile = File(...)):
    try:
        img = Image.open(io.BytesIO(image.file.read())).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="field 'image' must be an image file")
    with torch.inference_mode():
        probs = model(TF(img).unsqueeze(0)).softmax(dim=1)[0]
    conf, idx = probs.max(dim=0)
    return {"label": CLASSES[int(idx)], "confidence": round(float(conf), 4)}
