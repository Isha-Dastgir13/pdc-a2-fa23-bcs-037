# Food-101 classifier API (FA23-BCS-037)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2

WORKDIR /app

# CPU-only PyTorch (small, no CUDA needed for serving)
RUN pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 \
        --index-url https://download.pytorch.org/whl/cpu

COPY app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# main.py + model.pt + metrics.json (both written by the Kaggle training run)
COPY app/ .

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
