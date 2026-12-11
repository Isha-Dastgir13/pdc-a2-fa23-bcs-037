#!/usr/bin/env bash
# Jenkins Freestyle "Execute shell" step for PDC Assignment 2 (FA23-BCS-037).
# In Jenkins the Execute shell box only contains:   bash jenkins/build.sh
#
# Environment variables provided by Jenkins (Build Environment -> "Use secret text(s) or file(s)"):
#   KAGGLE_USERNAME / KAGGLE_KEY        <- credential "kaggle-api"   (Username and password)
#   DOCKERHUB_USER  / DOCKERHUB_TOKEN   <- credential "dockerhub"    (Username and password)
#   BUILD_NUMBER                        <- set by Jenkins automatically
set -euo pipefail

ROLL="fa23-bcs-037"
KERNEL_ID="${KAGGLE_USERNAME}/${ROLL}-food101-train"
BATCH_DS="${KAGGLE_USERNAME}/${ROLL}-batches"
CKPT_DS="${KAGGLE_USERNAME}/${ROLL}-checkpoint"
IMAGE="${DOCKERHUB_USER}/${ROLL}-food101"
CONTAINER="food101"
APP_PORT="${APP_PORT:-8000}"
APP_URL="${APP_URL:-http://localhost:${APP_PORT}}"
ACCELERATOR="${KAGGLE_ACCELERATOR:-NvidiaTeslaT4}"     # GPU T4 x2 on Kaggle
KERNEL_TIMEOUT_SEC=2400                                # 40 minutes
export PATH="/opt/kaggle-venv/bin:${PATH}"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

wait_dataset_ready() {          # $1 = owner/slug
  for _ in $(seq 1 60); do
    local s; s="$(kaggle datasets status "$1" 2>&1 || true)"
    echo "    dataset $1 status: $s"
    if echo "$s" | grep -qi "ready"; then return 0; fi
    sleep 10
  done
  echo "ERROR: dataset $1 did not become ready"; return 1
}

write_ds_meta() {               # $1 = folder, $2 = owner/slug
  cat > "$1/dataset-metadata.json" <<EOF
{"title": "${2#*/}", "id": "$2", "licenses": [{"name": "CC0-1.0"}]}
EOF
}

echo "================ Step 1: find the new data batch ================"
git log -1 --oneline
BATCH_FILE="$(git diff --name-only --diff-filter=AMR HEAD~1 HEAD -- data/ | grep -E '\.csv$' | tail -n 1 || true)"
if [ -z "$BATCH_FILE" ]; then
  echo "No new or changed batch file under data/ in the latest commit -> nothing to do."
  exit 0
fi
BATCH_NAME="$(basename "$BATCH_FILE" .csv)"
echo "New batch: $BATCH_FILE  ($(( $(wc -l < "$BATCH_FILE") - 1 )) rows)  -> name: $BATCH_NAME"

echo "================ Step 1b: upload batch as new version of $BATCH_DS ================"
mkdir -p "$WORK/batch"
cp "$BATCH_FILE" "$WORK/batch/"
write_ds_meta "$WORK/batch" "$BATCH_DS"
kaggle datasets version -p "$WORK/batch" -m "Jenkins build ${BUILD_NUMBER}: ${BATCH_NAME}"
wait_dataset_ready "$BATCH_DS"
sleep 30   # give Kaggle a moment so the kernel mounts the new version

echo "================ Step 2: start retraining on Kaggle ================"
cp -r kaggle "$WORK/kernel"
sed -i "s/YOUR_KAGGLE_USERNAME/${KAGGLE_USERNAME}/g" "$WORK/kernel/kernel-metadata.json"
cat "$WORK/kernel/kernel-metadata.json"
PUSH_HELP="$(kaggle kernels push --help 2>&1 || true)"
if grep -q -- "--accelerator" <<< "$PUSH_HELP"; then
  kaggle kernels push -p "$WORK/kernel" --accelerator "$ACCELERATOR"
else
  echo "WARNING: this kaggle CLI has no --accelerator option; pushing with the kernel's default GPU"
  kaggle kernels push -p "$WORK/kernel"
fi

echo "================ Step 3: wait for the Kaggle run (timeout 40 min) ================"
START=$(date +%s)
SEEN_ACTIVE=0
sleep 30
while true; do
  ELAPSED=$(( $(date +%s) - START ))
  S="$(kaggle kernels status "$KERNEL_ID" 2>&1 || true)"
  echo "    [$(( ELAPSED / 60 )) min $(( ELAPSED % 60 )) s] $S"
  if echo "$S" | grep -qi "has status"; then
    if echo "$S" | grep -qiE "running|queued"; then
      SEEN_ACTIVE=1
    elif echo "$S" | grep -qiE "error|cancel"; then
      echo "ERROR: Kaggle run failed. Last lines of its log:"
      kaggle kernels output "$KERNEL_ID" -p "$WORK/failed" >/dev/null 2>&1 || true
      tail -n 40 "$WORK"/failed/*.log 2>/dev/null || true
      exit 1
    elif echo "$S" | grep -qi "complete"; then
      # right after a push Kaggle may still report the PREVIOUS run as complete
      if [ "$SEEN_ACTIVE" = 1 ] || [ "$ELAPSED" -gt 300 ]; then break; fi
    fi
  fi
  if [ "$ELAPSED" -ge "$KERNEL_TIMEOUT_SEC" ]; then
    echo "ERROR: Kaggle run did not finish within 40 minutes"; exit 1
  fi
  sleep 30
done
echo "Kaggle run finished after $(( ($(date +%s) - START) / 60 )) min"

echo "================ Step 4: download model.pt and metrics.json ================"
mkdir -p "$WORK/out"
kaggle kernels output "$KERNEL_ID" -p "$WORK/out"
ls -lh "$WORK/out"
test -f "$WORK/out/model.pt" && test -f "$WORK/out/metrics.json"
cat "$WORK/out/metrics.json"; echo
grep -E "GPU count|TEST top-1|retrain set|batch " "$WORK"/out/*.log 2>/dev/null || true

GOT_BATCH="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["trained_on_batch"])' "$WORK/out/metrics.json")"
if [ "$GOT_BATCH" != "$BATCH_NAME" ]; then
  echo "ERROR: Kaggle output was trained on '$GOT_BATCH', expected '$BATCH_NAME'"; exit 1
fi

echo "================ Gate: compare with the running app ================"
NEW_ACC="$(python3 -c 'import json,sys; print(float(json.load(open(sys.argv[1]))["accuracy"]))' "$WORK/out/metrics.json")"
OLD_ACC="$(curl -fsS --max-time 15 "$APP_URL/accuracy" 2>/dev/null \
           | python3 -c 'import json,sys; print(float(json.load(sys.stdin)["accuracy"]))' 2>/dev/null || echo 0)"
OLD_ACC="${OLD_ACC:-0}"
echo "new model accuracy: $NEW_ACC    running app accuracy: $OLD_ACC"

if ! python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)' "$NEW_ACC" "$OLD_ACC"; then
  echo "New model is not better than the running one ($NEW_ACC <= $OLD_ACC)."
  echo "model rejected"
  exit 0
fi

echo "================ Deploy: new model is better ================"
python3 - "$WORK/out/metrics.json" "build-${BUILD_NUMBER}" <<'PY'
import json, sys
p, version = sys.argv[1], sys.argv[2]
m = json.load(open(p))
m["model_version"] = version
json.dump(m, open(p, "w"), indent=2)
print("metrics.json for the image:", json.dumps(m))
PY
cp "$WORK/out/model.pt" "$WORK/out/metrics.json" app/

echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin
docker build -t "$IMAGE:latest" -t "$IMAGE:build-${BUILD_NUMBER}" .
docker push "$IMAGE:build-${BUILD_NUMBER}"
docker push "$IMAGE:latest"
docker logout || true

docker rm -f "$CONTAINER" 2>/dev/null || true
docker run -d --name "$CONTAINER" --restart always -p "${APP_PORT}:8000" "$IMAGE:latest"
for _ in $(seq 1 30); do
  if curl -fsS --max-time 5 "$APP_URL/accuracy" >/dev/null 2>&1; then break; fi
  sleep 4
done
echo "running app now reports: $(curl -fsS --max-time 10 "$APP_URL/accuracy")"

echo "================ Save model as new checkpoint version ================"
mkdir -p "$WORK/ckpt"
cp "$WORK/out/model.pt" "$WORK/out/metrics.json" "$WORK/ckpt/"
write_ds_meta "$WORK/ckpt" "$CKPT_DS"
if kaggle datasets version -p "$WORK/ckpt" -m "Jenkins build ${BUILD_NUMBER}: ${BATCH_NAME}" \
   && wait_dataset_ready "$CKPT_DS"; then
  echo "checkpoint dataset updated"
else
  echo "WARNING: checkpoint upload failed (the deployed app is fine; next retrain would start from the old checkpoint)"
fi

echo "model deployed"
