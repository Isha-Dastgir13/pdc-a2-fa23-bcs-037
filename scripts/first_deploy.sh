#!/usr/bin/env bash
# Part-I, after the first Kaggle run is COMPLETE:
#   download model.pt + metrics.json, save them as the first checkpoint version,
#   build + push the Docker image (:latest and :build-0), and start the container.
# Needs ~/.kaggle/kaggle.json and `docker login` done once.
# Usage: bash scripts/first_deploy.sh <dockerhub-username>
set -euo pipefail
DH="${1:?usage: bash scripts/first_deploy.sh <dockerhub-username>}"
U="$(python3 -c 'import json,os; print(json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")))["username"])')"
IMAGE="${DH}/fa23-bcs-037-food101"

rm -rf kaggle_output && mkdir kaggle_output
kaggle kernels output "${U}/fa23-bcs-037-food101-train" -p kaggle_output
ls -lh kaggle_output
cat kaggle_output/metrics.json; echo
python3 -c 'import json; m=json.load(open("kaggle_output/metrics.json")); assert m["trained_on_batch"]=="none", "this is not the first-run output"'
cp kaggle_output/train.txt kaggle_output/test.txt .

python3 - <<'PY'
import json
m = json.load(open("kaggle_output/metrics.json"))
m["model_version"] = "build-0"
json.dump(m, open("kaggle_output/metrics.json", "w"), indent=2)
print("final metrics:", m)
PY
cp kaggle_output/model.pt kaggle_output/metrics.json app/

echo "== first checkpoint version =="
D="$(mktemp -d)"
cp kaggle_output/model.pt kaggle_output/metrics.json "$D/"
cat > "$D/dataset-metadata.json" <<META
{"title": "fa23-bcs-037-checkpoint", "id": "${U}/fa23-bcs-037-checkpoint", "licenses": [{"name": "CC0-1.0"}]}
META
kaggle datasets version -p "$D" -m "first full training run"
rm -rf "$D"

echo "== docker =="
docker build -t "${IMAGE}:latest" -t "${IMAGE}:build-0" .
docker push "${IMAGE}:build-0"
docker push "${IMAGE}:latest"
docker rm -f food101 2>/dev/null || true
docker run -d --name food101 --restart always -p 8000:8000 "${IMAGE}:latest"
sleep 20
curl -s http://localhost:8000/accuracy; echo
echo "Now commit train.txt and test.txt to GitHub (git add train.txt test.txt && git commit && git push)."
