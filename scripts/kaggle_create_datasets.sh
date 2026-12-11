#!/usr/bin/env bash
# One-time: create the two PRIVATE Kaggle datasets that train.py and Jenkins use.
# Needs ~/.kaggle/kaggle.json.   Usage: bash scripts/kaggle_create_datasets.sh
set -euo pipefail
U="$(python3 -c 'import json,os; print(json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")))["username"])')"
for SLUG in fa23-bcs-037-batches fa23-bcs-037-checkpoint; do
  D="$(mktemp -d)"
  echo "Placeholder for PDC A2 (FA23-BCS-037): ${SLUG}" > "$D/README.md"
  cat > "$D/dataset-metadata.json" <<META
{"title": "${SLUG}", "id": "${U}/${SLUG}", "licenses": [{"name": "CC0-1.0"}]}
META
  kaggle datasets create -p "$D" || echo "(maybe it already exists)"
  rm -rf "$D"
done
echo "Check them at https://www.kaggle.com/${U}/datasets (both must be Private)."
