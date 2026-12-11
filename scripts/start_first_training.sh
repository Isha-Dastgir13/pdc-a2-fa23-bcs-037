#!/usr/bin/env bash
# Part-I: start the FIRST full training run (about 45-60 min) on Kaggle GPU T4 x2.
# Usage: bash scripts/start_first_training.sh
set -euo pipefail
U="$(python3 -c 'import json,os; print(json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")))["username"])')"
D="$(mktemp -d)"
cp -r kaggle/. "$D/"
sed -i "s/YOUR_KAGGLE_USERNAME/${U}/g" "$D/kernel-metadata.json"
PUSH_HELP="$(kaggle kernels push --help 2>&1 || true)"
if grep -q -- "--accelerator" <<< "$PUSH_HELP"; then
  kaggle kernels push -p "$D" --accelerator "${KAGGLE_ACCELERATOR:-NvidiaTeslaT4}"
else
  kaggle kernels push -p "$D"
fi
rm -rf "$D"
echo "Started. Watch it at https://www.kaggle.com/code/${U}/fa23-bcs-037-food101-train"
echo "or run:  kaggle kernels status ${U}/fa23-bcs-037-food101-train"
