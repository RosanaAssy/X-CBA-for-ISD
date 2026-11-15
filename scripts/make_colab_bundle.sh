#!/usr/bin/env bash
# Package the code and one run's prepared data for DGI training on Colab.
# Usage (on the laptop, project root): bash scripts/make_colab_bundle.sh table2_ckpt_f0.10_s13
# Output: colab/xcba_bundle_<run>.zip -> upload to Google Drive, folder MyDrive/xcba/
set -euo pipefail
RUN=${1:?usage: make_colab_bundle.sh <run-name>}
[ -f "outputs/${RUN}/prep.joblib" ] || { echo "outputs/${RUN}/prep.joblib missing (run the prep stage first)"; exit 1; }
TMP=$(mktemp -d)
mkdir -p "$TMP/src"
cp -r src/xcba "$TMP/src/"
find "$TMP" -name __pycache__ -prune -exec rm -rf {} +
cp "outputs/${RUN}/prep.joblib" "$TMP/"
mkdir -p colab
OUT="$(pwd)/colab/xcba_bundle_${RUN}.zip"
rm -f "$OUT"
(cd "$TMP" && python3 -m zipfile -c "$OUT" src prep.joblib)
rm -rf "$TMP"
ls -lh "$OUT"
