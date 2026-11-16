#!/usr/bin/env bash
# Package the model code and one run's training graph for DGI training on Colab.
# Usage (on the laptop, project root): bash scripts/make_colab_bundle.sh table2_ckpt_f0.10_s13
# Output: colab/xcba_bundle_<run>.zip -> upload to Google Drive, folder MyDrive/xcba/
# The bundle holds plain arrays (npz) and src/xcba/model.py only: Colab needs no DGL.
set -euo pipefail
RUN=${1:?usage: make_colab_bundle.sh <run-name>}
[ -f "outputs/${RUN}/prep.joblib" ] || { echo "outputs/${RUN}/prep.joblib missing (run the prep stage first)"; exit 1; }
docker compose run --rm lab python src/export_graph.py --run "${RUN}"
TMP=$(mktemp -d)
mkdir -p "$TMP/src/xcba"
cp src/xcba/__init__.py src/xcba/model.py "$TMP/src/xcba/"
cp "outputs/${RUN}/train_graph.npz" "$TMP/"
mkdir -p colab
OUT="$(pwd)/colab/xcba_bundle_${RUN}.zip"
rm -f "$OUT"
(cd "$TMP" && python3 -m zipfile -c "$OUT" src train_graph.npz)
rm -rf "$TMP"
ls -lh "$OUT"
