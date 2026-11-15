#!/usr/bin/env bash
# Reproduce Table II (NF-CSE-CIC-IDS2018-v2) over three seeds with the authors' shipped DGI
# checkpoint, then summarise mean ± std against the paper.
#
# Run from the project root:
#     docker compose run --rm lab bash scripts/table2.sh
# Overrides: FRAC=0.05 CKPT=outputs/<run>/dgi.pt SEEDS="13 14 15" bash scripts/table2.sh
set -euo pipefail

FRAC=${FRAC:-0.10}
CKPT=${CKPT:-outputs/best_dgi.pkl}
SEEDS=${SEEDS:-"13 14 15"}
CSV=${CSV:-data/NF-CSE-CIC-IDS2018-v2.csv}
MODELS=catboost,lightgbm,xgboost,rfc,etc,if,hbos,pca,cblof,ae
TAG=${TAG:-ckpt}

for SEED in $SEEDS; do
    NAME="table2_${TAG}_f${FRAC}_s${SEED}"
    if [ -f "outputs/${NAME}/metrics.csv" ]; then
        echo "skip ${NAME} (done)"; continue
    fi
    python src/run.py --name "$NAME" --csv "$CSV" --frac "$FRAC" --seed "$SEED" \
        --ckpt "$CKPT" --stages prep,embed,classify --models "$MODELS"
done

python src/summarize.py --runs "table2_${TAG}_f${FRAC}_s*" --out "results/table2_${TAG}_f${FRAC}"
