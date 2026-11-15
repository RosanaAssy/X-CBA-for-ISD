#!/usr/bin/env bash
# Reproduce Table II (NF-CSE-CIC-IDS2018-v2) over three seeds with the authors' shipped DGI
# checkpoint, then summarise mean ± std against the paper.
#
# Run from the project root:
#     docker compose run --rm lab bash scripts/table2.sh
# Overrides: FRAC=0.05 CKPT=outputs/<run>/dgi.pt SEEDS="13 14 15" bash scripts/table2.sh
#
# Memory/disk on a 7.6 GB laptop: supervised models train on unique (embedding, label) rows
# weighted by count (--train-dedup, deviation D7). A 10% run's embeddings take ~3.5 GB, so
# they are deleted after classification except for the seeds in KEEP_EMB_SEEDS (Part B
# reuses them).
set -euo pipefail

FRAC=${FRAC:-0.10}
CKPT=${CKPT:-outputs/best_dgi.pkl}
SEEDS=${SEEDS:-"13 14 15"}
CSV=${CSV:-data/NF-CSE-CIC-IDS2018-v2.csv}
MODELS=catboost,lightgbm,xgboost,rfc,etc,if,hbos,pca,cblof,ae
TAG=${TAG:-ckpt}
KEEP_EMB_SEEDS=${KEEP_EMB_SEEDS:-"13"}

for SEED in $SEEDS; do
    NAME="table2_${TAG}_f${FRAC}_s${SEED}"
    if [ -f "outputs/${NAME}/metrics.csv" ]; then
        echo "skip ${NAME} (already classified)"; continue
    fi
    STAGES=prep,embed,classify
    if [ -f "outputs/${NAME}/train_emb.npy" ] && [ -f "outputs/${NAME}/test_labels.npz" ]; then
        STAGES=classify  # embeddings already computed
    fi
    python src/run.py --name "$NAME" --csv "$CSV" --frac "$FRAC" --seed "$SEED" \
        --ckpt "$CKPT" --stages "$STAGES" --models "$MODELS" --train-dedup
    case " $KEEP_EMB_SEEDS " in
        *" $SEED "*) ;;
        *) rm -f "outputs/${NAME}/train_emb.npy" "outputs/${NAME}/test_emb.npy" ;;
    esac
done

python src/summarize.py --runs "table2_${TAG}_f${FRAC}_s*" --out "results/table2_${TAG}_f${FRAC}"
