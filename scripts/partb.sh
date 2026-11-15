#!/usr/bin/env bash
# Part B pitfall experiments (experiments/HYPOTHESES.md). Needs the Table II runs of
# scripts/table2.sh with their embeddings kept (KEEP_EMB_SEEDS="13 14 15").
#
# Run from the project root:
#     docker compose run --rm lab bash scripts/partb.sh
set -euo pipefail

FRAC=${FRAC:-0.10}
CKPT=${CKPT:-outputs/best_dgi.pkl}
SEEDS=${SEEDS:-"13 14 15"}
CSV=${CSV:-data/NF-CSE-CIC-IDS2018-v2.csv}

for SEED in $SEEDS; do
    RUN="table2_ckpt_f${FRAC}_s${SEED}"
    # per-flow CatBoost predictions, if the Table II run predates preds.npz
    if [ ! -f "outputs/${RUN}/preds.npz" ] && [ ! -f "outputs/${RUN}/preds_cb.npz" ]; then
        python src/run.py --name "$RUN" --seed "$SEED" --stages classify --models catboost \
            --train-dedup --tag _cb
    fi
    # H4 (P5): Anomal-E baselines chosen on a validation split instead of the test set
    if [ ! -f "outputs/${RUN}/metrics_val.csv" ]; then
        python src/run.py --name "$RUN" --seed "$SEED" --stages classify \
            --models if,hbos,pca,cblof --select val --tag _val
    fi
    # H3 (P4): pair-disjoint train/test split, everything else unchanged
    PAIR="partb_pair_f${FRAC}_s${SEED}"
    if [ ! -f "outputs/${PAIR}/metrics.csv" ]; then
        python src/run.py --name "$PAIR" --csv "$CSV" --frac "$FRAC" --seed "$SEED" \
            --split pair --ckpt "$CKPT" --stages prep,embed,classify --models catboost \
            --train-dedup
        rm -f "outputs/${PAIR}/train_emb.npy" "outputs/${PAIR}/test_emb.npy"
    fi
done

# H1 raw features, H2 IP-pair lookup, H5 per-attack DR, H6 base rate; H3 and H4 summaries
python experiments/partb.py all --runs "table2_ckpt_f${FRAC}_s*"
python experiments/partb.py splits --runs "table2_ckpt_f${FRAC}_s*"
