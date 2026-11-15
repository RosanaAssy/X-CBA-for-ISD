# X-CBA reproduction and ML pitfall audit (ISDI 509 final project)

Reproduction of **X-CBA: Explainability Aided CatBoosted Anomal-E for Intrusion Detection
System** (Kaya et al., IEEE ICC 2024, arXiv:2402.00839) and an audit of it against the ten
pitfalls of Arp et al., *Dos and Don'ts of Machine Learning in Computer Security* (USENIX
Security 2022).

The pipeline turns NetFlow records into a graph (endpoints as nodes, flows as edges), embeds
each flow with an E-GraphSAGE encoder trained by Deep Graph Infomax (DGI), and classifies the
embeddings with CatBoost and other models.

Our code adapts the authors' released notebooks
(<https://github.com/kiymetkaya/xai-catboosted-anomale>, GPL-3.0). The Anomal-E baselines
follow <https://github.com/waimorris/Anomal-E>.

## Repository layout

| Path | Contents |
|---|---|
| `src/xcba/data.py` | Stratified sampling of the CSV (two passes, never fully in RAM), preprocessing in the authors' order, graph construction |
| `src/xcba/model.py` | E-GraphSAGE encoder and DGI (layer names match the authors' checkpoint) |
| `src/xcba/classify.py` | Supervised classifiers with the authors' notebook settings, metrics, chunked scaling, weighted deduplication |
| `src/xcba/baselines.py` | Anomal-E unsupervised detectors (IF, HBOS, PCA, CBLOF) and the AutoEncoder |
| `src/run.py` | One run: stages `prep`, `train`, `embed`, `classify` |
| `src/summarize.py` | Mean ± std over seeds, compared with the paper's Table II |
| `src/smoke_test.py` | Environment check |
| `scripts/table2.sh` | Table II reproduction over three seeds |
| `scripts/make_colab_bundle.sh`, `colab/train_dgi_colab.ipynb` | DGI retraining on a Colab GPU |
| `experiments/HYPOTHESES.md` | Part B hypotheses, committed before any pitfall experiment ran |
| `DEVIATIONS.md` | Every departure from the paper or the authors' code |
| `checkpoint/` | 14 Nov checkpoint package (desk audit, environment evidence, first number) |
| `results/` | Small result tables kept in Git |

`data/` and `outputs/` are not in Git: the datasets are large and must be downloaded
separately, and runs write several GB of embeddings.

## Setup

Requirements: Docker with Compose, about 8 GB of RAM and 15 GB of free disk. No GPU is needed.

1. Download **NF-CSE-CIC-IDS2018-v2** from the University of Queensland NIDS datasets page
   (<https://staff.itee.uq.edu.au/marius/NIDS_datasets/>) and save the CSV as
   `data/NF-CSE-CIC-IDS2018-v2.csv`. NF-UNSW-NB15-v2 is optional.
2. Copy the authors' DGI checkpoint `best_dgi.pkl` from their repository to
   `outputs/best_dgi.pkl`.
3. Build the image and run the smoke test:

   ```bash
   docker compose build
   docker compose run --rm lab python src/smoke_test.py
   ```

   It ends with `SMOKE TEST PASSED`. The image pins Python 3.10, PyTorch 2.2.1 (CPU),
   DGL 2.1.0 and the libraries in `requirements.txt` and `requirements-extra.txt`. The
   container is limited to 5 GB of RAM and 6 CPUs.

## Running

All commands run from the project root.

**Quick debug run** (1% sample, 5 DGI epochs, about 3 minutes):

```bash
docker compose run --rm lab python src/run.py --name dbg --csv data/NF-CSE-CIC-IDS2018-v2.csv \
    --frac 0.01 --epochs 5
```

**Table II reproduction** (10% sample as in the authors' notebook, authors' checkpoint, seeds
13, 14 and 15, all classifiers and baselines):

```bash
docker compose run --rm lab bash scripts/table2.sh
```

Results go to `outputs/table2_ckpt_f0.10_s<seed>/` (`metrics.csv`, `per_class.csv`,
`unsup_grid.csv`, `config.json`) and the summary to `results/table2_ckpt_f0.10.{csv,md}`.
Overrides: `FRAC=0.02 SEEDS="13" bash scripts/table2.sh`. A full run takes several hours on a
laptop.

**Useful `run.py` options**

| Option | Meaning |
|---|---|
| `--stages prep,train,embed,classify` | Stages to run; each stage reads the previous one's files in `outputs/<name>/` |
| `--ckpt PATH` | Embed with this DGI checkpoint instead of training one |
| `--models catboost,lightgbm,...` | Supervised: `catboost lightgbm xgboost hgb rfc etc`; unsupervised: `if hbos pca cblof ae` |
| `--select test\|val` | Choose the unsupervised baselines' settings on the test set (as Anomal-E does) or on a validation split |
| `--train-dedup` | Train supervised models on unique (embedding, label) rows weighted by count; needed for 10% runs in 5 GB (deviation D7) |
| `--tag _x` | Suffix for result files, so variants of one run do not overwrite each other |

**DGI retraining on Colab.** Training the encoder for the authors' 4000 epochs is not feasible
on a laptop CPU. Run `bash scripts/make_colab_bundle.sh table2_ckpt_f0.10_s13`, upload the
zip to Google Drive under `MyDrive/xcba/`, and run `colab/train_dgi_colab.ipynb` on a GPU
runtime. *Not yet tested.*

**Pitfall experiments (Part B).** Hypotheses are in `experiments/HYPOTHESES.md`. The
experiment scripts are not written yet.

## Reproducibility notes

- Seeds are fixed (`--seed`, default 13; `PYTHONHASHSEED=13`).
- Our dataset copy is truncated (17.1M of 18.9M flows); see `DEVIATIONS.md`, D1.
- Every departure from the paper and the authors' code is in `DEVIATIONS.md`.

## License

GPL-3.0, as the authors' code it is derived from.
