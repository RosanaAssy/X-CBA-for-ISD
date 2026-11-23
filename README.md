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
| `src/export_graph.py`, `src/check_torch_train.py` | Colab export of the training graph; equivalence check of the DGL-free training |
| `scripts/table2.sh` | Table II reproduction over three seeds |
| `scripts/make_colab_bundle.sh`, `colab/train_dgi_colab.ipynb` | DGI retraining on a Colab GPU |
| `docs/HYPOTHESES.md` | Part B hypotheses, committed before any pitfall experiment ran |
| `docs/DEVIATIONS.md` | Every departure from the paper or the authors' code |
| `docs/checkpoint/` | 14 Nov checkpoint package (desk audit, environment evidence, first number) |
| `docs/analysis/` | Write-ups: Part B results, Part C revised claims, explainer check, Fig. 3 |
| `docs/report/` | Report (.docx), slides (.pptx), presentation script, saved demo output |
| `docs/PLAN.md` | Project plan |
| `scripts/build_report.py`, `scripts/build_slides.py` | Generate the report and slides from the result files |
| `results/` | Small result tables and figures produced by the code, kept in Git |

Everything that is not code (plans, audit, analysis write-ups, report, slides) is under `docs/`.
The paper and the course brief are kept locally in `docs/references/` and are not in Git.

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
on a laptop CPU. The Colab notebook needs no DGL: it uses a PyTorch-only version of the same
model and computes the DGI loss once per unique IP pair, weighted by edge count (deviation D9;
equal to the full loss, checked with `python src/check_torch_train.py --run cse_dbg --double`).

1. `bash scripts/make_colab_bundle.sh table2_ckpt_f0.10_s13` writes
   `colab/xcba_bundle_table2_ckpt_f0.10_s13.zip` (about 90 MB).
2. Upload it to Google Drive in a folder `xcba/`, open `colab/train_dgi_colab.ipynb` in Colab,
   choose a T4 GPU runtime and *Run all*. A dropped session resumes from Drive.
3. Download `dgi_colab.pt`, `train_log.csv` and `run_info.json` into
   `outputs/table2_ckpt_f0.10_s13/`, then embed and classify with the retrained encoder:

```bash
docker compose run --rm lab python src/run.py --name table2_ckpt_f0.10_s13 \
    --csv data/NF-CSE-CIC-IDS2018-v2.csv --frac 0.10 --seed 13 \
    --ckpt outputs/table2_ckpt_f0.10_s13/dgi_colab.pt --stages embed,classify \
    --models catboost,lightgbm,xgboost --train-dedup --tag _retrained
```

**Pitfall experiments (Part B).** Hypotheses are in `docs/HYPOTHESES.md` (committed
before any test ran). Each test changes one thing relative to the reproduction:

| Test | How it differs from the reproduction | Command |
|---|---|---|
| H1 raw features (P6) | CatBoost on the 39 flow features, no GNN | `python experiments/partb.py raw` |
| H2 IP-pair lookup (P4) | majority label of the same IP pair in training, no model | `python experiments/partb.py lookup` |
| H3 pair-disjoint split (P4) | `run.py --split pair` instead of the random split | via `scripts/partb.sh` |
| H4 validation selection (P5) | `run.py --select val` for the Anomal-E baselines | via `scripts/partb.sh` |
| H5 per-attack DR (P7) | per-class detection rates, no pipeline change | `python experiments/partb.py perclass` |
| H6 base rate (P8) | attack test flows subsampled to 1% and 0.1% | `python experiments/partb.py baserate` |

Run everything (needs the three Table II runs, about 2.5 hours):

```bash
docker compose run --rm lab bash scripts/partb.sh
```

Results and verdicts: `docs/analysis/PARTB_RESULTS.md`. The exploratory follow-up on the
pair-disjoint runs: `python experiments/partb.py perclass --runs "partb_pair_f0.10_s*" --suffix _pair`
(and the same with `baserate`).

**Explainers (Figs. 2 and 3).** Both need a run with `prep.joblib`; we use a 2% run
(deviation D8):

```bash
docker compose run --rm lab python experiments/xai_check.py --run eq_f02_s13   # sanity check
docker compose run --rm lab python src/run.py --name eq_f02_s13 --csv data/NF-CSE-CIC-IDS2018-v2.csv \
    --frac 0.02 --seed 13 --ckpt outputs/best_dgi.pkl --stages embed --tag _fig3
docker compose run --rm lab python experiments/fig3.py --run eq_f02_s13        # Fig. 3, ~30 min
```

Write-ups: `docs/analysis/XAI_CHECK.md`, `docs/analysis/FIG3.md`. Part C (revised claims):
`docs/analysis/PARTC.md`.

**Presentation demo.** `experiments/demo.py` replays four audit results in about 15 seconds from the
saved outputs of seed 13 (X-CBA metrics, IP-pair lookup, precision at low attack rates, explainer
check on a small graph); `--pause` waits for Enter between steps. Saved output:
`docs/report/demo_output.txt`.

```bash
docker compose run --rm lab python experiments/demo.py --pause
```

**Report and slides.** `scripts/report_figures.py` draws the report figures from `results/` into
`results/figures/` (run it in the container). `scripts/build_report.py` and
`scripts/build_slides.py` then write `docs/report/X-CBA_reproduction_report.docx` and
`docs/report/X-CBA_presentation.pptx`; they need `python-docx` and `python-pptx` on the host:

```bash
docker compose run --rm lab python scripts/report_figures.py
python3 -m pip install --target ~/.cache/xcba-docs python-docx==1.1.2 python-pptx==1.0.2
PYTHONPATH=~/.cache/xcba-docs python3 scripts/build_report.py
PYTHONPATH=~/.cache/xcba-docs python3 scripts/build_slides.py
```

## Reproducibility notes

- Seeds are fixed (`--seed`, default 13; `PYTHONHASHSEED=13`).
- Our dataset copy is truncated (17.1M of 18.9M flows); see `docs/DEVIATIONS.md`, D1.
- Every departure from the paper and the authors' code is in `docs/DEVIATIONS.md`.

## License

GPL-3.0, as the authors' code it is derived from.
