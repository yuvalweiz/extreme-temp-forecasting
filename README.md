# Long-term Forecasting of Regional Temperature Extremes

Code, data recipes, released per-sample predictions, and reproduction scripts for the paper

> Yuval Weizman and Mark Last. *Long-term Forecasting of Regional Temperature Extremes.*
> Ben-Gurion University of the Negev. Submitted to Data Mining and Knowledge Discovery.

The repository covers the complete pipeline: instructions for downloading the raw IMS
observations, preprocessing, frame generation, training, baselines, and the evaluation that
regenerates every reported table.

**Abstract.** Long-term forecasts of extreme temperatures are essential for electricity demand
estimation and other planning purposes, yet they remain challenging because daily weather is
hardly predictable beyond two weeks frame. We present a novel approach that forecasts monthly
distribution of temperature extremes from learned maps of a weather-station network. We predict
the extreme temperatures for the 1st, 3rd, 7th, and 15th hottest or coldest day of the next 30
days, from the peak to the half-month level. A lightweight attention network turns station
measurements into daily maps capturing topographic temperature gradients, ConvNeXt-Tiny (an
image encoder pretrained on ImageNet) encodes each map, and a compact Temporal Fusion
Transformer variant predicts all four targets. Both tasks share one extreme-aware loss, which
includes plain mean absolute error (MAE) as a special case. On 20 years of weather-station data
from three regions in Israel, spanning from Mediterranean to desert climates, our method has a
lower MAE than all seven baselines on predicting the hottest and the coldest day temperatures.
Compared with Prophet and SARIMAX, it reduces the hottest-day MAE from about 4.69°C to 1.82°C
(p<0.001) and the coldest-day MAE from 1.80–1.88°C to 1.35°C (p≤0.012). It significantly
outperforms the state-of-the-art foundation models TimesFM and Moirai in every region (p≤0.001)
and the strongest baseline, the seasonal naive, by 31% and 16%. Two ablations given the same
station values in a tabular format, without maps, have a higher MAE in every region. It is
efficient: it runs in milliseconds.

**Main results (test set 2021 to 2025).** Under strict chronological backtesting (over 230
forecast points per region and target type), ConvNeXtTiny-TFT reduces the hottest-day MAE
from about 4.69 °C for Prophet and SARIMAX to 1.82 °C, and the coldest-day MAE from between
1.80 and 1.88 °C to 1.35 °C, confirmed at p ≤ 0.012 by date-blocked region-pooled bootstrap
tests in both seasons (p < 0.001 in summer). The proposed pipeline or its kernel variant has
the lowest anchor MAE in every region and season. Against information-matched per-station
ablations (the identical station values without spatial arrangement), the spatial pipeline is
the most accurate on every anchor target in both seasons and every region over the full test
set, significantly so against the Tab-LSTM ablation in region-pooled coldest-day comparisons
(p = 0.002).

---

## 1. Environment

```bash
conda create -n exttemp python=3.11 -y && conda activate exttemp
pip install -r requirements.txt          # torch 2.5.1, timm 1.0.24, ... (pinned)
```

* Evaluation runs on **CPU** (seconds to minutes). Training and the foundation-model
  baselines need a CUDA GPU (all paper runs: one RTX 4090, CUDA 12.1).
* The optional TimesFM and Moirai baselines need the extra pinned packages listed at the
  bottom of `requirements.txt`.
* The evaluation and study scripts of § 4.1 and § 4.7 resolve all paths from their own
  location, so they run from any working directory without `PYTHONPATH`. For the other
  commands, run from the repo root with:

```bash
export PYTHONPATH="$PWD/src"
```

## 2. Data

Two environment variables control all data resolution (`src/repo_paths.py` is the
single source of truth, and every script resolves paths through it):

| variable | meaning | default |
|---|---|---|
| `REPO_DATA` | bundled data directory | `<repo>/data` |
| `DATA_ROOT` | root of the large optional data (author layout) | `$HOME` |

### 2.1 Bundled with the repo (git)

* `results/actual_vs_predicted_corrected/{summer,winter}/<Region>/` holds the released
  per-sample prediction files (actual, predicted, residual per test sample) of every model in
  the result tables: the proposed pipeline (`ConvNeXtTiny-TFT-NN`), the kernel variant
  (`ConvNeXtTiny-TFT`), `ConvNeXtTiny-LSTM`, the tabular ablations `Tab-TFT` and `Tab-LSTM`,
  and the reference forecasts (climatology, seasonal naive and persistence). See its `README.md`.
* `results/actual_vs_predicted/` holds the per-sample files of Prophet and SARIMAX, and
  `results/timesfm_*.csv` and `results/moirai_*.csv` hold the foundation-model outputs.
* `experiments_real/nninterp/nninterp.pt` holds the weights of the learned interpolator
  (500 KB).
* `data/dataset_meta/<Region>[_MIN]/` holds the chronological split CSVs (sample dates only)
  and the normalization statistics. The per-sample target values are IMS observations and are
  not included (rebuild them with § 2.3 and § 4.4).
* `data/grid_metadata.npz`, `data/k_values.csv`, `data/stations_meta_data.csv`, and
  `data/features_order.txt` hold the grid and station metadata.
* `data/published_predictions/{Summer,Winter}/` holds the original per-model prediction CSVs
  from which the Prophet and SARIMAX rows of the paper are exported into
  `results/actual_vs_predicted/` (§ 4.6).
* `src/pipeline/{geo_channels.npy, lapse_correction.npy, lapse_norm.npz}` are small
  precomputed model assets (`GEO=1` and `LAPSE=1` work out of the box).

### 2.2 Station-vector datasets (rebuilt from IMS data) and interpolation weights (bundled)

The **station-vector datasets** (`data/stationvec_<Region>/`, `data/stationvec_MIN_<Region>/`)
hold IMS observations, so they are **not** in this repository. Build them from the IMS data
(§ 2.3) with `src/data/build_stationvec.py` (§ 4.4). The **interpolation weight matrices**
(`data/interp_weights/`, about 110 MB: the elevation-aware kernel `paper_opt`, kriging with
external drift `kriging_ked`, and the IDW and shared-bandwidth variants of the interpolation
study) contain no observations and are bundled. Together they are enough to train the spatial
model with kernel frames (frames are synthesized on the fly as `weights x station-vector`, the
validated equivalent of the frame bank), to build the learned frame bank (§ 3b), and to run the
per-station tabular ablations.

### 2.3 Download the IMS station data (free, manual)

The station observations belong to the Israel Meteorological Service (IMS) and are offered
freely by IMS. We do not redistribute them. To obtain them:

1. Open the IMS meteorological database, https://ims.gov.il/en/data_gov (accept the IMS terms
   of use). IMS datasets are also listed on the Israeli government open-data portal,
   https://data.gov.il/he/datasets/meteorological_service.
2. Download the country-wide archive files `new_isr_gnd_obs_web.csv` (hourly ground
   observations), `new_stn_table_web.csv` (station table), and `new_isr_daily_data_web.csv`
   (daily maximum and minimum) for 2005-01-01 to 2025-06-30, and put them in `data/raw_ims/`
   (expected columns: `data/raw_ims/README.md`).
3. Run `preprocessing/01_Preprocessing_Hourly_Data.ipynb` to produce one daily CSV per station:

```
<DATA_ROOT>/Deep Learning Preprocess/Stations Daily Data 03_08_2025/<STATION_NAME>.csv
```

Those daily CSVs feed everything downstream (station-vector datasets, frames, LOSO, baselines).

### 2.4 Elevation data (SRTM, public domain)

Pixel elevations come from the NASA/USGS Shuttle Radar Topography Mission (SRTM) 1 Arc-Second
Global digital elevation model, which USGS distributes as public domain
(https://doi.org/10.5066/F7PR7TFT, credit: U.S. Geological Survey). The elevation of every grid
pixel is already included in `data/grid_metadata.npz`, so the SRTM tiles are needed only to
rebuild the grid itself. To do so, download the tiles N29E034, N29E035, N30E034, N30E035,
N31E034, N31E035, N32E034, N32E035, N33E034, and N33E035 from USGS EarthExplorer
(https://earthexplorer.usgs.gov, dataset "SRTM 1 Arc-Second Global", BIL format) into
`<DATA_ROOT>/Deep Learning Preprocess/height_data/bil files/` and run
`src/data/rebuild_frames.py`.

The larger inputs used by some author-side scripts live under the same `DATA_ROOT` (see the
`src/repo_paths.py` docstring for the exact layout): the canonical frame datasets (about
10 GB per region) and the on-disk frame banks.

## 3. Pipeline map (raw data to tables)

```
raw IMS export                      data/raw_ims/                        [manual download]
  |   preprocessing/01_Preprocessing_Hourly_Data.ipynb                   [notebook]
  v
per-station daily CSVs              <DATA_ROOT>/.../Stations Daily Data 03_08_2025/
  |   src/data/build_stationvec.py                                       [script, validated]
  |------------------> station-vector datasets   data/stationvec_*       (build, § 4.4)
  |   experiments_real/nninterp/*.py                                     [learned interpolator]
  |------------------> learned frame bank        framebank_nn/           (regenerable)
  |   src/pipeline/compute_interp_weights.py                             [script, ~1 min CPU]
  |------------------> kernel weights            data/interp_weights/    (bundled)
  |   preprocessing/02_Frames_and_Grid_Preprocess_with_height_V2.ipynb   [notebook]
  |   (script equivalent: src/data/rebuild_frames.py)
  \------------------> kernel frame banks        (optional, training does NOT need them)

train    python -m pipeline.train   (env-driven, see § 4.2)
  \------------------> runs/<run>/preds_{val,test}[_topk].csv + meta.json

evaluate src/eval/rebuild_manuscript_tables.py + experiments_real/significance_featured_v3.py
         + experiments_real/pooled_jointdate.py
  \------------------> every cell of the paper's result and significance tables
```

### 3b. Learned station-to-grid interpolation

The learned interpolator is a light attention network that estimates the value of each
feature at any query location from that day's station observations (about 120k parameters,
one network for all 9 features). Its weights and all normalization statistics are fitted
**only on training-period days**, so the time split is preserved by construction. The fitted
network is versioned in this repo (`experiments_real/nninterp/nninterp.pt`) for exact
reproduction, and the scripts regenerate everything from the station vectors (§ 4.4):

```bash
cd experiments_real/nninterp
python build_daily_sv.py       # daily station matrix + train-period norm stats (~1 min)
python train_nninterp.py       # trains the interpolation network (~10 min GPU, overwrites
                               #   nninterp.pt) + prints the LOSO test-period MAE
                               #   (paper: 1.044 °C vs 1.183 °C for the kernel)
python grouped_cv_nninterp.py  # station-grouped five-fold cross-validation (paper: 1.14 °C)
python gen_nn_bank.py          # writes the full daily frame bank ../framebank_nn/ (~15 min)
```

Training the forecaster on the learned frames uses the training command of § 4.2 plus:

```bash
FRAMEBANK=<...>/framebank_nn FRAMEBANK_NS=<...>/framebank_nn/norm_stats_x.npz \
CACHE=0 WINDOW=180 python -m pipeline.train ...   # rest identical
```

## 4. Quickstart

### 4.1 Reproduce the paper's tables (CPU, repo only)

```bash
# every cell of the anchor and soft-target result tables, recomputed from the released
# per-sample prediction files and checked against the printed values (exits non-zero on
# any mismatch)
python src/eval/rebuild_manuscript_tables.py
# per-region moving-block bootstrap + Holm correction behind the significance table
python experiments_real/significance_featured_v3.py   # -> experiments_real/final_tables/
# region-pooled p-values (dates resampled jointly across the three regions)
python experiments_real/pooled_jointdate.py           # -> experiments_real/pooled_jointdate.csv
```

The bootstrap and the Holm correction are implemented with NumPy in `src/eval/eval_lib.py`
(`moving_block_bootstrap`, `holm_bonferroni`, B = 10,000, block length 4, two-sided).
If `results/actual_vs_predicted/` is missing, `rebuild_manuscript_tables.py` regenerates it
with `src/eval/export_actual_vs_predicted.py`.

### 4.2 Train the model (GPU)

The defaults of `pipeline.train` (`PUBLISHED` in `src/pipeline/config.py`: Center a2/b1,
Negev a3/b1.5, North-West a1/b0) are per-region loss settings of earlier kernel-frame
models. The final configuration of the paper is set through environment variables:

* hottest day (maximum-temperature task): plain MAE `ALPHA=1 BETA=0`, equal output weights
  (the default), checkpoint score = validation anchor MAE (`SELECT=all`), average of the five
  best epochs (`SAVE_TOPK=5`, written to `preds_*_topk.csv`), `WINDOW=180`, and the
  region-specific `LR_HEAD`, `D_MODEL`, `DROPOUT` selected on the validation set.
* coldest day (minimum-temperature task): `COLD=1 K=1 ALPHA=2 BETA=1` (geometric output
  weights are the cold default), `SELECT=paper`, `SAVE_TOPK=5`, `WINDOW=180`. In this task
  ConvNeXtTiny-LSTM and Tab-LSTM use the single best epoch (`preds_test.csv`).
* the proposed pipeline, ConvNeXtTiny-LSTM, and the two tabular ablation models run the
  seeds 111, 222, 333, 444, and 555, and the predictions of the five runs are averaged. For
  the kernel variant, the anchor and the soft targets are selected separately, and a selected
  configuration can average two models or use the single best epoch.

The exact commands of the reported runs are recorded in `experiments_real/sb_*.sbatch` (the
learned-frame models in `sb_prod_ext_cnn.sbatch`, `sb_p2_nnf.sbatch`, and
`sb_prod_nnwinter.sbatch`, the tabular ablations in `sb_prod_ext_tab.sbatch`,
`sb_std_finals.sbatch`, `sb_stl_full.sbatch`, and `sb_stf_winter_std.sbatch`, and the
validation grid searches in `sb_fair_all.sbatch`, `sb_std_fair.sbatch`, and
`sb_win*.sbatch`). They are records of the author's cluster jobs and contain the author's
absolute paths. The selection scripts record the runs behind every model in the result
tables: `experiments_real/seed_variance_all.py` lists the run set behind every deep-model
row and checks that their average reproduces the released row, and
`experiments_real/deploy_single_nn_summer.py`, `experiments_real/export_avp_nn_tabtft.py`,
and `experiments_real/foldin_avp.py` write the released per-sample files from those runs.
They read the training-run directories (not in git) from `RUNS_ROOT`
(`<RUNS_ROOT>/<Region>_stable/`, `<Region>_tune/`, `<Region>_cold/`).

Kernel frames are synthesized on the fly from the bundled weights and the station vectors
built in § 4.4:

```bash
export PYTHONPATH="$PWD/src"
# smoke test (2 epochs), the full path: synth frames -> ConvNeXt -> TFT -> preds CSVs
REGION=Center RUN_TAG=smoke EPOCHS=2 SEED=111 WARMUP=2 DETERMINISTIC=1 CACHE=0 \
  DATASET_DIR="$PWD/data/stationvec_Center" \
  PAPERW="$PWD/data/interp_weights/paper_opt.npz" \
  CKPT_ROOT="$PWD/runs/Center" \
  python -m pipeline.train

# real run: drop EPOCHS (default 120, patience 30) and run the five seeds 111 to 555
# per-station tabular ablations (612 station values per day, no CNN):
#   Tab-TFT HEAD=temporalfusion, Tab-LSTM HEAD=lstm
REGION=Center RUN_TAG=tab STATIONVEC=1 HEAD=lstm DATASET_DIR="$PWD/data/stationvec_Center" \
  CKPT_ROOT="$PWD/runs/Center" python -m pipeline.train
# coldest-day task:
REGION=Center COLD=1 K=1 ALPHA=2 BETA=1 RUN_TAG=cold DATASET_DIR="$PWD/data/stationvec_MIN_Center" \
  PAPERW="$PWD/data/interp_weights/paper_opt.npz" CKPT_ROOT="$PWD/runs/Center_cold" \
  python -m pipeline.train
```

Each run writes `CKPT_ROOT/<RUN_TAG>__[COLD__]<head>__a<ALPHA>__b<BETA>__s<SEED>/`
with `preds_val.csv`, `preds_test.csv` (+ `preds_*_topk.csv` when `SAVE_TOPK>0`) and
`meta.json` (full config + metrics). Evaluation consumes these CSVs directly.

To train on the canonical disk-frame datasets instead, set `DATA_ROOT=/path/to/data` and drop
`DATASET_DIR` and `PAPERW`.

**Env vars read by `pipeline.train`:**

| var | meaning |
|---|---|
| `REGION` | `Center` \| `Negev` \| `Northwest` (dataset + default loss config) |
| `SEED` `EPOCHS` `PATIENCE` `DROPOUT` `RUN_TAG` `CKPT_ROOT` | standard knobs (120/30/0.1) |
| `ALPHA` `BETA` | direction-aware penalty factor / hinge weight (`ALPHA=1 BETA=0` = plain MAE) |
| `LR_HEAD` `LR_BB` `D_MODEL` | head and backbone learning rates, temporal head width |
| `DATASET_DIR` | dataset dir override (canonical frames, stationvec, or IDW dataset) |
| `PAPERW` | interp-weights `.npz`, synthesizes frames on the fly (+`PAPERW_MASKS/COV/ANOM`) |
| `FRAMEBANK` `FRAMEBANK_NS` | read frames from a daily frame bank (learned interpolation) |
| `STATIONVEC` | `1` = per-station 612-dim tabular ablation (no CNN) |
| `TABULAR` | `1` = region-mean 9-dim tabular control (canonical frame dataset only) |
| `COLD` + `K` | coldest-day task (geometric output weights, p10 tail, percentile-k loss) |
| `WINDOW` `TARGETS` `EXTREME_Q` `OUT_WEIGHTS` | history / order-stat ranks / tail q / output weights |
| `HEAD` | `temporalfusion` \| `lstm` \| `patchtst` \| `itransformer` |
| `BACKBONE` `POOL` `SPATIAL_STAGE` `NHEAD` `HEAD_LAYERS` | architecture variants |
| `GEO` `LAPSE` | append static elev/lat/lon channels / lapse-rate-corrected frames |
| `SCHEDULER` `EMA` `NO_WD_NORM` `WARMUP` | optimization variants |
| `SELECT` `SELECT_Q` `SAVE_TOPK` | checkpoint score (+ mean of the k best epochs) |
| `PRETRAINED` | path to an in-domain-pretrained encoder (`pipeline/pretrain_frames.py`) |
| `DETERMINISTIC` | `1` = cudnn deterministic |
| `CACHE` | `1` = RAM-cache samples (default, use `CACHE=0` on small-RAM machines) |
| `HYBRID` `D_SV` `MULTITASK` `DENSE_PRETRAIN` `BACKBONE3D` `TRAINVAL` `FIXED_STOP` `DIAG_TEST` | documented extensions (see `train.py` docstring) |

For input windows other than 180 days on kernel frames, `experiments_real/build_framebank_corr.py`
writes a daily kernel frame bank (`FRAMEBANK_OUT`, default `<repo>/framebank_corr`) that the
`FRAMEBANK` path reads.

### 4.3 Interpolation study (CPU, needs the per-station daily CSVs)

Leave-one-station-out (LOSO) error of the interpolation kernels:

```bash
export PYTHONPATH="$PWD/src"
DATA_ROOT=/path/to/data python src/eval/loso_interpolation.py            # all 9 features
# quick pass (one feature): add LOSO_FEATURES=max_dry_temp
# bandwidth selection on the training period only: LOSO_END=2019-01-28
```

The learned interpolator's LOSO error and its station-grouped cross-validation are printed by
the scripts of § 3b. Kriging weights: `src/pipeline/compute_kriging_weights.py`.

### 4.4 Regenerate datasets and weights (the frame-generation steps)

```bash
export PYTHONPATH="$PWD/src"
# station-vector datasets from the daily CSVs of § 2.3 (run once per region, add COLD=1 for
# the coldest-day datasets), written to data/stationvec_<Region>/ and data/stationvec_MIN_<Region>/
DATA_ROOT=/path/to/data REGION=Center python src/data/build_stationvec.py
# station->grid interpolation weight matrices (bundled already, ~1 min CPU, self-validating)
python src/pipeline/compute_interp_weights.py
# frames / grid: preprocessing/02_...V2.ipynb, script check: src/data/rebuild_frames.py
```

### 4.5 Baselines (optional, extra dependencies)

```bash
export PYTHONPATH="$PWD/src"
DATA_ROOT=/path/to/data REGION=Center python src/baselines/run_sarimax_traj.py   # SARIMAX
DATA_ROOT=/path/to/data REGION=Center python src/baselines/run_prophet_traj.py   # Prophet
# coldest-day task for SARIMAX / Prophet: add TARGET_COL=min_dry_temp
DATA_ROOT=/path/to/data REGION=Center python src/baselines/run_timesfm.py        # TimesFM 2.5 zero-shot
DATA_ROOT=/path/to/data REGION=Center python src/baselines/run_moirai.py         # Moirai-1.1-R zero-shot
DATA_ROOT=/path/to/data python src/baselines/run_reference_forecasts.py         # climatology + seasonal naive + persistence
```

All baselines operate on the regional daily series built by `src/baselines/series.py`.
Every baseline produces a 30-day daily forecast, which is reduced to the targets by the same
reduction used to construct the labels: the predicted series is sorted (descending for
maxima, ascending for minima) and the values at ranks 1, 3, 7, and 15 (indices
`[0,2,6,14]`) are taken as the predicted p1, p3, p7, and p15. The same evaluation code then
scores every model. The tabular ablations are trained with `pipeline.train` (§ 4.2).

### 4.6 Additional evaluation scripts

```bash
export PYTHONPATH="$PWD/src"
python src/eval/export_actual_vs_predicted.py   # data/published_predictions -> results/actual_vs_predicted/
python src/eval/dataset_stats.py                # dataset summary -> results/dataset_stats.md
python experiments_real/gen_residual_plot_nn_v2.py   # residual figure -> results/figures/
python experiments_real/gen_pred_panels_nn_v2.py     # anchor predicted-vs-actual panels
python experiments_real/gen_pred_panels_soft_nn.py   # soft-target predicted-vs-actual panels
```

### 4.7 Tuning studies on the validation set

* **Averaging of the best epochs** (§ 4.5 of the paper):
  `python experiments_real/selection_recipes_valonly_currency.py` picks epochs on one half of
  the validation period and scores them on the other half, in both directions, for the twelve
  Center maximum-temperature validation curves in `experiments_real/Center_diag/`. It prints
  that averaging the five best epochs beats the single best epoch in 19 of 24 comparisons
  when epochs are ranked by S_val (mean regret 0.45 vs 0.68 °C) and in 21 of 24 when they are
  ranked by plain validation MAE (0.31 vs 0.47 °C). No test rows are read.
  `python experiments_real/selection_recipes_valonly.py` compares 17 selection rules under
  the same protocol (`experiments_real/selection_recipes_valonly.csv`).
* **Per-seed spread** (seed table of the paper): `experiments_real/seed_variance_all.py`
  (output `experiments_real/seed_variance_all.csv`) reads the per-seed prediction files of the
  training runs from `RUNS_ROOT`, which are not in git.

## 5. Repository layout

```
README.md  LICENSE  requirements.txt
preprocessing/                # raw IMS -> daily CSVs -> grid/frames (original notebooks + README)
src/
  repo_paths.py               # central path resolution (REPO_DATA / DATA_ROOT)
  pipeline/                   # training pipeline
    train.py                  #   entry point: python -m pipeline.train (env-driven)
    config.py  data.py  model.py  loss.py  metrics.py
    compute_interp_weights.py #   station->grid weight matrices (PAPERW inputs)
    compute_kriging_weights.py  build_station_masks.py  stack_weights.py
    pretrain_frames.py  compute_lapse.py  build_idw_mmap.py  precompute_cache.py
    geo_channels.npy  lapse_correction.npy  lapse_norm.npz
  eval/                       # evaluation (rebuild_manuscript_tables.py, eval_lib.py, LOSO, ...)
  baselines/                  # SARIMAX, Prophet, TimesFM, Moirai, reference forecasts
  data/                       # interpolation kernels + dataset/frame builders
experiments_real/             # learned interpolator (nninterp/), significance, selection and
                              #   tuning-study scripts, figure scripts, launch scripts of the
                              #   reported runs (sb_*.sbatch)
data/                         # bundled metadata and weights (see § 2)
results/                      # released per-sample predictions, baseline outputs, tables
```

## 6. Validation status

* `rebuild_manuscript_tables.py` recomputes every cell of the anchor and soft-target result
  tables from the released per-sample prediction files and matches the printed values (0
  mismatches).
* `significance_featured_v3.py` and `pooled_jointdate.py` regenerate the per-region and
  region-pooled bootstrap results behind the significance table and the reported p-values.
* `series.py` (baseline harness) reproduces the paper's targets exactly.
* `build_stationvec.py` regenerates the station-vector datasets from the daily CSVs; the
  author's datasets were reproduced to float32 precision (max|dX| ~ 7e-5, y exact).
* `compute_interp_weights.py` self-validates (row-stochasticity, elevation spot checks).
* Selection protocol: configurations and epochs are chosen on **validation only**, and the
  test set is used only to report results. Splits are chronological, and the extreme threshold
  comes from the training split only.

## 7. Notes for replicators

* **The IMS data is downloaded manually.** IMS offers the data freely through its own portal, so
  we do not redistribute the raw export, the per-station daily CSVs, or the station-vector
  datasets (§ 2.3). The released per-sample prediction files are enough to reproduce the
  paper's tables.
* **The preprocessing notebooks are provenance copies.** They document (and performed) the
  raw-to-daily and frame-generation steps and contain the author's local paths, so edit the
  path variables before re-executing. Their scripted equivalents (`build_stationvec.py`,
  `rebuild_frames.py`, `compute_interp_weights.py`) are path-parameterized and tested.
* **The canonical frame datasets (about 10 GB per region) and the forecaster checkpoints** are
  not in git. Training runs without them through on-the-fly frame synthesis (`PAPERW`) or a
  regenerated frame bank (`FRAMEBANK`).
* **Foundation-model baselines** download large pretrained weights from Hugging Face on
  first run. Their outputs are bundled in `results/`, so the tables do not depend on
  rerunning them.

## 8. License and citation

MIT, see `LICENSE`.

```bibtex
@article{weizman2026longterm,
  title   = {Long-term Forecasting of Regional Temperature Extremes},
  author  = {Weizman, Yuval and Last, Mark},
  journal = {Data Mining and Knowledge Discovery},
  note    = {Submitted},
  year    = {2026}
}
```
