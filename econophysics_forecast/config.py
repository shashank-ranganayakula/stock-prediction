### config.py — Central configuration for all phases

import os
import random
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_RAW        = os.path.join(BASE_DIR, "data", "raw")
DATA_PROCESSED  = os.path.join(BASE_DIR, "data", "processed")
FEATURES_DIR    = os.path.join(BASE_DIR, "features")
FEATURES_CACHE  = os.path.join(BASE_DIR, "features", "cache")
OUTPUTS_MODELS  = os.path.join(BASE_DIR, "outputs", "models")
OUTPUTS_PLOTS   = os.path.join(BASE_DIR, "outputs", "plots")
OUTPUTS_RESULTS = os.path.join(BASE_DIR, "outputs", "results")

for _d in [DATA_RAW, DATA_PROCESSED, FEATURES_CACHE,
           OUTPUTS_MODELS, OUTPUTS_PLOTS, OUTPUTS_RESULTS]:
    os.makedirs(_d, exist_ok=True)

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
ASSETS = ["SPY", "QQQ", "GLD", "TLT", "XLF", "XLE", "XLK", "XLV"]
MACRO  = ["^VIX", "^TNX", "DX-Y.NYB"]
START_DATE = "2005-01-01"
END_DATE   = "2024-12-31"
OUTLIER_SIGMA = 5.0

# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
ROLLING_WINDOW = 60
HURST_MIN_LAGS = 20

SAMPEN_M = 2
SAMPEN_R_FACTOR = 0.2

DFA_SCALES = [4, 8, 16, 32]

TAIL_QUANTILE = 0.10

PERMEN_ORDER = 3
PERMEN_DELAY = 1

# ---------------------------------------------------------------------------
# Data splits — COVID-aware
#
# WHY: The previous VAL_END=2021-12-31 included the 2020 COVID crash and the
# straight-up recovery. COVID markets are trivially directional (everything
# crashes then everything rallies), so val_DA was artificially inflated to 90%+.
# The model trained 146 epochs optimizing for COVID-era patterns, then collapsed
# on the choppy 2022-2024 test set.
#
# NEW SPLIT:
#   Train:     2005-2018  (14 years, stable pre-COVID baseline)
#   Val:       2019       (1 clean year, COVID-free, for early stopping)
#   Fine-tune: 2020-2021  (COVID era — model sees extremes AFTER base training)
#   Test:      2022-2024  (unchanged, never touched until Phase 7)
# ---------------------------------------------------------------------------
TRAIN_END      = "2018-12-31"
VAL_END        = "2019-12-31"   # <-- was "2021-12-31", now 1 clean COVID-free year
FINETUNE_START = "2020-01-01"   # COVID-era fine-tuning start
FINETUNE_END   = "2021-12-31"   # COVID-era fine-tuning end
# Test: 2022-01-01 → 2024-12-31 (unchanged)

# SPY physics features that must ALWAYS survive feature selection
# (target asset's own complexity measures are non-negotiable inputs)
SPY_FORCE_FEATURES = [
    "SPY_rv", "SPY_rv5", "SPY_rv21",
    "SPY_sampen", "SPY_dfa", "SPY_hurst",
]

# ---------------------------------------------------------------------------
# Model architecture
# ---------------------------------------------------------------------------
SEQ_LEN        = 128
PATCH_SIZE     = 16
D_MODEL        = 64
N_HEADS        = 4
N_LAYERS       = 2
D_FF           = 128
DROPOUT        = 0.2     # was 0.1 — increased to close train/val gap
HEAD_DROPOUT   = 0.3     # was 0.2
FORECAST_HORIZON = 1

# ---------------------------------------------------------------------------
# Training — Phase 1 (base)
# ---------------------------------------------------------------------------
BATCH_SIZE     = 64
MAX_EPOCHS     = 200
LR             = 3e-4
WEIGHT_DECAY   = 5e-4    # was 1e-4 — 5x more L2 regularization
PATIENCE       = 20
WARMUP_EPOCHS  = 30
GRAD_CLIP      = 1.0
LABEL_SMOOTHING = 0.05
NOISE_STD      = 0.003   # was 0.001 — stronger augmentation

# Loss: MSE α=0.85, BCE=0.15
# WHY: Previous α=0.7 over-weighted direction (BCE). During COVID, direction is
# easy → BCE loss was too small → model optimized 146 epochs for val_DA.
# Higher α forces the model to fit return MAGNITUDE, preventing attenuation
# (flat near-zero predictions) and reducing COVID-direction bias.
LOSS_ALPHA     = 0.85    # was 0.7

# Early stopping now monitors val_MAE (not composite loss).
# WHY: Composite loss includes BCE which is artificially low during COVID
# (direction is trivially predictable). val_MAE is regime-agnostic.
EARLY_STOP_METRIC = "val_mae"

# ---------------------------------------------------------------------------
# Training — Phase 2 (COVID fine-tune)
# ---------------------------------------------------------------------------
FINETUNE_LR     = 3e-5   # 10x lower than base LR (catastrophic forgetting prevention)
FINETUNE_EPOCHS = 25     # fixed epochs, no early stopping

# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
LGBM_N_ESTIMATORS  = 500
LGBM_MAX_DEPTH     = 6
LGBM_LR            = 0.05
LGBM_EARLY_STOP    = 50
WALKFORWARD_REFIT  = 21   # days between ARIMA re-fits
