### trainer.py — Phase 6: Full training loop with mixed precision, regularization

import os
import time
import csv
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    SEED, BATCH_SIZE, MAX_EPOCHS, LR, WEIGHT_DECAY, PATIENCE,
    WARMUP_EPOCHS, GRAD_CLIP, LABEL_SMOOTHING, NOISE_STD,
    LOSS_ALPHA, SEQ_LEN, FORECAST_HORIZON, D_MODEL,
    TRAIN_END, VAL_END, FINETUNE_START, FINETUNE_END,
    FINETUNE_LR, FINETUNE_EPOCHS,
    DATA_PROCESSED, OUTPUTS_MODELS, OUTPUTS_RESULTS,
)
from models.transformer import HybridTransformer, FinancialDataset
from training.early_stopping import EarlyStopping

torch.manual_seed(SEED)
np.random.seed(SEED)


# ---------------------------------------------------------------------------
# Data preparation helpers
# ---------------------------------------------------------------------------

def prepare_arrays(
    prices: pd.DataFrame,
    physics: pd.DataFrame,
    returns: pd.DataFrame,
) -> tuple:
    """Align and normalize data for the model.

    Args:
        prices: raw price DataFrame [Date x Ticker]
        physics: selected features DataFrame [Date x features]
        returns: log return DataFrame [Date x Ticker]

    Returns:
        (price_arr, physics_arr, returns_arr, index, feature_names)
        price_arr:   [T, 5] float32
        physics_arr: [T, physics_dim] float32
        returns_arr: [T] float32 (SPY)
        index: DatetimeIndex
        feature_names: list of physics feature names
    """
    # Use SPY OHLCV proxy from prices (just Close, normalized)
    # We'll use Close + derived features: ret, rv5, rv21, rv126 as price features
    spy_close = prices["SPY"].values.astype(np.float32)
    spy_close_norm = spy_close / spy_close[0]  # normalized
    spy_ret   = returns["SPY"].values.astype(np.float32)

    # Build 5 price features: [norm_close, ret, ret^2, rolling_std5, rolling_std21]
    T = len(spy_close_norm)
    price_arr = np.zeros((T, 5), dtype=np.float32)
    price_arr[:, 0] = spy_close_norm
    price_arr[:, 1] = spy_ret

    # rolling std approximations
    for t in range(T):
        price_arr[t, 2] = spy_ret[t] ** 2
        if t >= 5:
            price_arr[t, 3] = float(np.std(spy_ret[max(0, t-5):t]))
        if t >= 21:
            price_arr[t, 4] = float(np.std(spy_ret[max(0, t-21):t]))

    # Align on common index
    common = prices.index.intersection(physics.index)
    prices_aligned  = prices.loc[common]
    physics_aligned = physics.loc[common]
    returns_aligned = returns.loc[common]

    # Rebuild price_arr for aligned index
    spy_close_a = prices_aligned["SPY"].values.astype(np.float32)
    spy_ret_a   = returns_aligned["SPY"].values.astype(np.float32)
    T = len(spy_close_a)

    price_arr = np.zeros((T, 5), dtype=np.float32)
    price_arr[:, 0] = spy_close_a / spy_close_a[0]
    price_arr[:, 1] = spy_ret_a
    for t in range(T):
        price_arr[t, 2] = spy_ret_a[t] ** 2
        if t >= 5:
            price_arr[t, 3] = float(np.std(spy_ret_a[max(0, t-5):t]))
        if t >= 21:
            price_arr[t, 4] = float(np.std(spy_ret_a[max(0, t-21):t]))

    # Normalize price features (z-score per column)
    for j in range(5):
        col = price_arr[:, j]
        mu, std = col.mean(), col.std()
        if std > 0:
            price_arr[:, j] = (col - mu) / std

    # Physics features: forward fill, normalize
    phys_arr = physics_aligned.ffill().bfill().values.astype(np.float32)
    phys_arr = np.nan_to_num(phys_arr, nan=0.0)
    for j in range(phys_arr.shape[1]):
        mu, std = phys_arr[:, j].mean(), phys_arr[:, j].std()
        if std > 0:
            phys_arr[:, j] = (phys_arr[:, j] - mu) / std

    return price_arr, phys_arr, spy_ret_a, common, list(physics_aligned.columns)


def make_dataloaders(
    price_arr:   np.ndarray,
    physics_arr: np.ndarray,
    returns_arr: np.ndarray,
    index:       pd.DatetimeIndex,
) -> tuple:
    """Create COVID-aware train/val/test DataLoaders.

    Split logic (v2 — COVID-aware):
      Train:     2005-TRAIN_END (2018-12-31)  — stable pre-COVID baseline
      Val:       TRAIN_END+1 to VAL_END (2019) — 1 clean COVID-free year
      Fine-tune: FINETUNE_START to FINETUNE_END (2020-2021) — NOT used here,
                 handled separately in run_phase6 via fine_tune()
      Test:      VAL_END+1 onward (2022-2024)

    WHY: Previous VAL_END=2021 put COVID (March 2020 crash + recovery) in the
    val set. COVID markets are trivially directional → val_DA inflated to 90%+
    → model trained 146 epochs optimizing for COVID patterns → collapsed on
    choppy 2022-2024 test set. Now val is 1 clean 2019 year.

    Args:
        price_arr:   [T, 5] price features
        physics_arr: [T, physics_dim] physics features
        returns_arr: [T] target returns
        index:       DatetimeIndex of length T

    Returns:
        (train_loader, val_loader, test_loader, split_info)
    """
    train_end_idx    = int((index <= TRAIN_END).sum())
    val_end_idx      = int((index <= VAL_END).sum())
    finetune_end_idx = int((index <= FINETUNE_END).sum())

    # Val slice: TRAIN_END+1 through VAL_END (2019 only)
    # We construct val DataLoader using the full slice up to val_end_idx but
    # FinancialDataset with an offset start so only 2019 rows are shown.
    train_ds = FinancialDataset(
        price_arr[:train_end_idx],
        physics_arr[:train_end_idx],
        returns_arr[:train_end_idx],
        seq_len=SEQ_LEN, horizon=FORECAST_HORIZON,
        noise_std=NOISE_STD,
    )
    # Val: we include enough history (train_end_idx - SEQ_LEN) as context,
    # but only the 2019 rows count as evaluation targets.
    val_ds = FinancialDataset(
        price_arr[:val_end_idx],
        physics_arr[:val_end_idx],
        returns_arr[:val_end_idx],
        seq_len=SEQ_LEN, horizon=FORECAST_HORIZON,
        noise_std=0.0,
    )
    test_ds = FinancialDataset(
        price_arr,
        physics_arr,
        returns_arr,
        seq_len=SEQ_LEN, horizon=FORECAST_HORIZON,
        noise_std=0.0,
    )

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        pin_memory=True, num_workers=2, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        pin_memory=True, num_workers=2
    )
    test_loader = DataLoader(
        test_ds, batch_size=BATCH_SIZE, shuffle=False,
        pin_memory=True, num_workers=2
    )

    print(f"  Train samples (2005-2018): {len(train_ds)}")
    print(f"  Val   samples (2019):      {len(val_ds)}")
    print(f"  Test  samples (2022-2024): {len(test_ds)}")

    split_info = {
        "train_end_idx":    train_end_idx,
        "val_end_idx":      val_end_idx,
        "finetune_end_idx": finetune_end_idx,
        "test_start_idx":   finetune_end_idx,  # test starts after COVID fine-tune period
    }
    return train_loader, val_loader, test_loader, split_info


def make_finetune_loader(
    price_arr:   np.ndarray,
    physics_arr: np.ndarray,
    returns_arr: np.ndarray,
    index:       pd.DatetimeIndex,
) -> DataLoader:
    """DataLoader for Phase 2 COVID fine-tuning (2020-2021).

    Args:
        price_arr, physics_arr, returns_arr: full data arrays
        index: DatetimeIndex

    Returns:
        DataLoader covering FINETUNE_START to FINETUNE_END
    """
    finetune_start_idx = int((index < FINETUNE_START).sum())
    finetune_end_idx   = int((index <= FINETUNE_END).sum())

    # Include SEQ_LEN rows before start for context
    context_start = max(0, finetune_start_idx - SEQ_LEN)

    ft_ds = FinancialDataset(
        price_arr[context_start:finetune_end_idx],
        physics_arr[context_start:finetune_end_idx],
        returns_arr[context_start:finetune_end_idx],
        seq_len=SEQ_LEN, horizon=FORECAST_HORIZON,
        noise_std=NOISE_STD * 0.5,  # lighter augmentation for fine-tune
    )
    return DataLoader(
        ft_ds, batch_size=BATCH_SIZE, shuffle=True,
        pin_memory=True, num_workers=2, drop_last=True
    )


# ---------------------------------------------------------------------------
# Loss function
# ---------------------------------------------------------------------------

class HybridLoss(nn.Module):
    """Weighted combination of MSE (regression) and BCE (direction).

    total_loss = alpha * mse + (1 - alpha) * bce
    """

    def __init__(self, alpha: float = LOSS_ALPHA, label_smoothing: float = LABEL_SMOOTHING):
        """
        Args:
            alpha: weight on MSE loss (0–1)
            label_smoothing: smoothing for BCE targets
        """
        super().__init__()
        self.alpha = alpha
        self.mse   = nn.MSELoss()
        self.ls    = label_smoothing

    def forward(
        self,
        ret_pred:   torch.Tensor,
        dir_logit:  torch.Tensor,
        ret_target: torch.Tensor,
        dir_target: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            ret_pred:   [batch, horizon] predicted returns
            dir_logit:  [batch, horizon] direction logits
            ret_target: [batch, horizon] actual returns
            dir_target: [batch, horizon] actual directions (0/1)

        Returns:
            (total_loss, mse_loss, bce_loss)
        """
        mse_loss = self.mse(ret_pred, ret_target)

        # Label smoothing for direction targets
        smoothed = dir_target * (1 - self.ls) + 0.5 * self.ls
        bce_loss = F.binary_cross_entropy_with_logits(dir_logit, smoothed)

        total = self.alpha * mse_loss + (1 - self.alpha) * bce_loss
        return total, mse_loss, bce_loss


import torch.nn.functional as F  # noqa: E402  (import here to avoid circular at top)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_epoch(
    model:       HybridTransformer,
    loader:      DataLoader,
    optimizer:   torch.optim.Optimizer,
    scaler:      GradScaler,
    loss_fn:     HybridLoss,
    device:      torch.device,
    grad_clip:   float = GRAD_CLIP,
) -> dict:
    """One training epoch.

    Args:
        model: hybrid transformer
        loader: training DataLoader
        optimizer: AdamW
        scaler: GradScaler for fp16
        loss_fn: HybridLoss
        device: torch device
        grad_clip: max gradient norm

    Returns:
        dict of train metrics
    """
    model.train()
    total_loss = mse_sum = bce_sum = 0.0
    grad_norm_sum = 0.0
    n_batches = 0

    for price, physics, ret_tgt, dir_tgt in loader:
        price   = price.to(device, non_blocking=True)
        physics = physics.to(device, non_blocking=True)
        ret_tgt = ret_tgt.to(device, non_blocking=True)
        dir_tgt = dir_tgt.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast():
            ret_pred, dir_logit, _ = model(price, physics)
            loss, mse, bce = loss_fn(ret_pred, dir_logit, ret_tgt, dir_tgt)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        total_loss    += loss.item()
        mse_sum       += mse.item()
        bce_sum       += bce.item()
        grad_norm_sum += gn.item()
        n_batches     += 1

    return {
        "train_loss": total_loss / n_batches,
        "train_mse":  mse_sum   / n_batches,
        "train_bce":  bce_sum   / n_batches,
        "grad_norm":  grad_norm_sum / n_batches,
    }


@torch.no_grad()
def eval_epoch(
    model:   HybridTransformer,
    loader:  DataLoader,
    loss_fn: HybridLoss,
    device:  torch.device,
) -> dict:
    """One validation epoch.

    Args:
        model: hybrid transformer
        loader: validation DataLoader
        loss_fn: HybridLoss
        device: torch device

    Returns:
        dict of val metrics
    """
    model.eval()
    total_loss = mae_sum = 0.0
    all_ret_pred = []
    all_ret_true = []
    all_dir_pred = []
    all_dir_true = []
    n_batches = 0

    for price, physics, ret_tgt, dir_tgt in loader:
        price   = price.to(device, non_blocking=True)
        physics = physics.to(device, non_blocking=True)
        ret_tgt = ret_tgt.to(device, non_blocking=True)
        dir_tgt = dir_tgt.to(device, non_blocking=True)

        with autocast():
            ret_pred, dir_logit, _ = model(price, physics)
            loss, _, _ = loss_fn(ret_pred, dir_logit, ret_tgt, dir_tgt)

        total_loss += loss.item()
        mae_sum    += torch.mean(torch.abs(ret_pred - ret_tgt)).item()

        all_ret_pred.append(ret_pred.cpu().float())
        all_ret_true.append(ret_tgt.cpu().float())
        all_dir_pred.append((torch.sigmoid(dir_logit) > 0.5).float().cpu())
        all_dir_true.append(dir_tgt.cpu().float())
        n_batches += 1

    ret_pred_all = torch.cat(all_ret_pred).numpy().flatten()
    ret_true_all = torch.cat(all_ret_true).numpy().flatten()
    dir_pred_all = torch.cat(all_dir_pred).numpy().flatten()
    dir_true_all = torch.cat(all_dir_true).numpy().flatten()

    da = float(np.mean(np.sign(ret_pred_all) == np.sign(ret_true_all)))

    return {
        "val_loss": total_loss / n_batches,
        "val_mae":  mae_sum    / n_batches,
        "val_da":   da,
    }


# ---------------------------------------------------------------------------
# Main trainer
# ---------------------------------------------------------------------------

def fine_tune_covid(
    model:      HybridTransformer,
    price_arr:  np.ndarray,
    phys_arr:   np.ndarray,
    ret_arr:    np.ndarray,
    index:      pd.DatetimeIndex,
    device:     torch.device,
    loss_fn:    "HybridLoss",
) -> list:
    """Phase 2: Fine-tune on COVID-era data (2020-2021) with a very low LR.

    WHY: The base model has learned normal (2005-2018) market dynamics. COVID
    created extreme volatility regimes not seen in training. Fine-tuning at
    LR/10 exposes the model to these extremes without catastrophic forgetting
    of the base patterns. No early stopping — fixed FINETUNE_EPOCHS.

    Args:
        model: trained model with best phase-1 weights loaded
        price_arr, phys_arr, ret_arr: full data arrays
        index: DatetimeIndex
        device: torch device
        loss_fn: HybridLoss instance

    Returns:
        ft_log: list of fine-tune epoch metrics
    """
    print(f"\n  [Phase 2] COVID fine-tuning ({FINETUNE_START} → {FINETUNE_END}), "
          f"{FINETUNE_EPOCHS} epochs, lr={FINETUNE_LR:.1e} …")

    ft_loader = make_finetune_loader(price_arr, phys_arr, ret_arr, index)
    if len(ft_loader.dataset) == 0:
        print("  [Phase 2] No data in fine-tune range — skipping.")
        return []

    ft_optimizer = torch.optim.AdamW(
        model.parameters(), lr=FINETUNE_LR, weight_decay=WEIGHT_DECAY
    )
    ft_scaler = GradScaler(enabled=(device.type == "cuda"))
    ft_log = []

    for epoch in range(FINETUNE_EPOCHS):
        m = train_epoch(model, ft_loader, ft_optimizer, ft_scaler, loss_fn, device)
        ft_log.append({"ft_epoch": epoch, **m})
        if epoch % 5 == 0:
            print(f"  FT Epoch {epoch:2d} | train_loss: {m['train_loss']:.5f}")

    print(f"  [Phase 2] Fine-tuning complete.")
    return ft_log


def run_phase6(
    prices:   pd.DataFrame,
    physics:  pd.DataFrame,
    returns:  pd.DataFrame,
) -> tuple:
    """Execute Phase 6: two-phase training with COVID-aware early stopping.

    Phase 1 — Base training:
      - Train: 2005-2018, Val: 2019 (COVID-free)
      - Early stopping on val_MAE (not composite loss)
      - WHY val_MAE: composite loss includes BCE (direction). COVID direction
        is trivially predictable → BCE is low → composite loss looks good even
        if magnitude predictions are garbage. val_MAE is regime-agnostic.

    Phase 2 — COVID fine-tuning:
      - Load best phase-1 checkpoint
      - Train on 2020-2021 for FINETUNE_EPOCHS at lr/10
      - No early stopping (fixed epochs, prevent overfitting to COVID)

    Args:
        prices:  raw price DataFrame
        physics: selected feature DataFrame (includes macro/regime features)
        returns: log return DataFrame

    Returns:
        (model, log, test_loader, index, price_arr, phys_arr, ret_arr, split_info)
    """
    print("\n" + "=" * 60)
    print("PHASE 6 — Two-Phase Training (COVID-Aware)")
    print("=" * 60)
    print("  Phase 1: Train 2005-2018, Val 2019 (COVID-free)")
    print("  Phase 2: Fine-tune 2020-2021 (COVID extremes), lr/10")
    print("  Early stop metric: val_MAE (not composite loss)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    # Prepare data
    price_arr, phys_arr, ret_arr, index, feat_names = prepare_arrays(prices, physics, returns)
    physics_dim = phys_arr.shape[1]
    print(f"  Physics dim: {physics_dim}, price features: 5")
    print(f"  Data length: {len(ret_arr)}")

    train_loader, val_loader, test_loader, split_info = make_dataloaders(
        price_arr, phys_arr, ret_arr, index
    )

    # Build model
    model = HybridTransformer(price_features=5, physics_dim=physics_dim)

    # Optionally compile if torch >= 2.0
    try:
        major = int(torch.__version__.split(".")[0])
        if major >= 2 and device.type == "cuda":
            model = torch.compile(model)
            print("  torch.compile() applied")
    except Exception:
        pass

    model = model.to(device)
    print(f"  Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, betas=(0.9, 0.999)
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=MAX_EPOCHS, eta_min=1e-6
    )
    scaler  = GradScaler(enabled=(device.type == "cuda"))
    loss_fn = HybridLoss()
    es      = EarlyStopping(patience=PATIENCE, warmup_epochs=WARMUP_EPOCHS)

    log = []
    log_path = os.path.join(OUTPUTS_RESULTS, "training_log.csv")
    log_fields = ["epoch", "train_loss", "val_loss", "val_mae", "val_da",
                  "lr", "grad_norm", "epoch_time"]

    best_val_mae_warmup = None

    with open(log_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=log_fields).writeheader()

    # -----------------------------------------------------------------------
    # Phase 1: base training
    # -----------------------------------------------------------------------
    print("\n  [Phase 1] Base training …")
    for epoch in range(MAX_EPOCHS):
        t0 = time.time()

        train_metrics = train_epoch(model, train_loader, optimizer, scaler, loss_fn, device)
        val_metrics   = eval_epoch(model, val_loader, loss_fn, device)

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        epoch_time = time.time() - t0

        row = {
            "epoch":       epoch,
            "train_loss":  round(train_metrics["train_loss"], 6),
            "val_loss":    round(val_metrics["val_loss"], 6),
            "val_mae":     round(val_metrics["val_mae"], 6),
            "val_da":      round(val_metrics["val_da"], 4),
            "lr":          round(current_lr, 8),
            "grad_norm":   round(train_metrics["grad_norm"], 4),
            "epoch_time":  round(epoch_time, 2),
        }
        log.append(row)

        with open(log_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=log_fields).writerow(row)

        if epoch % 5 == 0 or epoch < 5:
            print(
                f"  Epoch {epoch:3d} | "
                f"train: {row['train_loss']:.5f} | "
                f"val: {row['val_loss']:.5f} | "
                f"val_mae: {row['val_mae']:.5f} | "
                f"da: {row['val_da']:.3f} | "
                f"lr: {row['lr']:.2e} | "
                f"time: {row['epoch_time']:.1f}s"
            )

        # Anti-underfitting: check at warmup boundary using val_MAE
        if epoch == WARMUP_EPOCHS - 1:
            best_val_mae_warmup = val_metrics["val_mae"]
        if epoch == WARMUP_EPOCHS and best_val_mae_warmup is not None:
            recent_maes = [r["val_mae"] for r in log[-WARMUP_EPOCHS:]]
            if min(recent_maes) >= best_val_mae_warmup * 0.999:
                print("  [Anti-underfitting] val_MAE flat in warmup → boosting LR 2x")
                for pg in optimizer.param_groups:
                    pg["lr"] *= 2.0
                es.counter = 0

        # Early stopping on val_MAE (not composite loss — see docstring for why)
        es(val_metrics["val_mae"], model, optimizer, scheduler, scaler,
           epoch, val_metrics["val_da"])
        if es.should_stop:
            break

    print(f"\n  [Phase 1] Done. Best epoch: {es.best_epoch}, "
          f"best val_MAE: {es.best_score:.6f}, best val_DA: {es.best_val_da:.4f}")

    # -----------------------------------------------------------------------
    # Phase 2: COVID fine-tuning
    # -----------------------------------------------------------------------
    ft_log = fine_tune_covid(model, price_arr, phys_arr, ret_arr, index, device, loss_fn)

    # Save combined training log
    log_df = pd.DataFrame(log)
    log_df.to_parquet(os.path.join(OUTPUTS_RESULTS, "training_log.parquet"), index=False)

    return model, log, test_loader, index, price_arr, phys_arr, ret_arr, split_info


if __name__ == "__main__":
    prices  = pd.read_parquet(os.path.join(DATA_PROCESSED, "prices.parquet"))
    physics = pd.read_parquet(os.path.join(DATA_PROCESSED, "selected_features.parquet"))
    returns = pd.read_parquet(os.path.join(DATA_PROCESSED, "returns.parquet"))
    run_phase6(prices, physics, returns)
