### evaluator.py — Phase 7: Full evaluation pipeline on test set

import os
import json
import time
import numpy as np
import pandas as pd
import torch
from torch.cuda.amp import autocast

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DATA_PROCESSED, OUTPUTS_PLOTS, OUTPUTS_RESULTS, OUTPUTS_MODELS,
    VAL_END, SEQ_LEN, FORECAST_HORIZON
)
from evaluation.metrics import (
    regression_metrics, classification_metrics, trading_metrics, regime_split
)
from evaluation.visualizations import (
    plot_learning_curves, plot_predictions_vs_actual, plot_residual_analysis,
    plot_rolling_directional_accuracy, plot_regime_performance,
    plot_equity_curves, plot_model_comparison_table, plot_ablation_study,
    plot_attention_heatmap, plot_feature_contribution,
)
from models.transformer import HybridTransformer


# ---------------------------------------------------------------------------
# Inference helper
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_inference(
    model:       HybridTransformer,
    price_arr:   np.ndarray,
    phys_arr:    np.ndarray,
    ret_arr:     np.ndarray,
    device:      torch.device,
    batch_size:  int = 64,
    start_idx:   int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run model inference on a slice of data.

    Args:
        model: trained HybridTransformer
        price_arr: [T, 5] price features
        phys_arr:  [T, physics_dim] physics features
        ret_arr:   [T] target returns
        device: torch device
        batch_size: inference batch size
        start_idx: starting index within arrays (to skip train+val)

    Returns:
        (y_pred, y_true, attn_weights_all, dir_probs)
        y_pred:          [N] predicted returns
        y_true:          [N] actual returns
        attn_weights_all:[N, 1, num_patches] attention weights
        dir_probs:       [N] direction probabilities
    """
    from models.transformer import FinancialDataset
    from torch.utils.data import DataLoader

    # Slice from start_idx onward
    ds = FinancialDataset(
        price_arr[start_idx:],
        phys_arr[start_idx:],
        ret_arr[start_idx:],
        seq_len=SEQ_LEN, horizon=FORECAST_HORIZON, noise_std=0.0,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        pin_memory=(device.type == "cuda"), num_workers=2)

    model.eval()
    all_preds   = []
    all_true    = []
    all_attn    = []
    all_dir_prob = []

    for price, physics, ret_tgt, _ in loader:
        price   = price.to(device, non_blocking=True)
        physics = physics.to(device, non_blocking=True)

        with autocast():
            ret_pred, dir_logit, attn = model(price, physics)

        all_preds.append(ret_pred.cpu().float().numpy())
        all_true.append(ret_tgt.numpy())
        all_attn.append(attn.cpu().float().numpy())
        all_dir_prob.append(torch.sigmoid(dir_logit).cpu().float().numpy())

    y_pred       = np.concatenate(all_preds).flatten()
    y_true       = np.concatenate(all_true).flatten()
    attn_weights = np.concatenate(all_attn, axis=0)
    dir_probs    = np.concatenate(all_dir_prob).flatten()

    torch.cuda.empty_cache()
    return y_pred, y_true, attn_weights, dir_probs


# ---------------------------------------------------------------------------
# Ablation variants
# ---------------------------------------------------------------------------

def run_ablation(
    price_arr:  np.ndarray,
    phys_arr:   np.ndarray,
    ret_arr:    np.ndarray,
    physics_dim: int,
    device:     torch.device,
    split_idx:  int,
    train_time: float,
) -> dict:
    """Train and evaluate 3 ablation variants.

    Args:
        price_arr: full price array
        phys_arr:  full physics array
        ret_arr:   full return array
        physics_dim: physics feature dimension
        device: torch device
        split_idx: test start index
        train_time: already-used training time

    Returns:
        ablation_results dict
    """
    from training.trainer import make_dataloaders, HybridLoss
    from training.early_stopping import EarlyStopping
    from torch.cuda.amp import GradScaler
    from config import LR, WEIGHT_DECAY, GRAD_CLIP

    ablation_results = {}
    variants = {
        "price_only":   (True, False),
        "physics_only": (False, True),
        "full_hybrid":  (True, True),
    }

    for name, (use_price, use_physics) in variants.items():
        print(f"\n  Ablation: {name} …")
        phys_input = phys_arr if use_physics else np.zeros_like(phys_arr)
        price_input = price_arr if use_price else np.zeros_like(price_arr)

        model_ab = HybridTransformer(price_features=5, physics_dim=physics_dim).to(device)
        opt_ab   = torch.optim.AdamW(model_ab.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        sched_ab = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ab, T_max=50, eta_min=1e-6)
        scaler_ab = GradScaler(enabled=(device.type == "cuda"))
        loss_fn_ab = HybridLoss()

        # Quick training — 30 epochs for ablation
        from training.trainer import train_epoch, eval_epoch
        from config import BATCH_SIZE, SEQ_LEN, FORECAST_HORIZON, NOISE_STD, TRAIN_END, VAL_END
        import pandas as pd
        from models.transformer import FinancialDataset
        from torch.utils.data import DataLoader

        # We need an index — use a dummy
        T = len(ret_arr)
        dummy_index = pd.date_range("2005-01-01", periods=T, freq="B")
        train_loader_ab, val_loader_ab, _, _ = make_dataloaders(
            price_input, phys_input, ret_arr, dummy_index
        )

        es_ab = EarlyStopping(patience=10, warmup_epochs=15)
        for epoch in range(50):
            train_epoch(model_ab, train_loader_ab, opt_ab, scaler_ab, loss_fn_ab, device)
            val_m = eval_epoch(model_ab, val_loader_ab, loss_fn_ab, device)
            sched_ab.step()
            es_ab(val_m["val_loss"], model_ab, opt_ab, sched_ab, scaler_ab, epoch)
            if es_ab.should_stop:
                break

        # Inference on test
        y_pred_ab, y_true_ab, _, _ = run_inference(
            model_ab, price_input, phys_input, ret_arr, device,
            start_idx=split_idx
        )
        m = regression_metrics(y_true_ab, y_pred_ab)
        m.update(trading_metrics(y_true_ab, y_pred_ab))
        m["directional_accuracy"] = float(
            np.mean(np.sign(y_true_ab) == np.sign(y_pred_ab))
        )
        ablation_results[name] = m
        del model_ab
        torch.cuda.empty_cache()

    return ablation_results


# ---------------------------------------------------------------------------
# Main Phase 7 runner
# ---------------------------------------------------------------------------

def run_phase7(
    model:       HybridTransformer,
    training_log: list,
    best_epoch:   int,
    price_arr:    np.ndarray,
    phys_arr:     np.ndarray,
    ret_arr:      np.ndarray,
    index:        pd.DatetimeIndex,
    split_info:   dict,
    feat_names:   list,
    baseline_results: dict,
    training_time_min: float,
) -> dict:
    """Execute Phase 7: evaluate model on test set, produce all outputs.

    Args:
        model: trained HybridTransformer (best weights loaded)
        training_log: list of epoch log dicts
        best_epoch: epoch with best val_loss
        price_arr: [T, 5] price features
        phys_arr:  [T, physics_dim] physics features
        ret_arr:   [T] target returns
        index: DatetimeIndex for full data
        split_info: dict with train/val/test indices
        feat_names: physics feature column names
        baseline_results: dict from Phase 4
        training_time_min: training time in minutes

    Returns:
        final_results dict
    """
    print("\n" + "=" * 60)
    print("PHASE 7 — Evaluation & Visualizations")
    print("=" * 60)
    print("  *** Test set is 2022-2024 ONLY — zero data leakage ***")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_start_idx = split_info["val_end_idx"]
    physics_dim = phys_arr.shape[1]

    # 1. Run inference
    print("\n  Running inference on test set …")
    y_pred, y_true, attn_weights, dir_probs = run_inference(
        model, price_arr, phys_arr, ret_arr, device, start_idx=test_start_idx
    )
    test_dates = index[test_start_idx + SEQ_LEN: test_start_idx + SEQ_LEN + len(y_true)]
    print(f"  Test predictions: {len(y_pred)} samples")

    # 2. Compute metrics
    print("\n  Computing metrics …")
    reg_m   = regression_metrics(y_true, y_pred)
    dir_true = (y_true > 0).astype(int)
    dir_pred = (y_pred > 0).astype(int)
    cls_m   = classification_metrics(dir_true, dir_probs, dir_pred)
    trd_m   = trading_metrics(y_true, y_pred)
    all_metrics = {**reg_m, **cls_m, **trd_m}

    print(f"\n  Results:")
    for k, v in all_metrics.items():
        print(f"    {k}: {v:.4f}" if isinstance(v, float) and not np.isnan(v) else f"    {k}: {v}")

    # 3. Regime analysis
    sampen_col = f"SPY_sampen"
    aligned_phys = phys_arr[test_start_idx + SEQ_LEN: test_start_idx + SEQ_LEN + len(y_true)]
    spy_sampen = None
    if sampen_col in feat_names:
        si = feat_names.index(sampen_col)
        spy_sampen = aligned_phys[:, si]
    else:
        spy_sampen = np.ones(len(y_true)) * 0.5

    regime_results = regime_split(y_true, y_pred, spy_sampen)
    print(f"\n  High-entropy DA: {regime_results.get('high_entropy', {}).get('directional_accuracy', 'N/A'):.4f}")
    print(f"  Low-entropy  DA: {regime_results.get('low_entropy',  {}).get('directional_accuracy', 'N/A'):.4f}")

    # 4. Ablation study
    print("\n  Running ablation study …")
    ablation_results = run_ablation(
        price_arr, phys_arr, ret_arr, physics_dim, device, test_start_idx, training_time_min
    )
    ablation_results["full_hybrid"]["mae"]                  = reg_m["mae"]
    ablation_results["full_hybrid"]["directional_accuracy"] = cls_m.get("directional_accuracy", 0)
    ablation_results["full_hybrid"]["sharpe_strategy"]      = trd_m["sharpe_strategy"]

    # 5. Learning curves
    log_df = pd.DataFrame(training_log)
    plot_learning_curves(log_df, best_epoch, OUTPUTS_PLOTS)

    # 6. All test-set visualizations
    plot_predictions_vs_actual(test_dates, y_true, y_pred, OUTPUTS_PLOTS)
    plot_residual_analysis(y_true, y_pred, OUTPUTS_PLOTS)
    plot_rolling_directional_accuracy(test_dates, y_true, y_pred, save_dir=OUTPUTS_PLOTS)
    plot_regime_performance(regime_results, OUTPUTS_PLOTS)

    # Load ARIMA predictions if available
    arima_pred = None
    arima_path = os.path.join(OUTPUTS_RESULTS, "arima_predictions.parquet")
    if os.path.exists(arima_path):
        ap = pd.read_parquet(arima_path)
        arima_pred = ap.values.flatten()[:len(y_true)]

    plot_equity_curves(test_dates, y_true, y_pred, arima_pred, OUTPUTS_PLOTS)

    # 7. Model comparison table
    comparison = {}
    if "arima" in baseline_results:
        comparison["ARIMA"] = baseline_results["arima"]
    if "lgbm" in baseline_results:
        comparison["LightGBM"] = baseline_results["lgbm"]
    comparison["HybridTransformer"] = {
        "mae":                  reg_m["mae"],
        "rmse":                 reg_m["rmse"],
        "directional_accuracy": cls_m.get("directional_accuracy", 0),
        "sharpe":               trd_m["sharpe_strategy"],
    }
    plot_model_comparison_table(comparison, OUTPUTS_PLOTS)

    # 8. Ablation
    plot_ablation_study(ablation_results, OUTPUTS_PLOTS)

    # 9. Attention heatmap
    num_patches = attn_weights.shape[-1]
    plot_attention_heatmap(attn_weights, num_patches, OUTPUTS_PLOTS)

    # 10. SHAP (uses LGBM proxy loaded from Phase 4 if available)
    lgbm_path = os.path.join(OUTPUTS_MODELS, "lgbm_model.pkl")
    if os.path.exists(lgbm_path):
        import pickle
        with open(lgbm_path, "rb") as f:
            lgbm_model = pickle.load(f)
        feat_df = pd.read_parquet(os.path.join(DATA_PROCESSED, "selected_features.parquet"))
        test_feat = feat_df[feat_df.index > VAL_END]
        if len(test_feat) > 0:
            plot_feature_contribution(lgbm_model, test_feat.fillna(0).values,
                                       list(test_feat.columns), OUTPUTS_PLOTS)

    # 11. Save final results
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    arima_baseline_da = baseline_results.get("arima", {}).get("directional_accuracy", 0)
    beats_arima = (
        f"{(cls_m.get('directional_accuracy', 0) - arima_baseline_da) * 100:.1f}%"
        if arima_baseline_da > 0 else "N/A"
    )

    final_results = {
        "model":                "HybridTransformer",
        "test_period":          "2022-2024",
        "mae":                  round(reg_m["mae"], 6),
        "rmse":                 round(reg_m["rmse"], 6),
        "r2":                   round(reg_m["r2"], 4),
        "directional_accuracy": round(cls_m.get("directional_accuracy", 0), 4),
        "roc_auc":              round(cls_m.get("roc_auc", 0), 4),
        "f1":                   round(cls_m.get("f1", 0), 4),
        "mcc":                  round(cls_m.get("mcc", 0), 4),
        "sharpe_ratio":         round(trd_m["sharpe_strategy"], 4),
        "max_drawdown":         round(trd_m["max_drawdown"], 4),
        "calmar_ratio":         round(trd_m["calmar_ratio"], 4) if not np.isnan(trd_m["calmar_ratio"]) else None,
        "annual_return":        round(trd_m["annual_return"], 4),
        "beats_arima_by":       beats_arima,
        "best_epoch":           best_epoch,
        "total_params":         total_params,
        "training_time_minutes": round(training_time_min, 1),
        "regime": {
            "high_entropy_da": round(regime_results.get("high_entropy", {}).get("directional_accuracy", 0), 4),
            "low_entropy_da":  round(regime_results.get("low_entropy",  {}).get("directional_accuracy", 0), 4),
        },
        "ablation": {
            k: {m: round(v, 4) for m, v in mv.items() if isinstance(v, float)}
            for k, mv in ablation_results.items()
        },
    }

    results_path = os.path.join(OUTPUTS_RESULTS, "final_results.json")
    with open(results_path, "w") as f:
        json.dump(final_results, f, indent=2, default=str)
    print(f"\n  Saved final results → {results_path}")

    print("\nPhase 7 complete.")
    return final_results
