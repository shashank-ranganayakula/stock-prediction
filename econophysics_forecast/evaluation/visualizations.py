### visualizations.py — Phase 7: All evaluation and comparison plots

import os
import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import OUTPUTS_PLOTS, OUTPUTS_RESULTS

plt.style.use("seaborn-v0_8-whitegrid")
DPI = 150


# ---------------------------------------------------------------------------
# Plot 1: Learning curves
# ---------------------------------------------------------------------------

def plot_learning_curves(log_df: pd.DataFrame, best_epoch: int, save_dir: str) -> None:
    """Train vs val loss per epoch with early stopping marker.

    Args:
        log_df: training log DataFrame (columns: epoch, train_loss, val_loss)
        best_epoch: epoch with best val loss
        save_dir: output directory
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.plot(log_df["epoch"], log_df["train_loss"], label="Train Loss", linewidth=1.2, color="steelblue")
    ax.plot(log_df["epoch"], log_df["val_loss"],   label="Val Loss",   linewidth=1.2, color="crimson")
    ax.axvline(best_epoch, color="green", linestyle="--", linewidth=1.2, label=f"Best epoch {best_epoch}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training & Validation Loss", fontsize=12)
    ax.legend(fontsize=9)

    ax = axes[1]
    ax.plot(log_df["epoch"], log_df["val_da"], linewidth=1.2, color="seagreen")
    ax.axvline(best_epoch, color="green", linestyle="--", linewidth=1.2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Directional Accuracy")
    ax.set_title("Validation Directional Accuracy", fontsize=12)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1))

    plt.tight_layout()
    path = os.path.join(save_dir, "learning_curves.png")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Plot 2: Predictions vs actual
# ---------------------------------------------------------------------------

def plot_predictions_vs_actual(
    dates:  pd.DatetimeIndex,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_dir: str,
) -> None:
    """Time series of predicted vs actual returns (test set).

    Args:
        dates: DatetimeIndex for test period
        y_true: actual returns [N]
        y_pred: predicted returns [N]
        save_dir: output directory
    """
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(dates, y_true, label="Actual",    linewidth=0.8, color="steelblue", alpha=0.8)
    ax.plot(dates, y_pred, label="Predicted", linewidth=0.8, color="crimson",   alpha=0.8)
    ax.set_title("Hybrid Transformer: Predicted vs Actual Returns (Test 2022-2024)", fontsize=12)
    ax.set_xlabel("Date")
    ax.set_ylabel("Log Return")
    ax.legend(fontsize=9)
    plt.tight_layout()
    path = os.path.join(save_dir, "predictions_vs_actual.png")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Plot 3: Residual analysis
# ---------------------------------------------------------------------------

def plot_residual_analysis(y_true: np.ndarray, y_pred: np.ndarray, save_dir: str) -> None:
    """Residual histogram, Q-Q plot, autocorrelation.

    Args:
        y_true: actual returns [N]
        y_pred: predicted returns [N]
        save_dir: output directory
    """
    from scipy import stats
    residuals = y_true - y_pred

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    ax = axes[0]
    ax.hist(residuals, bins=80, density=True, color="steelblue", alpha=0.7)
    mu, std = residuals.mean(), residuals.std()
    x = np.linspace(residuals.min(), residuals.max(), 200)
    ax.plot(x, stats.norm.pdf(x, mu, std), "r-", lw=1.5, label="Normal")
    ax.set_title("Residual Distribution", fontsize=11)
    ax.legend(fontsize=9)

    ax = axes[1]
    (osm, osr), (slope, intercept, r) = stats.probplot(residuals, dist="norm")
    ax.plot(osm, osr, ".", color="steelblue", markersize=2, alpha=0.5)
    ax.plot(osm, slope * np.array(osm) + intercept, "r-", lw=1.5)
    ax.set_title(f"Q-Q Plot (r={r:.3f})", fontsize=11)
    ax.set_xlabel("Theoretical Quantiles")
    ax.set_ylabel("Sample Quantiles")

    ax = axes[2]
    max_lag = min(40, len(residuals) // 4)
    acf = [pd.Series(residuals).autocorr(lag=l) for l in range(1, max_lag + 1)]
    conf = 1.96 / np.sqrt(len(residuals))
    ax.bar(range(1, max_lag + 1), acf, color="steelblue", alpha=0.7)
    ax.axhline( conf, color="r", linestyle="--", linewidth=0.8)
    ax.axhline(-conf, color="r", linestyle="--", linewidth=0.8)
    ax.set_title("Residual Autocorrelation", fontsize=11)
    ax.set_xlabel("Lag")
    ax.set_ylabel("ACF")

    plt.tight_layout()
    path = os.path.join(save_dir, "residual_analysis.png")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Plot 4: Rolling directional accuracy
# ---------------------------------------------------------------------------

def plot_rolling_directional_accuracy(
    dates:  pd.DatetimeIndex,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    window: int = 21,
    save_dir: str = OUTPUTS_PLOTS,
) -> None:
    """Rolling 21-day directional accuracy.

    Args:
        dates: DatetimeIndex
        y_true: actual returns
        y_pred: predicted returns
        window: rolling window
        save_dir: output directory
    """
    correct = (np.sign(y_true) == np.sign(y_pred)).astype(float)
    s = pd.Series(correct, index=dates)
    rolling_da = s.rolling(window).mean()

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(dates, rolling_da, linewidth=1.2, color="steelblue")
    ax.axhline(0.5, color="crimson", linestyle="--", linewidth=1.0, label="Random (50%)")
    ax.fill_between(dates, rolling_da, 0.5,
                    where=rolling_da > 0.5, alpha=0.2, color="green")
    ax.fill_between(dates, rolling_da, 0.5,
                    where=rolling_da < 0.5, alpha=0.2, color="red")
    ax.set_title(f"Rolling {window}-Day Directional Accuracy (Test Set)", fontsize=12)
    ax.set_ylabel("Directional Accuracy")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1))
    ax.legend(fontsize=9)
    plt.tight_layout()
    path = os.path.join(save_dir, "directional_accuracy_over_time.png")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Plot 5: Regime performance
# ---------------------------------------------------------------------------

def plot_regime_performance(regime_results: dict, save_dir: str) -> None:
    """Bar chart comparing metrics in high vs low entropy regimes.

    Args:
        regime_results: dict with 'high_entropy' and 'low_entropy' metric dicts
        save_dir: output directory
    """
    metrics_to_plot = ["directional_accuracy", "sharpe_strategy", "max_drawdown"]
    labels = ["High Entropy", "Low Entropy"]
    colors = ["#2196F3", "#FF9800"]

    fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(13, 5))
    for i, m in enumerate(metrics_to_plot):
        ax = axes[i]
        vals = [
            regime_results.get("high_entropy", {}).get(m, 0),
            regime_results.get("low_entropy",  {}).get(m, 0),
        ]
        bars = ax.bar(labels, vals, color=colors, edgecolor="white", width=0.5)
        ax.set_title(m.replace("_", " ").title(), fontsize=11)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=10)
    fig.suptitle("Performance by Market Regime (High vs Low SampEn)", fontsize=13)
    plt.tight_layout()
    path = os.path.join(save_dir, "regime_performance.png")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Plot 6: Strategy equity curve
# ---------------------------------------------------------------------------

def plot_equity_curves(
    dates:       pd.DatetimeIndex,
    y_true:      np.ndarray,
    hybrid_pred: np.ndarray,
    arima_pred:  np.ndarray | None,
    save_dir:    str,
) -> None:
    """Cumulative returns: model strategy vs ARIMA vs buy-and-hold.

    Args:
        dates: test period DatetimeIndex
        y_true: actual returns
        hybrid_pred: hybrid model predictions
        arima_pred: ARIMA predictions (or None)
        save_dir: output directory
    """
    fig, ax = plt.subplots(figsize=(14, 6))

    def _equity(signal, actual):
        rets = actual * np.sign(signal)
        return (1 + rets).cumprod()

    bnh = (1 + y_true).cumprod()
    ax.plot(dates, bnh, label="Buy & Hold", linewidth=1.2, color="steelblue")
    hybrid_eq = _equity(hybrid_pred, y_true)
    ax.plot(dates, hybrid_eq, label="Hybrid Transformer", linewidth=1.5, color="seagreen")
    if arima_pred is not None and len(arima_pred) == len(y_true):
        arima_eq = _equity(arima_pred, y_true)
        ax.plot(dates, arima_eq, label="ARIMA", linewidth=1.0,
                color="crimson", linestyle="--", alpha=0.8)
    ax.axhline(1.0, color="gray", linewidth=0.5, linestyle=":")
    ax.set_title("Strategy Equity Curves (Test Period 2022-2024)", fontsize=13)
    ax.set_ylabel("Cumulative Return")
    ax.legend(fontsize=10)
    plt.tight_layout()
    path = os.path.join(save_dir, "strategy_equity_curve.png")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Plot 7: Model comparison table
# ---------------------------------------------------------------------------

def plot_model_comparison_table(comparison_data: dict, save_dir: str) -> None:
    """Styled comparison table for all models.

    Args:
        comparison_data: dict model_name → dict of metric values
        save_dir: output directory
    """
    df = pd.DataFrame(comparison_data).T
    df = df.round(4)

    fig, ax = plt.subplots(figsize=(14, max(4, len(df) * 0.8 + 1.5)))
    ax.axis("off")
    table = ax.table(
        cellText=df.values,
        rowLabels=df.index,
        colLabels=df.columns,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.4, 1.6)

    # Color best values
    for col_idx, col in enumerate(df.columns):
        try:
            col_vals = df[col].astype(float)
            best_idx = col_vals.idxmax() if "sharpe" in col or "accuracy" in col else col_vals.idxmin()
            row_idx = list(df.index).index(best_idx)
            table[row_idx + 1, col_idx].set_facecolor("#C8E6C9")
        except Exception:
            pass

    ax.set_title("Model Comparison — All Metrics", fontsize=13, pad=20)
    plt.tight_layout()
    path = os.path.join(save_dir, "model_comparison_table.png")
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Plot 8: Ablation study
# ---------------------------------------------------------------------------

def plot_ablation_study(ablation_results: dict, save_dir: str) -> None:
    """Bar chart showing metric improvement from adding physics features.

    Args:
        ablation_results: dict variant_name → dict of metrics
        save_dir: output directory
    """
    metrics_to_show = ["directional_accuracy", "sharpe_strategy", "mae"]
    variants = list(ablation_results.keys())
    x = np.arange(len(metrics_to_show))
    width = 0.25
    colors = ["steelblue", "seagreen", "crimson"]

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, variant in enumerate(variants):
        vals = [ablation_results[variant].get(m, 0) for m in metrics_to_show]
        bars = ax.bar(x + i * width, vals, width, label=variant, color=colors[i % 3], alpha=0.85)

    ax.set_xticks(x + width * (len(variants) - 1) / 2)
    ax.set_xticklabels([m.replace("_", "\n") for m in metrics_to_show], fontsize=10)
    ax.set_title("Ablation Study — Physics Feature Contribution", fontsize=13)
    ax.legend(fontsize=9)
    plt.tight_layout()
    path = os.path.join(save_dir, "ablation_study.png")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Plot 9: Attention heatmap
# ---------------------------------------------------------------------------

def plot_attention_heatmap(
    attn_weights: np.ndarray,
    num_patches:  int,
    save_dir:     str,
) -> None:
    """Cross-attention weights between physics token and price patches.

    Args:
        attn_weights: [N, 1, num_patches] attention weight array
        num_patches: number of price patches
        save_dir: output directory
    """
    # Average over samples
    mean_attn = attn_weights.mean(axis=0)  # [1, num_patches]

    fig, ax = plt.subplots(figsize=(12, 3))
    patch_labels = [f"P{i+1}" for i in range(num_patches)]
    sns.heatmap(
        mean_attn,
        ax=ax,
        cmap="YlOrRd",
        xticklabels=patch_labels,
        yticklabels=["Physics\nToken"],
        annot=True, fmt=".3f",
        linewidths=0.5,
        annot_kws={"size": 9},
    )
    ax.set_title("Cross-Attention: Physics Token → Price Patches", fontsize=12)
    ax.set_xlabel("Price Patch")
    plt.tight_layout()
    path = os.path.join(save_dir, "attention_heatmap.png")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Plot 10: SHAP feature contributions
# ---------------------------------------------------------------------------

def plot_feature_contribution(
    model,
    X_test: np.ndarray,
    feature_names: list,
    save_dir: str,
) -> None:
    """SHAP values for physics features on test predictions.

    Args:
        model: fitted LightGBM model (used as a proxy for SHAP)
        X_test: test feature matrix [N x features]
        feature_names: list of feature column names
        save_dir: output directory
    """
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test[:500])  # limit samples for speed
        mean_shap = np.abs(shap_values).mean(axis=0)
        df_shap = pd.Series(mean_shap, index=feature_names).sort_values(ascending=True)
        top = df_shap.tail(20)

        fig, ax = plt.subplots(figsize=(10, max(5, len(top) * 0.35)))
        ax.barh(top.index, top.values, color="steelblue", edgecolor="white")
        ax.set_xlabel("|SHAP Value| (mean absolute)")
        ax.set_title("Physics Feature Contribution (SHAP, LightGBM proxy)", fontsize=12)
        ax.tick_params(labelsize=8)
        plt.tight_layout()
        path = os.path.join(save_dir, "feature_contribution.png")
        fig.savefig(path, dpi=DPI)
        plt.close(fig)
        print(f"  Saved: {path}")
    except ImportError:
        print("  [WARNING] shap not installed — skipping SHAP plot")
    except Exception as e:
        print(f"  [WARNING] SHAP plot failed: {e}")
