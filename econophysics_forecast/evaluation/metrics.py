### metrics.py — Phase 7: Comprehensive evaluation metrics

import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_recall_fscore_support, roc_auc_score,
    matthews_corrcoef, r2_score
)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute full regression metric suite.

    Args:
        y_true: actual values [N]
        y_pred: predicted values [N]

    Returns:
        dict of metric_name → float
    """
    mae  = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    nonzero = np.abs(y_true) > 1e-8
    mape = float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero]))) \
        if nonzero.sum() > 0 else np.nan
    r2 = float(r2_score(y_true, y_pred))

    # Hit rate at 1%, 2%, 5% thresholds
    hr = {}
    for thr in [0.01, 0.02, 0.05]:
        mask = np.abs(y_true) > thr
        if mask.sum() == 0:
            hr[f"hit_rate_{int(thr*100)}pct"] = np.nan
        else:
            hr[f"hit_rate_{int(thr*100)}pct"] = float(
                np.mean(np.abs(y_true[mask] - y_pred[mask]) < np.abs(y_true[mask]))
            )

    return {"mae": mae, "rmse": rmse, "mape": mape, "r2": r2, **hr}


def classification_metrics(y_true: np.ndarray, y_pred_prob: np.ndarray | None = None,
                            y_pred_class: np.ndarray | None = None) -> dict:
    """Compute directional classification metrics.

    Args:
        y_true: actual binary labels [N] (0=down, 1=up)
        y_pred_prob: predicted probabilities [N] — for AUC
        y_pred_class: predicted classes [N] (0/1) — for F1, MCC

    Returns:
        dict of metric_name → float
    """
    results = {}

    if y_pred_class is not None:
        da = float(np.mean(y_true == y_pred_class))
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_true, y_pred_class, average="binary", zero_division=0
        )
        mcc = float(matthews_corrcoef(y_true, y_pred_class))
        results.update({
            "directional_accuracy": da,
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "mcc": mcc,
        })

    if y_pred_prob is not None:
        try:
            auc = float(roc_auc_score(y_true, y_pred_prob))
        except Exception:
            auc = np.nan
        results["roc_auc"] = auc

    return results


def trading_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    annualize: int = 252,
) -> dict:
    """Compute trading strategy performance metrics.

    Args:
        y_true: actual daily returns [N]
        y_pred: predicted returns (used as signal) [N]
        annualize: trading days per year

    Returns:
        dict of metric_name → float
    """
    strategy_returns = y_true * np.sign(y_pred)
    bnh_returns      = y_true  # buy-and-hold

    def _sharpe(rets):
        if rets.std() == 0:
            return 0.0
        return float(rets.mean() / rets.std() * np.sqrt(annualize))

    def _max_drawdown(rets):
        cumulative = (1 + rets).cumprod()
        rolling_max = cumulative.cummax()
        drawdown = (cumulative - rolling_max) / rolling_max
        return float(drawdown.min())

    def _calmar(rets):
        annual_ret = float(rets.mean() * annualize)
        mdd = abs(_max_drawdown(rets))
        return annual_ret / mdd if mdd > 0 else np.nan

    strat = pd.Series(strategy_returns)
    bnh   = pd.Series(bnh_returns)

    wins = strategy_returns[strategy_returns > 0]
    losses = strategy_returns[strategy_returns < 0]
    avg_win  = float(wins.mean())  if len(wins)   > 0 else 0.0
    avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0

    return {
        "sharpe_strategy":   _sharpe(strat),
        "sharpe_bnh":        _sharpe(bnh),
        "max_drawdown":      _max_drawdown(strat),
        "calmar_ratio":      _calmar(strat),
        "win_rate":          float((strategy_returns > 0).mean()),
        "avg_win":           avg_win,
        "avg_loss":          avg_loss,
        "win_loss_ratio":    abs(avg_win / avg_loss) if avg_loss != 0 else np.nan,
        "annual_return":     float(strat.mean() * annualize),
    }


def regime_split(
    y_true:  np.ndarray,
    y_pred:  np.ndarray,
    entropy: np.ndarray,
) -> dict:
    """Split metrics by high- vs low-entropy regimes.

    Args:
        y_true: actual returns [N]
        y_pred: predicted returns [N]
        entropy: Sample Entropy series [N] (aligned with y_true)

    Returns:
        dict with 'high_entropy' and 'low_entropy' metric dicts
    """
    median_entropy = np.nanmedian(entropy)
    high_mask = entropy >= median_entropy
    low_mask  = ~high_mask & np.isfinite(entropy)

    results = {}
    for label, mask in [("high_entropy", high_mask), ("low_entropy", low_mask)]:
        if mask.sum() < 10:
            results[label] = {}
            continue
        m = regression_metrics(y_true[mask], y_pred[mask])
        m.update(trading_metrics(y_true[mask], y_pred[mask]))
        da = float(np.mean(np.sign(y_true[mask]) == np.sign(y_pred[mask])))
        m["directional_accuracy"] = da
        results[label] = m

    return results
