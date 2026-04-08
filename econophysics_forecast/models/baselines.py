### baselines.py — Phase 4: ARIMA, GARCH, LightGBM baselines

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DATA_PROCESSED, OUTPUTS_PLOTS, OUTPUTS_RESULTS,
    TRAIN_END, VAL_END,
    LGBM_N_ESTIMATORS, LGBM_MAX_DEPTH, LGBM_LR, LGBM_EARLY_STOP,
    WALKFORWARD_REFIT
)

warnings.filterwarnings("ignore")
plt.style.use("seaborn-v0_8-whitegrid")


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """% of correct sign predictions.

    Args:
        y_true: actual returns
        y_pred: predicted returns

    Returns:
        Fraction in [0, 1]
    """
    return float(np.mean(np.sign(y_true) == np.sign(y_pred)))


def sharpe_ratio(returns: np.ndarray, annualize: int = 252) -> float:
    """Annualized Sharpe ratio of a strategy return series.

    Args:
        returns: daily strategy returns
        annualize: trading days per year

    Returns:
        Sharpe ratio
    """
    if len(returns) == 0 or np.std(returns) == 0:
        return 0.0
    return float(np.mean(returns) / np.std(returns) * np.sqrt(annualize))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute regression and trading metrics.

    Args:
        y_true: actual returns
        y_pred: predicted returns

    Returns:
        dict of metric name → value
    """
    mae  = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    nonzero = y_true != 0
    mape = float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero]))) if nonzero.sum() > 0 else np.nan
    da   = directional_accuracy(y_true, y_pred)
    strat_rets = y_true * np.sign(y_pred)
    sr = sharpe_ratio(strat_rets)
    return {"mae": mae, "rmse": rmse, "mape": mape, "directional_accuracy": da, "sharpe": sr}


# ---------------------------------------------------------------------------
# ARIMA baseline
# ---------------------------------------------------------------------------

def run_arima_walkforward(spy_returns: pd.Series, refit_every: int = WALKFORWARD_REFIT) -> pd.Series:
    """Walk-forward ARIMA with automatic (p,d,q) selection.

    Args:
        spy_returns: SPY daily log return Series
        refit_every: number of days between model refits

    Returns:
        Series of 1-step-ahead predictions (test period only)
    """
    try:
        import pmdarima as pm
    except ImportError:
        print("  [WARNING] pmdarima not installed — skipping ARIMA")
        return pd.Series(dtype=float)

    train_mask = spy_returns.index <= TRAIN_END
    test_series = spy_returns[~train_mask]
    train_series = spy_returns[train_mask]

    print(f"  ARIMA walk-forward: {len(test_series)} test days, refit every {refit_every} days")

    model = pm.auto_arima(
        train_series.values,
        start_p=0, max_p=3, start_q=0, max_q=3, d=None, max_d=1,
        stepwise=True, information_criterion="aic",
        error_action="ignore", suppress_warnings=True
    )
    print(f"  Best ARIMA order: {model.order}")

    preds = []
    history = list(train_series.values)
    for i, idx in enumerate(test_series.index):
        fc = model.predict(n_periods=1)[0]
        preds.append(fc)
        history.append(test_series.iloc[i])
        if (i + 1) % refit_every == 0:
            model.update(np.array(history[-refit_every:]))

    return pd.Series(preds, index=test_series.index, name="arima_pred")


# ---------------------------------------------------------------------------
# GARCH(1,1) baseline
# ---------------------------------------------------------------------------

def run_garch(spy_returns: pd.Series) -> pd.Series:
    """Fit GARCH(1,1) and forecast conditional volatility on test set.

    Args:
        spy_returns: SPY daily log return Series

    Returns:
        Series of conditional volatility forecasts (test period)
    """
    try:
        from arch import arch_model
    except ImportError:
        print("  [WARNING] arch not installed — skipping GARCH")
        return pd.Series(dtype=float)

    train_mask = spy_returns.index <= TRAIN_END
    train_r = spy_returns[train_mask] * 100  # scale for numerical stability

    garch = arch_model(train_r, vol="Garch", p=1, q=1, dist="normal")
    res = garch.fit(disp="off")
    print(f"  GARCH params: omega={res.params['omega']:.4f}, "
          f"alpha[1]={res.params['alpha[1]']:.4f}, beta[1]={res.params['beta[1]']:.4f}")

    test_series = spy_returns[~train_mask]
    forecasts = res.forecast(horizon=1, start=train_mask.sum(), reindex=False)
    cond_vol = np.sqrt(forecasts.variance.values.flatten()) / 100  # un-scale

    n = min(len(cond_vol), len(test_series))
    return pd.Series(cond_vol[:n], index=test_series.index[:n], name="garch_cond_vol")


# ---------------------------------------------------------------------------
# LightGBM baseline
# ---------------------------------------------------------------------------

def run_lgbm_walkforward(
    feat_df: pd.DataFrame,
    spy_returns: pd.Series,
    refit_every: int = WALKFORWARD_REFIT,
) -> tuple[pd.Series, pd.Series]:
    """Walk-forward LightGBM with physics features.

    Args:
        feat_df: selected physics feature DataFrame
        spy_returns: SPY log return Series
        refit_every: days between refits

    Returns:
        (return_pred Series, direction_pred Series) for test period
    """
    try:
        import lightgbm as lgb
    except ImportError:
        print("  [WARNING] lightgbm not installed — skipping LGBM")
        return pd.Series(dtype=float), pd.Series(dtype=float)

    # Align
    target = spy_returns.shift(-1)  # next-day return
    common = feat_df.index.intersection(target.dropna().index)
    X = feat_df.loc[common].fillna(0)
    y = target.loc[common]

    train_mask = X.index <= TRAIN_END
    val_mask   = (X.index > TRAIN_END) & (X.index <= VAL_END)
    test_mask  = X.index > VAL_END

    X_tr, y_tr = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    X_te = X[test_mask]
    y_dir = (y_tr > 0).astype(int)

    print(f"  LGBM train: {len(X_tr)}, val: {len(X_val)}, test: {len(X_te)}")

    # Regression model
    reg = lgb.LGBMRegressor(
        n_estimators=LGBM_N_ESTIMATORS, max_depth=LGBM_MAX_DEPTH,
        learning_rate=LGBM_LR, n_jobs=2, random_state=42, verbose=-1
    )
    reg.fit(X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(LGBM_EARLY_STOP, verbose=False),
                       lgb.log_evaluation(-1)])
    ret_preds = pd.Series(reg.predict(X_te), index=X_te.index, name="lgbm_ret_pred")

    # Classification model (direction)
    clf = lgb.LGBMClassifier(
        n_estimators=LGBM_N_ESTIMATORS, max_depth=LGBM_MAX_DEPTH,
        learning_rate=LGBM_LR, n_jobs=2, random_state=42, verbose=-1
    )
    clf.fit(X_tr, (y_tr > 0).astype(int),
            eval_set=[(X_val, (y_val > 0).astype(int))],
            callbacks=[lgb.early_stopping(LGBM_EARLY_STOP, verbose=False),
                       lgb.log_evaluation(-1)])
    dir_preds = pd.Series(clf.predict(X_te), index=X_te.index, name="lgbm_dir_pred")

    return ret_preds, dir_preds, reg


# ---------------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------------

def plot_arima_results(spy_test: pd.Series, arima_pred: pd.Series, save_dir: str) -> None:
    """ARIMA predicted vs actual returns.

    Args:
        spy_test: actual test returns
        arima_pred: ARIMA predictions
        save_dir: output directory
    """
    common = spy_test.index.intersection(arima_pred.index)
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    ax = axes[0]
    ax.plot(common, spy_test.loc[common], label="Actual", linewidth=0.8, color="steelblue")
    ax.plot(common, arima_pred.loc[common], label="ARIMA Pred", linewidth=0.8,
            color="crimson", alpha=0.8)
    ax.set_title("ARIMA: Predicted vs Actual SPY Returns", fontsize=12)
    ax.legend(fontsize=9)

    ax = axes[1]
    residuals = spy_test.loc[common] - arima_pred.loc[common]
    ax.hist(residuals.dropna(), bins=80, density=True, color="steelblue", alpha=0.7)
    from scipy import stats
    mu, std = residuals.mean(), residuals.std()
    x = np.linspace(residuals.min(), residuals.max(), 200)
    ax.plot(x, stats.norm.pdf(x, mu, std), "r-", lw=1.5, label="Normal")
    ax.set_title("ARIMA Residual Distribution (fat tails)", fontsize=12)
    ax.legend(fontsize=9)

    plt.tight_layout()
    path = os.path.join(save_dir, "arima_results.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_lgbm_signals(ret_preds: pd.Series, dir_preds: pd.Series,
                      spy_test: pd.Series, lgbm_model, feat_df: pd.DataFrame,
                      save_dir: str) -> None:
    """LightGBM feature importance and confusion matrix.

    Args:
        ret_preds: regression predictions
        dir_preds: direction predictions
        spy_test: actual test returns
        lgbm_model: fitted LGBMRegressor
        feat_df: feature DataFrame (for column names)
        save_dir: output directory
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Feature importance
    ax = axes[0]
    imp = pd.Series(lgbm_model.feature_importances_, index=feat_df.columns)
    top = imp.nlargest(20).sort_values()
    ax.barh(top.index, top.values, color="steelblue")
    ax.set_title("LightGBM Top-20 Feature Importances", fontsize=11)
    ax.set_xlabel("Importance")
    ax.tick_params(labelsize=7)

    # Confusion matrix
    ax = axes[1]
    common = dir_preds.index.intersection(spy_test.index)
    y_true_dir = (spy_test.loc[common] > 0).astype(int)
    y_pred_dir = dir_preds.loc[common]
    cm = confusion_matrix(y_true_dir, y_pred_dir)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Down", "Up"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Directional Accuracy — LightGBM", fontsize=11)

    plt.tight_layout()
    path = os.path.join(save_dir, "lgbm_signals.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Main Phase 4 runner
# ---------------------------------------------------------------------------

def run_phase4(feat_df: pd.DataFrame, returns: pd.DataFrame) -> dict:
    """Execute Phase 4: fit and evaluate all baseline models.

    Args:
        feat_df: selected physics features DataFrame
        returns: full returns DataFrame

    Returns:
        dict of baseline results
    """
    print("\n" + "=" * 60)
    print("PHASE 4 — Baseline Models")
    print("=" * 60)

    spy = returns["SPY"]
    test_mask = spy.index > VAL_END
    spy_test = spy[test_mask]

    results = {}

    # ARIMA
    print("\n[4a] ARIMA baseline …")
    arima_pred = run_arima_walkforward(spy)
    if len(arima_pred) > 0:
        common = spy_test.index.intersection(arima_pred.index)
        m = compute_metrics(spy_test.loc[common].values, arima_pred.loc[common].values)
        results["arima"] = m
        print(f"  ARIMA — DA: {m['directional_accuracy']:.3f}, MAE: {m['mae']:.5f}, Sharpe: {m['sharpe']:.3f}")
        plot_arima_results(spy_test, arima_pred, OUTPUTS_PLOTS)

    # GARCH
    print("\n[4b] GARCH(1,1) baseline …")
    garch_vol = run_garch(spy)
    if len(garch_vol) > 0:
        rv_test = spy_test.rolling(21).std().dropna()
        common = rv_test.index.intersection(garch_vol.index)
        if len(common) > 0:
            garch_mae = float(np.mean(np.abs(rv_test.loc[common].values - garch_vol.loc[common].values)))
            results["garch"] = {"vol_mae": garch_mae}
            print(f"  GARCH — Volatility MAE vs realized: {garch_mae:.6f}")

    # LightGBM
    print("\n[4c] LightGBM baseline …")
    lgbm_out = run_lgbm_walkforward(feat_df, spy)
    if len(lgbm_out) == 3:
        ret_preds, dir_preds, lgbm_model = lgbm_out
        common = spy_test.index.intersection(ret_preds.index)
        m = compute_metrics(spy_test.loc[common].values, ret_preds.loc[common].values)
        results["lgbm"] = m
        print(f"  LGBM  — DA: {m['directional_accuracy']:.3f}, MAE: {m['mae']:.5f}, Sharpe: {m['sharpe']:.3f}")
        plot_lgbm_signals(ret_preds, dir_preds, spy_test, lgbm_model, feat_df, OUTPUTS_PLOTS)

    # Save results
    res_df = pd.DataFrame(results).T
    res_path = os.path.join(OUTPUTS_RESULTS, "baseline_results.csv")
    res_df.to_csv(res_path)
    print(f"\n  Saved baseline results → {res_path}")

    print("\nPhase 4 complete.")
    return results


if __name__ == "__main__":
    feat_df = pd.read_parquet(os.path.join(DATA_PROCESSED, "selected_features.parquet"))
    returns = pd.read_parquet(os.path.join(DATA_PROCESSED, "returns.parquet"))
    run_phase4(feat_df, returns)
