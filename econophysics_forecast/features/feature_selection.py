### feature_selection.py — Phase 3: Feature selection and validation

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import grangercausalitytests

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DATA_PROCESSED, OUTPUTS_PLOTS, OUTPUTS_RESULTS,
    LGBM_N_ESTIMATORS, LGBM_MAX_DEPTH, LGBM_LR,
    SPY_FORCE_FEATURES,
)

plt.style.use("seaborn-v0_8-whitegrid")
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Step 3a: Remove correlated features
# ---------------------------------------------------------------------------

def remove_high_correlation(feat_df: pd.DataFrame, threshold: float = 0.92) -> pd.DataFrame:
    """Drop one of any pair with |corr| > threshold, keeping higher-variance one.

    Args:
        feat_df: DataFrame of features
        threshold: max allowed pairwise Pearson |r|

    Returns:
        Reduced DataFrame
    """
    corr = feat_df.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = set()
    for col in upper.columns:
        correlated = upper.index[upper[col] > threshold].tolist()
        for partner in correlated:
            if col in to_drop or partner in to_drop:
                continue
            # keep the one with higher variance
            if feat_df[col].var() >= feat_df[partner].var():
                to_drop.add(partner)
            else:
                to_drop.add(col)
    kept = [c for c in feat_df.columns if c not in to_drop]
    print(f"  Correlation filter: {len(feat_df.columns)} → {len(kept)} features "
          f"(dropped {len(to_drop)})")
    return feat_df[kept]


# ---------------------------------------------------------------------------
# Step 3b: LightGBM importance proxy
# ---------------------------------------------------------------------------

def lgbm_importance_filter(
    feat_df: pd.DataFrame,
    target: pd.Series,
    min_importance_pct: float = 0.01
) -> tuple[pd.DataFrame, pd.Series]:
    """Train LightGBM and drop features below importance threshold.

    Args:
        feat_df: feature DataFrame
        target: next-day SPY return Series
        min_importance_pct: drop features below this fraction of max importance

    Returns:
        (filtered_feat_df, importance_series)
    """
    try:
        import lightgbm as lgb
    except ImportError:
        print("  [WARNING] lightgbm not installed — skipping importance filter")
        return feat_df, pd.Series(dtype=float)

    # Align
    common = feat_df.index.intersection(target.index)
    X = feat_df.loc[common].fillna(0)
    y = target.loc[common]

    n_train = int(len(X) * 0.7)
    X_tr, X_val = X.iloc[:n_train], X.iloc[n_train:]
    y_tr, y_val = y.iloc[:n_train], y.iloc[n_train:]

    model = lgb.LGBMRegressor(
        n_estimators=LGBM_N_ESTIMATORS,
        max_depth=LGBM_MAX_DEPTH,
        learning_rate=LGBM_LR,
        n_jobs=2,
        random_state=42,
        verbose=-1,
    )
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)]
    )

    importances = pd.Series(model.feature_importances_, index=X.columns)
    threshold = importances.max() * min_importance_pct
    keep_cols = importances[importances >= threshold].index.tolist()
    print(f"  LGBM importance filter: {len(feat_df.columns)} → {len(keep_cols)} features")

    return feat_df[keep_cols], importances


# ---------------------------------------------------------------------------
# Step 3c: Granger causality test
# ---------------------------------------------------------------------------

def granger_causality_filter(
    feat_df: pd.DataFrame,
    target: pd.Series,
    lags: list = [1, 3, 5],
    p_threshold: float = 0.20,
) -> tuple[list, pd.DataFrame]:
    """Test Granger causality of each feature on target.

    Args:
        feat_df: feature DataFrame
        target: target return Series
        lags: list of lags to test
        p_threshold: significance threshold

    Returns:
        (passing_features list, p_value_df)
    """
    passing = []
    pvals = {}

    common = feat_df.index.intersection(target.index)
    feat_aligned = feat_df.loc[common].fillna(0)
    tgt_aligned  = target.loc[common]

    for col in feat_df.columns:
        col_pvals = {}
        try:
            series = pd.concat(
                [tgt_aligned, feat_aligned[col]], axis=1
            ).dropna()
            gc = grangercausalitytests(series, maxlag=max(lags), verbose=False)
            for lag in lags:
                if lag in gc:
                    # use F-test p-value
                    p = gc[lag][0]["ssr_ftest"][1]
                    col_pvals[lag] = p
                else:
                    col_pvals[lag] = 1.0
        except Exception:
            col_pvals = {lag: 1.0 for lag in lags}

        pvals[col] = col_pvals
        if any(v < p_threshold for v in col_pvals.values()):
            passing.append(col)

    pval_df = pd.DataFrame(pvals).T
    pval_df.columns = [f"lag_{l}" for l in pvals[list(pvals.keys())[0]].keys()]
    print(f"  Granger filter: {len(feat_df.columns)} tested, {len(passing)} passed (p < {p_threshold})")
    return passing, pval_df


# ---------------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------------

def plot_lgbm_importance(importances: pd.Series, save_dir: str) -> None:
    """Horizontal bar chart of LightGBM feature importances.

    Args:
        importances: Series of feature importances
        save_dir: output directory
    """
    top_n = min(30, len(importances))
    top = importances.nlargest(top_n).sort_values()
    fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.3)))
    ax.barh(top.index, top.values, color="steelblue", edgecolor="white")
    ax.set_xlabel("Feature Importance")
    ax.set_title(f"LightGBM Feature Importances (top {top_n})", fontsize=13)
    plt.tight_layout()
    path = os.path.join(save_dir, "lgbm_importance.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_granger_heatmap(pval_df: pd.DataFrame, save_dir: str) -> None:
    """Heatmap of Granger causality p-values.

    Args:
        pval_df: DataFrame [features x lags] of p-values
        save_dir: output directory
    """
    # Show only first 40 features for readability
    subset = pval_df.iloc[:40]
    fig, ax = plt.subplots(figsize=(8, max(6, len(subset) * 0.22)))
    sns.heatmap(subset.astype(float), annot=True, fmt=".2f", cmap="RdYlGn_r",
                vmin=0, vmax=0.2, ax=ax, linewidths=0.3, annot_kws={"size": 6})
    ax.set_title("Granger Causality p-values (feature → SPY)", fontsize=12)
    ax.set_xlabel("Lag")
    ax.tick_params(axis="y", labelsize=7)
    plt.tight_layout()
    path = os.path.join(save_dir, "granger_pvalues.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_feature_selection_summary(initial: int, final: int, save_dir: str) -> None:
    """Summary card showing feature count before/after selection.

    Args:
        initial: number of features before selection
        final: number of features after selection
        save_dir: output directory
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(["Before Selection", "After Selection"], [initial, final],
           color=["steelblue", "seagreen"], edgecolor="white", width=0.5)
    ax.set_ylabel("Feature Count")
    ax.set_title("Feature Selection Summary", fontsize=13)
    for i, v in enumerate([initial, final]):
        ax.text(i, v + 0.5, str(v), ha="center", va="bottom", fontsize=14, fontweight="bold")
    ax.set_ylim(0, initial * 1.2)
    plt.tight_layout()
    path = os.path.join(save_dir, "feature_selection_summary.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Main Phase 3 runner
# ---------------------------------------------------------------------------

def run_phase3(feat_df: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    """Execute Phase 3: feature selection and validation.

    Changes vs v1:
    - SPY physics features are force-included (never dropped by LGBM/Granger).
      The target asset's own complexity measures must always enter the model.
    - Granger p-threshold relaxed from 0.10 to 0.20 (financial data is noisy;
      strict 0.10 dropped too many legitimate features in v1).
    - Macro/regime features (macro_vix_*, macro_tnx_*, macro_dxy_*) are always
      kept if present — these bypass statistical selection entirely.

    Args:
        feat_df: raw physics feature DataFrame (may include macro_ columns)
        returns: returns DataFrame (must contain SPY column)

    Returns:
        selected_feat_df: reduced feature DataFrame
    """
    print("\n" + "=" * 60)
    print("PHASE 3 — Feature Selection & Validation")
    print("=" * 60)

    initial_count = feat_df.shape[1]

    # Separate out macro/regime features — always keep them
    macro_cols = [c for c in feat_df.columns if c.startswith("macro_")]
    physics_cols = [c for c in feat_df.columns if not c.startswith("macro_")]
    print(f"  Macro features (always kept): {macro_cols}")

    # Align feat_df and SPY returns
    spy_returns = returns["SPY"].shift(-1)  # next-day target
    common = feat_df.index.intersection(spy_returns.dropna().index)
    feat_aligned = feat_df.loc[common]
    physics_df   = feat_aligned[physics_cols]
    tgt_aligned  = spy_returns.loc[common]

    # 3a: Correlation filter (physics only — macro features skip this)
    feat_filtered = remove_high_correlation(physics_df, threshold=0.92)

    # 3b: LightGBM importance
    feat_lgbm, importances = lgbm_importance_filter(feat_filtered, tgt_aligned)

    # 3c: Granger causality — relaxed threshold (0.20 vs previous 0.10)
    # WHY: With noisy financial returns, strict 0.10 dropped SPY's own rv/hurst
    # features which have theoretical justification even if p-value is 0.12-0.19.
    granger_cols, pval_df = granger_causality_filter(
        feat_filtered, tgt_aligned, p_threshold=0.20
    )

    # 3d: Union of LGBM-selected + Granger-passing + forced SPY features
    lgbm_set    = set(feat_lgbm.columns)
    granger_set = set(granger_cols)

    # Force-include SPY physics features that exist in feat_aligned
    forced = {c for c in SPY_FORCE_FEATURES if c in feat_aligned.columns}
    if forced:
        print(f"  Force-including SPY features: {sorted(forced)}")

    selected_cols = list((lgbm_set | granger_set | forced))
    # Ensure columns exist
    selected_cols = [c for c in selected_cols if c in feat_aligned.columns]

    # Add macro/regime features back
    for c in macro_cols:
        if c in feat_aligned.columns and c not in selected_cols:
            selected_cols.append(c)

    selected_feat_df = feat_aligned[selected_cols]
    print(f"\n  Initial: {initial_count} → After selection: {len(selected_cols)} features")
    print(f"  Physics: {len([c for c in selected_cols if not c.startswith('macro_')])}")
    print(f"  Macro:   {len([c for c in selected_cols if c.startswith('macro_')])}")

    # Save
    sel_path = os.path.join(DATA_PROCESSED, "selected_features.parquet")
    selected_feat_df.to_parquet(sel_path)
    print(f"  Saved selected features → {sel_path}")

    # Feature selection report
    report = pd.DataFrame({
        "feature": feat_filtered.columns,
        "lgbm_importance": [importances.get(c, 0.0) if len(importances) > 0 else 0.0
                            for c in feat_filtered.columns],
        "granger_pass": [c in granger_set for c in feat_filtered.columns],
        "selected":     [c in set(selected_cols) for c in feat_filtered.columns],
    })
    report_path = os.path.join(OUTPUTS_RESULTS, "feature_selection_report.csv")
    report.to_csv(report_path, index=False)
    print(f"  Saved selection report → {report_path}")

    # Feature names json
    names = {str(i): c for i, c in enumerate(selected_cols)}
    with open(os.path.join(DATA_PROCESSED, "selected_feature_names.json"), "w") as f:
        json.dump(names, f, indent=2)

    # Visualizations
    if len(importances) > 0:
        plot_lgbm_importance(importances, OUTPUTS_PLOTS)
    plot_granger_heatmap(pval_df, OUTPUTS_PLOTS)
    plot_feature_selection_summary(initial_count, len(selected_cols), OUTPUTS_PLOTS)

    print("\nPhase 3 complete.")
    return selected_feat_df


if __name__ == "__main__":
    feat_df = pd.read_parquet(os.path.join(DATA_PROCESSED, "physics_features.parquet"))
    returns = pd.read_parquet(os.path.join(DATA_PROCESSED, "returns.parquet"))
    run_phase3(feat_df, returns)
