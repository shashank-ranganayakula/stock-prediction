### physics_features.py — Phase 2: Econophysics feature engineering

import os
import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from joblib import Parallel, delayed
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    ASSETS, ROLLING_WINDOW, SAMPEN_M, SAMPEN_R_FACTOR,
    DFA_SCALES, TAIL_QUANTILE, PERMEN_ORDER, PERMEN_DELAY,
    FEATURES_CACHE, DATA_PROCESSED, OUTPUTS_PLOTS
)

plt.style.use("seaborn-v0_8-whitegrid")
warnings.filterwarnings("ignore")


# ===========================================================================
# Tier 1 Feature Functions
# ===========================================================================

def hurst_rs(series: np.ndarray) -> float:
    """Compute Hurst exponent via Rescaled Range (R/S) analysis.

    Args:
        series: 1D numpy array of returns (length = window)

    Returns:
        Hurst exponent in [0, 1]; 0.5 on error
    """
    n = len(series)
    if n < 20:
        return 0.5
    try:
        lags = range(2, max(3, n // 4))
        rs_vals = []
        lag_vals = []
        for lag in lags:
            sub = series[:lag]
            mean_sub = np.mean(sub)
            deviations = np.cumsum(sub - mean_sub)
            R = deviations.max() - deviations.min()
            S = np.std(sub, ddof=1)
            if S > 0 and R > 0:
                rs_vals.append(np.log(R / S))
                lag_vals.append(np.log(lag))
        if len(rs_vals) < 3:
            return 0.5
        slope, _, _, _, _ = stats.linregress(lag_vals, rs_vals)
        return float(np.clip(slope, 0.0, 1.0))
    except Exception:
        return 0.5


def sample_entropy(series: np.ndarray, m: int = 2, r_factor: float = 0.2) -> float:
    """Compute Sample Entropy (SampEn).

    Args:
        series: 1D numpy array
        m: embedding dimension
        r_factor: tolerance as fraction of std

    Returns:
        SampEn value; NaN on error
    """
    n = len(series)
    r = r_factor * np.std(series, ddof=1)
    if r == 0 or n < 2 * (m + 1):
        return np.nan
    try:
        def _count_templates(m_):
            count = 0
            templates = np.array([series[i:i + m_] for i in range(n - m_)])
            for i in range(len(templates)):
                diffs = np.abs(templates - templates[i]).max(axis=1)
                count += np.sum(diffs <= r) - 1  # exclude self
            return count

        B = _count_templates(m)
        A = _count_templates(m + 1)
        if B == 0:
            return np.nan
        return float(-np.log((A + 1e-10) / (B + 1e-10)))
    except Exception:
        return np.nan


def dfa_exponent(series: np.ndarray, scales: list) -> float:
    """Compute DFA scaling exponent alpha.

    Args:
        series: 1D numpy array of returns
        scales: list of window sizes for DFA

    Returns:
        DFA exponent alpha; 0.5 on error
    """
    try:
        y = np.cumsum(series - np.mean(series))
        flucts = []
        valid_scales = []
        for s in scales:
            if s >= len(series):
                continue
            n_seg = len(y) // s
            if n_seg < 2:
                continue
            rms = []
            for seg in range(n_seg):
                seg_y = y[seg * s:(seg + 1) * s]
                x_seg = np.arange(s)
                coef  = np.polyfit(x_seg, seg_y, 1)
                trend = np.polyval(coef, x_seg)
                rms.append(np.sqrt(np.mean((seg_y - trend) ** 2)))
            flucts.append(np.log(np.mean(rms) + 1e-12))
            valid_scales.append(np.log(s))
        if len(valid_scales) < 2:
            return 0.5
        slope, _, _, _, _ = stats.linregress(valid_scales, flucts)
        return float(np.clip(slope, 0.0, 2.0))
    except Exception:
        return 0.5


def power_law_tails(series: np.ndarray, q: float = 0.10) -> tuple:
    """Fit power-law (Pareto) to left and right tails.

    Args:
        series: 1D numpy array of returns
        q: quantile for tail definition (e.g. 0.10 = bottom/top 10%)

    Returns:
        (left_alpha, right_alpha) tuple
    """
    try:
        left_tail  = -series[series <= np.quantile(series, q)]
        right_tail =  series[series >= np.quantile(series, 1 - q)]

        def _fit_pareto(data):
            data = data[data > 0]
            if len(data) < 5:
                return np.nan
            shape, loc, scale = stats.pareto.fit(data, floc=0)
            return float(shape)

        return _fit_pareto(left_tail), _fit_pareto(right_tail)
    except Exception:
        return np.nan, np.nan


def realized_volatility(series: np.ndarray, annualize: bool = True) -> float:
    """Compute Realized Volatility from daily returns.

    Args:
        series: 1D numpy array of log returns
        annualize: if True multiply by sqrt(252 / len(series))

    Returns:
        RV scalar
    """
    rv = np.sqrt(np.sum(series ** 2))
    if annualize:
        rv *= np.sqrt(252 / len(series))
    return float(rv)


def permutation_entropy(series: np.ndarray, order: int = 3, delay: int = 1) -> float:
    """Compute Permutation Entropy.

    Args:
        series: 1D numpy array
        order: embedding order m
        delay: time delay tau

    Returns:
        Normalized permutation entropy in [0, 1]
    """
    try:
        n = len(series)
        permutations = {}
        for i in range(n - (order - 1) * delay):
            pattern = tuple(
                np.argsort(series[i:i + order * delay:delay])
            )
            permutations[pattern] = permutations.get(pattern, 0) + 1
        total = sum(permutations.values())
        probs = np.array(list(permutations.values())) / total
        pe = -np.sum(probs * np.log2(probs + 1e-12))
        max_pe = np.log2(np.math.factorial(order))
        return float(pe / max_pe) if max_pe > 0 else 0.0
    except Exception:
        return np.nan


# ===========================================================================
# Tier 2 Feature Functions
# ===========================================================================

def market_temperature(series: np.ndarray) -> float:
    """Compute market temperature T = sigma^2 / |mu|.

    Args:
        series: 1D numpy array of returns

    Returns:
        Temperature, clipped to [0, 100]
    """
    mu  = np.mean(series)
    var = np.var(series, ddof=1)
    if abs(mu) < 1e-10:
        return 100.0
    return float(np.clip(var / abs(mu), 0.0, 100.0))


def amihud_illiquidity(returns: np.ndarray, volumes: np.ndarray) -> float:
    """Compute Amihud illiquidity ratio.

    Args:
        returns: 1D array of log returns
        volumes: 1D array of trading volumes (same length)

    Returns:
        ILLIQ scalar; NaN if volumes unavailable
    """
    try:
        vol = np.where(volumes > 0, volumes, np.nan)
        illiq = np.nanmean(np.abs(returns) / vol)
        return float(illiq)
    except Exception:
        return np.nan


# ===========================================================================
# Per-asset rolling feature computation
# ===========================================================================

def compute_features_for_asset(
    returns_col: pd.Series,
    volume_col:  pd.Series | None,
    window: int,
    asset_name: str,
) -> pd.DataFrame:
    """Compute all Tier 1 + Tier 2 rolling features for a single asset.

    Args:
        returns_col: Series of log returns (DatetimeIndex)
        volume_col: Series of volumes (same index), or None
        window: rolling window size in days
        asset_name: ticker string (used for column naming)

    Returns:
        DataFrame [T-window rows x num_features] with prefixed column names
    """
    n = len(returns_col)
    arr = returns_col.values
    vol_arr = volume_col.values if volume_col is not None else None

    records = []
    for i in tqdm(range(window, n), desc=f"  {asset_name}", leave=False):
        w = arr[i - window:i]

        h   = hurst_rs(w)
        se  = sample_entropy(w, m=SAMPEN_M, r_factor=SAMPEN_R_FACTOR)
        dfa = dfa_exponent(w, DFA_SCALES)
        lt, rt = power_law_tails(w, q=TAIL_QUANTILE)
        rv  = realized_volatility(w)
        rv5 = realized_volatility(arr[max(0, i - 5):i])
        rv21 = realized_volatility(arr[max(0, i - 21):i])
        pe  = permutation_entropy(w, order=PERMEN_ORDER, delay=PERMEN_DELAY)
        tmp = market_temperature(w)

        illiq = np.nan
        if vol_arr is not None:
            v_w = vol_arr[i - window:i]
            illiq = amihud_illiquidity(w, v_w)

        records.append({
            f"{asset_name}_hurst":       h,
            f"{asset_name}_sampen":      se,
            f"{asset_name}_dfa":         dfa,
            f"{asset_name}_tail_left":   lt,
            f"{asset_name}_tail_right":  rt,
            f"{asset_name}_rv":          rv,
            f"{asset_name}_rv5":         rv5,
            f"{asset_name}_rv21":        rv21,
            f"{asset_name}_permen":      pe,
            f"{asset_name}_temp":        tmp,
            f"{asset_name}_illiq":       illiq,
        })

    index = returns_col.index[window:]
    return pd.DataFrame(records, index=index)


# ===========================================================================
# Visualizations
# ===========================================================================

def plot_hurst_series(feat_df: pd.DataFrame, save_dir: str) -> None:
    """Plot SPY Hurst exponent time series with 0.5 reference.

    Args:
        feat_df: feature DataFrame (must contain SPY_hurst column)
        save_dir: output directory
    """
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(feat_df.index, feat_df["SPY_hurst"], linewidth=1.0, color="steelblue",
            label="SPY Hurst (H)")
    ax.axhline(0.5, color="crimson", linestyle="--", linewidth=1.2, label="H=0.5 (random walk)")
    ax.fill_between(feat_df.index, feat_df["SPY_hurst"], 0.5,
                    where=feat_df["SPY_hurst"] > 0.5, alpha=0.2, color="green", label="Trending")
    ax.fill_between(feat_df.index, feat_df["SPY_hurst"], 0.5,
                    where=feat_df["SPY_hurst"] < 0.5, alpha=0.2, color="orange", label="Mean-reverting")
    ax.set_title("SPY Hurst Exponent (R/S Analysis)", fontsize=13)
    ax.set_ylabel("Hurst Exponent")
    ax.legend(fontsize=9)
    plt.tight_layout()
    path = os.path.join(save_dir, "hurst_spy.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_sampen_vs_rv(feat_df: pd.DataFrame, save_dir: str) -> None:
    """Scatter plot of SPY Sample Entropy vs Realized Volatility.

    Args:
        feat_df: feature DataFrame
        save_dir: output directory
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    x = feat_df["SPY_rv"].values
    y = feat_df["SPY_sampen"].values
    mask = np.isfinite(x) & np.isfinite(y)
    sc = ax.scatter(x[mask], y[mask], c=np.arange(mask.sum()),
                    cmap="viridis", alpha=0.4, s=6)
    plt.colorbar(sc, ax=ax, label="Time index")
    ax.set_xlabel("Realized Volatility (SPY)")
    ax.set_ylabel("Sample Entropy (SPY)")
    ax.set_title("SampEn vs RV — SPY", fontsize=13)
    plt.tight_layout()
    path = os.path.join(save_dir, "sampen_vs_rv.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_tier1_grid(feat_df: pd.DataFrame, save_dir: str) -> None:
    """Grid of Tier 1 features for SPY only.

    Args:
        feat_df: feature DataFrame
        save_dir: output directory
    """
    spy_cols = [c for c in feat_df.columns if c.startswith("SPY_")]
    n = len(spy_cols)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(15, rows * 3))
    axes = axes.flatten()
    for i, col in enumerate(spy_cols):
        ax = axes[i]
        ax.plot(feat_df.index, feat_df[col], linewidth=0.8, color="steelblue")
        ax.set_title(col.replace("SPY_", ""), fontsize=10)
        ax.tick_params(labelsize=7)
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    fig.suptitle("SPY — All Physics Features", fontsize=13)
    plt.tight_layout()
    path = os.path.join(save_dir, "physics_features_grid.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_feature_correlation(feat_df: pd.DataFrame, save_dir: str) -> None:
    """Heatmap of feature correlations.

    Args:
        feat_df: feature DataFrame
        save_dir: output directory
    """
    fig, ax = plt.subplots(figsize=(16, 14))
    corr = feat_df.corr()
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax,
                linewidths=0.2, xticklabels=True, yticklabels=True)
    ax.set_title("Physics Feature Correlation Heatmap", fontsize=13)
    ax.tick_params(axis="x", rotation=90, labelsize=6)
    ax.tick_params(axis="y", labelsize=6)
    plt.tight_layout()
    path = os.path.join(save_dir, "feature_correlation_heatmap.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_rolling_feature_stats(feat_df: pd.DataFrame, save_dir: str) -> None:
    """Rolling mean ± std of SPY features over time.

    Args:
        feat_df: feature DataFrame
        save_dir: output directory
    """
    spy_cols = [c for c in feat_df.columns if c.startswith("SPY_")]
    n = len(spy_cols)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(15, rows * 3))
    axes = axes.flatten()
    roll = 126  # 6-month rolling
    for i, col in enumerate(spy_cols):
        ax = axes[i]
        s = feat_df[col]
        rm = s.rolling(roll).mean()
        rs = s.rolling(roll).std()
        ax.plot(s.index, rm, color="steelblue", linewidth=1.0, label="Rolling mean")
        ax.fill_between(s.index, rm - rs, rm + rs, alpha=0.25, color="steelblue")
        ax.set_title(col.replace("SPY_", ""), fontsize=9)
        ax.tick_params(labelsize=7)
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    fig.suptitle("SPY Rolling Feature Statistics (mean ± 1σ, 126-day window)", fontsize=12)
    plt.tight_layout()
    path = os.path.join(save_dir, "rolling_feature_stats.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


# ===========================================================================
# Main Phase 2 runner
# ===========================================================================

def add_macro_features(feat_df: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
    """Add VIX, TNX, DXY regime features to the physics feature matrix.

    These are the most important regime indicators and were previously unused.
    VIX level tells the model which volatility regime it is in (high/low).
    VIX percentile captures relative extremes (was 80th percentile → stress).
    TNX and DXY changes provide rate-cycle and dollar-cycle regime context.

    Args:
        feat_df: existing physics feature DataFrame [T x existing_features]
        macro: macro DataFrame [T x (^VIX, ^TNX, DX-Y.NYB)]

    Returns:
        feat_df with macro columns appended
    """
    macro_aligned = macro.reindex(feat_df.index).ffill(limit=5)

    # VIX features
    if "^VIX" in macro_aligned.columns:
        vix = macro_aligned["^VIX"]
        feat_df["macro_vix_level"]     = vix.values
        feat_df["macro_vix_change"]    = vix.pct_change(1).values          # 1-day VIX change
        feat_df["macro_vix_change5"]   = vix.pct_change(5).values          # 5-day VIX change
        # Rolling 252-day percentile: 0=calm, 1=extreme stress
        feat_df["macro_vix_pct252"]    = vix.rolling(252).rank(pct=True).values
        feat_df["macro_vix_regime"]    = (vix > 20).astype(float).values   # 1=elevated vol regime

    # 10-Year Treasury yield change (rate-cycle signal)
    if "^TNX" in macro_aligned.columns:
        tnx = macro_aligned["^TNX"]
        feat_df["macro_tnx_change"]  = tnx.diff(1).values
        feat_df["macro_tnx_change5"] = tnx.diff(5).values
        feat_df["macro_tnx_level"]   = tnx.values

    # Dollar index change (risk-on/risk-off signal)
    if "DX-Y.NYB" in macro_aligned.columns:
        dxy = macro_aligned["DX-Y.NYB"]
        feat_df["macro_dxy_change"]  = dxy.pct_change(1).values
        feat_df["macro_dxy_change5"] = dxy.pct_change(5).values

    n_added = sum(1 for c in feat_df.columns if c.startswith("macro_"))
    print(f"  Added {n_added} macro/regime features (VIX, TNX, DXY)")
    return feat_df


def run_phase2(returns: pd.DataFrame, prices: pd.DataFrame | None = None,
               macro: pd.DataFrame | None = None) -> pd.DataFrame:
    """Execute Phase 2: compute econophysics features for all assets.

    Args:
        returns: DataFrame [Date x Ticker] of log returns
        prices: Optional DataFrame with volume (not used if None)
        macro: Optional macro DataFrame (^VIX, ^TNX, DX-Y.NYB) — injected as
               regime features if provided

    Returns:
        feature_df: DataFrame [T-W x all_features]
    """
    print("\n" + "=" * 60)
    print("PHASE 2 — Econophysics Feature Engineering")
    print("=" * 60)

    cache_path = os.path.join(FEATURES_CACHE, "physics_features.parquet")

    # Invalidate cache if macro was provided but not previously included
    macro_cache_flag = os.path.join(FEATURES_CACHE, "has_macro.flag")
    cache_has_macro = os.path.exists(macro_cache_flag)
    if os.path.exists(cache_path) and (macro is None or cache_has_macro):
        print(f"  Loading cached features from {cache_path}")
        feat_df = pd.read_parquet(cache_path)
        return feat_df

    # Download volumes via yfinance for illiquidity
    import yfinance as yf
    volumes = {}
    for ticker in ASSETS:
        try:
            v = yf.download(ticker, start=returns.index[0].strftime("%Y-%m-%d"),
                            end=returns.index[-1].strftime("%Y-%m-%d"),
                            auto_adjust=True, progress=False)["Volume"]
            volumes[ticker] = v.reindex(returns.index).ffill()
        except Exception:
            volumes[ticker] = None

    # Compute per-asset features in parallel (n_jobs=2 for T4 safety)
    results = Parallel(n_jobs=2)(
        delayed(compute_features_for_asset)(
            returns[asset],
            volumes.get(asset),
            ROLLING_WINDOW,
            asset
        )
        for asset in ASSETS
    )

    feat_df = pd.concat(results, axis=1)

    # Forward fill NaN up to 3, then drop leading NaNs
    feat_df = feat_df.ffill(limit=3).dropna(how="all")

    # Add macro/regime features (VIX, TNX, DXY) — were unused before
    if macro is not None:
        feat_df = add_macro_features(feat_df, macro)
        open(macro_cache_flag, "w").close()  # mark cache as having macro

    # Save to cache
    feat_df.to_parquet(cache_path)
    print(f"  Saved feature cache → {cache_path}")

    # Save feature names
    names_path = os.path.join(FEATURES_CACHE, "feature_names.json")
    with open(names_path, "w") as f:
        json.dump({str(i): col for i, col in enumerate(feat_df.columns)}, f, indent=2)
    print(f"  Saved feature names → {names_path}")

    # Also save to processed dir
    processed_path = os.path.join(DATA_PROCESSED, "physics_features.parquet")
    feat_df.to_parquet(processed_path)
    print(f"  Saved → {processed_path}")

    print(f"\n  Feature matrix shape: {feat_df.shape}")
    print(f"  Features per asset:  {feat_df.shape[1] // len(ASSETS)}")
    print(f"  Total features:      {feat_df.shape[1]}")

    # Visualizations
    plot_hurst_series(feat_df, OUTPUTS_PLOTS)
    plot_sampen_vs_rv(feat_df, OUTPUTS_PLOTS)
    plot_tier1_grid(feat_df, OUTPUTS_PLOTS)
    plot_feature_correlation(feat_df, OUTPUTS_PLOTS)
    plot_rolling_feature_stats(feat_df, OUTPUTS_PLOTS)

    print("\nPhase 2 complete.")
    return feat_df


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    returns = pd.read_parquet(os.path.join(DATA_PROCESSED, "returns.parquet"))
    run_phase2(returns)
