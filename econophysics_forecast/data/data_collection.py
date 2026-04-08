### data_collection.py — Phase 1: Download, clean, and save data

import os
import json
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    ASSETS, MACRO, START_DATE, END_DATE, OUTLIER_SIGMA,
    DATA_PROCESSED, OUTPUTS_PLOTS
)

plt.style.use("seaborn-v0_8-whitegrid")


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------

def download_ohlcv(tickers: list, start: str, end: str) -> pd.DataFrame:
    """Download adjusted-close OHLCV for a list of tickers.

    Args:
        tickers: list of ticker symbols
        start: start date string 'YYYY-MM-DD'
        end: end date string 'YYYY-MM-DD'

    Returns:
        MultiIndex DataFrame (Date x (OHLCV, Ticker))
    """
    print(f"Downloading {len(tickers)} tickers …")
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=True)
    return raw


def extract_close(raw: pd.DataFrame, tickers: list) -> pd.DataFrame:
    """Extract Close prices and align on common dates.

    Args:
        raw: MultiIndex DataFrame from yfinance
        tickers: list of ticker symbols

    Returns:
        DataFrame [Date x Ticker] of close prices (inner join)
    """
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"][tickers]
    else:
        close = raw[["Close"]]
        close.columns = tickers
    close = close.dropna(how="all").ffill(limit=3)
    # inner join — only keep dates where ALL tickers have data
    close = close.dropna(how="any")
    return close


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute log returns: r_t = log(P_t / P_{t-1}).

    Args:
        prices: DataFrame [Date x Ticker] of prices

    Returns:
        DataFrame [Date x Ticker] of log returns (first row dropped)
    """
    returns = np.log(prices / prices.shift(1)).dropna()
    return returns


def winsorize_returns(returns: pd.DataFrame, sigma: float = 5.0) -> pd.DataFrame:
    """Cap returns at ±sigma standard deviations (replace, do not drop).

    Args:
        returns: DataFrame of log returns
        sigma: number of std devs for cap

    Returns:
        Winsorized DataFrame, same shape as input
    """
    result = returns.copy()
    for col in result.columns:
        mu  = result[col].mean()
        std = result[col].std()
        upper =  mu + sigma * std
        lower =  mu - sigma * std
        result[col] = result[col].clip(lower=lower, upper=upper)
    return result


# ---------------------------------------------------------------------------
# Macro features
# ---------------------------------------------------------------------------

def download_macro(tickers: list, start: str, end: str, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Download macro series and align to asset index.

    Args:
        tickers: macro ticker symbols
        start: start date
        end: end date
        index: DatetimeIndex to align to

    Returns:
        DataFrame [Date x MacroTicker]
    """
    print(f"Downloading macro: {tickers} …")
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"][tickers]
    else:
        close = raw[["Close"]]
        close.columns = tickers
    close = close.reindex(index).ffill(limit=5)
    return close


# ---------------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------------

def plot_normalized_prices(prices: pd.DataFrame, save_dir: str) -> None:
    """Plot all assets normalized to 100 at start.

    Args:
        prices: DataFrame [Date x Ticker]
        save_dir: directory to save PNG
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    norm = prices.div(prices.iloc[0]) * 100
    for col in norm.columns:
        ax.plot(norm.index, norm[col], label=col, linewidth=1.2)
    ax.set_title("Asset Prices — Normalized to 100", fontsize=14)
    ax.set_xlabel("Date")
    ax.set_ylabel("Price Index")
    ax.legend(ncol=4, fontsize=8)
    plt.tight_layout()
    path = os.path.join(save_dir, "normalized_prices.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_return_distributions(returns: pd.DataFrame, save_dir: str) -> None:
    """Plot return histograms with normal overlay for each asset.

    Args:
        returns: DataFrame [Date x Ticker]
        save_dir: directory to save PNG
    """
    n = len(returns.columns)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(14, rows * 3))
    axes = axes.flatten()
    for i, col in enumerate(returns.columns):
        ax = axes[i]
        r = returns[col].dropna()
        ax.hist(r, bins=80, density=True, alpha=0.6, color="steelblue", label="Actual")
        mu, std = r.mean(), r.std()
        x = np.linspace(r.min(), r.max(), 300)
        ax.plot(x, stats.norm.pdf(x, mu, std), "r-", lw=1.5, label="Normal")
        ax.set_title(col, fontsize=10)
        ax.set_xlabel("Log Return")
        ax.tick_params(labelsize=7)
        if i == 0:
            ax.legend(fontsize=7)
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    fig.suptitle("Return Distributions (fat tails visible)", fontsize=13)
    plt.tight_layout()
    path = os.path.join(save_dir, "return_distributions.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_correlation_heatmap(returns: pd.DataFrame, save_dir: str) -> None:
    """Plot pairwise correlation heatmap of returns.

    Args:
        returns: DataFrame [Date x Ticker]
        save_dir: directory to save PNG
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    corr = returns.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, ax=ax, linewidths=0.5, annot_kws={"size": 8})
    ax.set_title("Return Correlation Heatmap", fontsize=13)
    plt.tight_layout()
    path = os.path.join(save_dir, "correlation_heatmap.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_vix_spy(returns: pd.DataFrame, macro: pd.DataFrame, save_dir: str) -> None:
    """Plot VIX time series overlaid on SPY returns.

    Args:
        returns: DataFrame [Date x Ticker] — must include SPY
        macro: DataFrame [Date x MacroTicker] — must include ^VIX
        save_dir: directory to save PNG
    """
    fig, ax1 = plt.subplots(figsize=(14, 5))
    ax1.bar(returns.index, returns["SPY"], color="steelblue", alpha=0.4,
            width=1, label="SPY Log Return")
    ax1.set_ylabel("SPY Log Return", color="steelblue")
    ax1.tick_params(axis="y", labelcolor="steelblue")

    ax2 = ax1.twinx()
    if "^VIX" in macro.columns:
        ax2.plot(macro.index, macro["^VIX"], color="crimson", linewidth=1.2,
                 label="VIX")
        ax2.set_ylabel("VIX", color="crimson")
        ax2.tick_params(axis="y", labelcolor="crimson")

    ax1.set_title("SPY Returns vs VIX", fontsize=13)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=9)
    plt.tight_layout()
    path = os.path.join(save_dir, "vix_spy_overlay.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Main Phase 1 runner
# ---------------------------------------------------------------------------

def run_phase1() -> dict:
    """Execute Phase 1: download, clean, save data and produce visualizations.

    Returns:
        dict with keys: prices, returns, macro, shape_prices, shape_returns
    """
    print("\n" + "=" * 60)
    print("PHASE 1 — Data Collection & Cleaning")
    print("=" * 60)

    # 1. Download OHLCV
    raw = download_ohlcv(ASSETS, START_DATE, END_DATE)
    prices = extract_close(raw, ASSETS)
    print(f"  Prices shape after alignment: {prices.shape}")

    # 2. Log returns + winsorize
    returns = compute_log_returns(prices)
    returns = winsorize_returns(returns, sigma=OUTLIER_SIGMA)
    print(f"  Returns shape: {returns.shape}")

    # 3. Macro
    macro = download_macro(MACRO, START_DATE, END_DATE, returns.index)
    print(f"  Macro shape: {macro.shape}")

    # 4. Save
    prices_path  = os.path.join(DATA_PROCESSED, "prices.parquet")
    returns_path = os.path.join(DATA_PROCESSED, "returns.parquet")
    macro_path   = os.path.join(DATA_PROCESSED, "macro.parquet")
    prices.to_parquet(prices_path)
    returns.to_parquet(returns_path)
    macro.to_parquet(macro_path)
    print(f"  Saved prices  → {prices_path}")
    print(f"  Saved returns → {returns_path}")
    print(f"  Saved macro   → {macro_path}")

    # 5. Visualizations
    plot_normalized_prices(prices, OUTPUTS_PLOTS)
    plot_return_distributions(returns, OUTPUTS_PLOTS)
    plot_correlation_heatmap(returns, OUTPUTS_PLOTS)
    plot_vix_spy(returns, macro, OUTPUTS_PLOTS)

    print("\nPhase 1 complete.")
    return {
        "prices":        prices,
        "returns":       returns,
        "macro":         macro,
        "shape_prices":  prices.shape,
        "shape_returns": returns.shape,
    }


if __name__ == "__main__":
    run_phase1()
