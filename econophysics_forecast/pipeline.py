### pipeline.py — Master runner: executes all phases end-to-end

import os
import time
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import DATA_PROCESSED, OUTPUTS_RESULTS

import pandas as pd


def update_claude_md(text: str, claude_md_path: str = None) -> None:
    """Append text to CLAUDE.md (never overwrite).

    Args:
        text: markdown text to append
        claude_md_path: path to CLAUDE.md file
    """
    if claude_md_path is None:
        claude_md_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "CLAUDE.md")
    with open(claude_md_path, "a", encoding="utf-8") as f:
        f.write("\n" + text + "\n")
    print(f"  Updated CLAUDE.md")


def run_all():
    """Run the complete econophysics forecasting pipeline.

    Executes Phases 1-7 sequentially, updating CLAUDE.md after each.
    """
    total_start = time.time()

    from datetime import datetime
    session_start = datetime.now().strftime("%Y-%m-%d %H:%M")

    # -----------------------------------------------------------------------
    # PHASE 1 — Data
    # -----------------------------------------------------------------------
    from data.data_collection import run_phase1
    p1 = run_phase1()

    update_claude_md(f"""
## Completed: Phase 1 — Data
- Assets: 8 ETFs + 3 macro (VIX, TNX, DXY)
- Date range: 2005-2024
- Shape prices: {p1['shape_prices']}
- Shape returns: {p1['shape_returns']}
- Issues: None
""")

    # -----------------------------------------------------------------------
    # PHASE 2 — Features
    # -----------------------------------------------------------------------
    from features.physics_features import run_phase2
    # Pass macro so VIX/TNX/DXY regime features are included (were unused before)
    feat_df = run_phase2(p1["returns"], p1["prices"], macro=p1["macro"])

    update_claude_md(f"""
## Completed: Phase 2 — Features
- Features computed: Hurst, SampEn, DFA, TailLeft, TailRight, RV, RV5, RV21, PermEn, Temperature, Illiquidity
- Feature matrix shape: {feat_df.shape}
- Cache location: features/cache/
""")

    # -----------------------------------------------------------------------
    # PHASE 3 — Feature Selection
    # -----------------------------------------------------------------------
    from features.feature_selection import run_phase3
    selected_df = run_phase3(feat_df, p1["returns"])

    update_claude_md(f"""
## Completed: Phase 3 — Feature Selection
- Initial features: {feat_df.shape[1]}
- Selected features: {selected_df.shape[1]}
- Selected feature names: {list(selected_df.columns)}
""")

    # -----------------------------------------------------------------------
    # PHASE 4 — Baselines
    # -----------------------------------------------------------------------
    from models.baselines import run_phase4
    baseline_results = run_phase4(selected_df, p1["returns"])

    update_claude_md(f"""
## Completed: Phase 4 — Baselines
- Models: ARIMA, GARCH(1,1), LightGBM
- Results saved: outputs/results/baseline_results.csv
""")

    # -----------------------------------------------------------------------
    # PHASE 5+6 — Model Training
    # -----------------------------------------------------------------------
    train_start = time.time()
    from training.trainer import run_phase6
    result = run_phase6(p1["prices"], selected_df, p1["returns"])
    model, training_log, test_loader, index, price_arr, phys_arr, ret_arr, split_info = result
    training_time_min = (time.time() - train_start) / 60
    best_epoch = max(range(len(training_log)), key=lambda i: -training_log[i]["val_loss"])

    update_claude_md(f"""
## Completed: Phases 5+6 — Model Training
- Architecture: HybridTransformer (PatchEmbed + CrossAttention)
- Best epoch: {best_epoch}
- Best val_loss: {training_log[best_epoch]['val_loss']:.6f}
- Training time: {training_time_min:.1f} min
""")

    # -----------------------------------------------------------------------
    # PHASE 7 — Evaluation
    # -----------------------------------------------------------------------
    from evaluation.evaluator import run_phase7
    final_results = run_phase7(
        model=model,
        training_log=training_log,
        best_epoch=best_epoch,
        price_arr=price_arr,
        phys_arr=phys_arr,
        ret_arr=ret_arr,
        index=index,
        split_info=split_info,
        feat_names=list(selected_df.columns),
        baseline_results=baseline_results,
        training_time_min=training_time_min,
    )

    total_min = (time.time() - total_start) / 60
    update_claude_md(f"""
## Completed: Phase 7 — Evaluation
- Test MAE: {final_results.get('mae', 'N/A')}
- Test RMSE: {final_results.get('rmse', 'N/A')}
- Directional Accuracy: {final_results.get('directional_accuracy', 'N/A')}
- Sharpe Ratio: {final_results.get('sharpe_ratio', 'N/A')}
- Beats ARIMA by: {final_results.get('beats_arima_by', 'N/A')}
- All plots saved: outputs/plots/

## Session Log — {session_start}
### Completed this session:
- Phases 1-7 (full pipeline)
### Current status:
- Next step: Phase 8 — Notebook Assembly (done inline in full_pipeline.ipynb)
### File state:
- All phase outputs saved in econophysics_forecast/
### Metrics so far:
- Test DA: {final_results.get('directional_accuracy', 'N/A')}
- Test Sharpe: {final_results.get('sharpe_ratio', 'N/A')}
### Issues / TODOs:
- None blocking
""")

    print(f"\n{'='*60}")
    print(f"PIPELINE COMPLETE — Total time: {total_min:.1f} min")
    print(f"{'='*60}")
    return final_results


if __name__ == "__main__":
    run_all()
