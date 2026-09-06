"""Ensemble blending of trained model predictions.

Loads out-of-fold and test predictions from .output/ for trained models
(e.g., LightGBM, MLP Neural Network, Random Forest), optimizes blending
weights to minimize Log Loss / maximize ROC AUC, and writes the blended
submission to .output/predictions_blend.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import log_loss, roc_auc_score

# Ensure repository root is in sys.path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common import DATA_DIR, ID, OUT, TARGET, clean, load_predictions, score
from src.tracker import log_model


def clip_probs(p, eps=1e-15):
    """Clip probabilities to prevent log loss exploding on extreme predictions."""
    return np.clip(p, eps, 1 - eps)


def find_available_models(model_names=None):
    """Find models that have both oof_*.npy and test_*.npy present in .output/."""
    candidates = model_names or [
        "catboost",
        "lgbm",
        "xgboost",
        "torch_integrate",
        "rf",
        "nn",
        "integrate",
        "baseline",
    ]
    available = []
    for m in candidates:
        if (OUT / f"oof_{m}.npy").exists() and (OUT / f"test_{m}.npy").exists():
            available.append(m)
    return available


def run(model_names=None, metric="log_loss"):
    """Optimize ensemble weights and generate blended test predictions.

    Args:
        model_names: List of model names to include in blend, or None for auto-detect.
        metric: 'log_loss' or 'auc' to optimize weights for.
    """
    train_file = DATA_DIR / "train_clean.csv" if (DATA_DIR / "train_clean.csv").exists() else DATA_DIR / "train.csv"
    y = clean(pd.read_csv(train_file, dtype={ID: str}))[TARGET].to_numpy()

    models = find_available_models(model_names)
    if not models:
        raise SystemExit(
            f"No model predictions found in {OUT}. Run at least one model first "
            "(e.g., python main.py --model lgbm && python main.py --model nn)."
        )

    print(f"Found saved predictions for models: {', '.join(models)}")
    oof = {}
    test = {}
    for m in models:
        oof[m], test[m] = load_predictions(m)
        score(m, y, oof[m])

    # If only one model available, nothing to blend
    if len(models) == 1:
        m = models[0]
        print(f"\nOnly 1 model available ({m}). Writing single-model output as blend.")
        ids = pd.read_csv(DATA_DIR / "test.csv", usecols=[ID], dtype={ID: str})[ID]
        out = pd.DataFrame({ID: ids, "prob_default": test[m]})
        out.to_csv(OUT / "predictions_blend.csv", index=False)
        return {"weights": {m: 1.0}}

    oof_matrix = np.column_stack([oof[m] for m in models])
    test_matrix = np.column_stack([test[m] for m in models])

    # Show correlations between OOF predictions
    if len(models) == 2:
        corr = np.corrcoef(oof[models[0]], oof[models[1]])[0, 1]
        print(f"\nCorrelation between {models[0]} and {models[1]}: {corr:.4f}")

    # Optimize weights to minimize log loss (or -auc)
    def loss_func(weights):
        weights = np.array(weights)
        weights = weights / np.sum(weights)
        blend_oof = oof_matrix @ weights
        if metric == "auc":
            return -roc_auc_score(y, blend_oof)
        return log_loss(y, clip_probs(blend_oof))

    # Initial equal weights
    w0 = np.ones(len(models)) / len(models)
    bounds = [(0, 1) for _ in models]
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

    res = minimize(loss_func, w0, method="SLSQP", bounds=bounds, constraints=constraints)
    best_weights = res.x / np.sum(res.x)

    print(f"\nOptimized blend weights (optimizing {metric}):")
    weights_dict = {}
    for m, w in zip(models, best_weights):
        weights_dict[m] = float(w)
        print(f"  {m:<10}: {w:.4f}")

    blend_oof = clip_probs(oof_matrix @ best_weights)
    blend_test = clip_probs(test_matrix @ best_weights)

    print("\n--- Blend Evaluation ---")
    score("Ensemble Blend", y, blend_oof)

    # Compare with best single model
    single_losses = {m: log_loss(y, clip_probs(oof[m])) for m in models}
    best_single_model = min(single_losses, key=single_losses.get)
    loss_gain = single_losses[best_single_model] - log_loss(y, blend_oof)
    print(f"Log loss improvement over best single model ({best_single_model}): {loss_gain:+.5f}")

    ids = pd.read_csv(DATA_DIR / "test.csv", usecols=[ID], dtype={ID: str})[ID]
    out = pd.DataFrame({ID: ids, "prob_default": blend_test})
    assert len(out) == len(ids) and out["prob_default"].between(0, 1).all()
    out_file = OUT / "predictions_blend.csv"
    out.to_csv(out_file, index=False)
    print(f"\nWrote final submission to {out_file}")
    print(f"Mean predicted probability: {blend_test.mean():.4f}")

    weights_summary = ", ".join([f"{k}:{v:.3f}" for k, v in weights_dict.items() if v > 0.005])
    log_model(
        name=f"Ensemble Blend ({len(models)}-way)",
        auc=roc_auc_score(y, blend_oof),
        log_loss=log_loss(y, blend_oof),
        training_time_sec=0.5,
        notes=f"SLSQP weights: {weights_summary}",
    )

    return {"weights": weights_dict, "oof": blend_oof, "test": blend_test}


def main():
    run()


if __name__ == "__main__":
    main()
