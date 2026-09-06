"""Stacked Meta-Learner on Out-Of-Fold Log-Odds.

Transforms base model probabilities into unconstrained log-odds space:
    z_i = logit(p_i) = log(p_i / (1 - p_i))
and trains an L2-regularized Logistic Regression meta-learner to learn optimal
non-linear ensemble weights while preventing probability distortion.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common import DATA_DIR, ID, OUT, TARGET, clean, load_predictions, score
from src.tracker import log_model


def clip_probs(p, eps=1e-6):
    return np.clip(p, eps, 1 - eps)


def run(model_names=None):
    t0 = time.time()
    train_file = DATA_DIR / "train_clean.csv" if (DATA_DIR / "train_clean.csv").exists() else DATA_DIR / "train.csv"
    y = clean(pd.read_csv(train_file, dtype={ID: str}))[TARGET].to_numpy()

    # Discover all saved models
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

    if len(available) < 2:
        raise SystemExit(f"Stacking requires at least 2 trained models with saved OOF arrays. Found: {available}")

    print(f"--- Fitting Stacking Meta-Learner on {len(available)} models: {', '.join(available)} ---")

    oof_dict = {}
    test_dict = {}
    for m in available:
        oof_dict[m], test_dict[m] = load_predictions(m)

    # Convert probabilities to log-odds
    X_meta_train = np.column_stack([logit(clip_probs(oof_dict[m])) for m in available])
    X_meta_test = np.column_stack([logit(clip_probs(test_dict[m])) for m in available])

    # Fit L2 regularized Logistic Regression meta-learner
    meta_model = LogisticRegression(C=1.0, max_iter=1000, random_state=0)
    meta_model.fit(X_meta_train, y)

    stack_oof = meta_model.predict_proba(X_meta_train)[:, 1]
    stack_test = meta_model.predict_proba(X_meta_test)[:, 1]

    print("\nLearned Stacking Coefficients (Log-Odds space):")
    for name, coef in zip(available, meta_model.coef_[0]):
        print(f"  {name:<12}: {coef:+.4f}")
    print(f"  Intercept   : {meta_model.intercept_[0]:+.4f}")

    train_time = time.time() - t0
    print()
    metrics = score("stacking OOF", y, stack_oof)

    ids = pd.read_csv(DATA_DIR / "test.csv", usecols=[ID], dtype={ID: str})[ID]
    out = pd.DataFrame({ID: ids, "prob_default": stack_test})
    out_file = OUT / "predictions_stack.csv"
    out.to_csv(out_file, index=False)
    np.save(OUT / "oof_stack.npy", stack_oof)
    np.save(OUT / "test_stack.npy", stack_test)
    print(f"Wrote stacked submission to {out_file}")

    log_model(
        name="Stacked Meta-Learner",
        auc=metrics["auc"],
        log_loss=metrics["log_loss"],
        training_time_sec=train_time,
        notes=f"LogisticRegression meta-learner on {len(available)} log-odds models",
    )
    return metrics, stack_oof, stack_test


def main():
    run()


if __name__ == "__main__":
    main()
