"""XGBoost default-probability model.

Exact gradient boosting with histogram tree method, L1/L2 shrinkage,
subsampling, and early stopping. Supports CPU and Kaggle GPU (device='cuda').
"""

import sys
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common import CATS, folds, load, save, score
from src.tracker import log_model

SEEDS = (0, 1, 2)
PARAMS = dict(
    objective="binary:logistic",
    eval_metric="logloss",
    learning_rate=0.03,
    max_depth=4,
    min_child_weight=50,
    subsample=0.8,
    colsample_bytree=0.6,
    reg_lambda=25.0,
    reg_alpha=2.0,
    n_estimators=2500,
    tree_method="hist",
    enable_categorical=True,
    n_jobs=-1,
)


def run(seeds=SEEDS, use_gpu=False):
    t0 = time.time()
    X, y, X_test, ids = load()

    params = PARAMS.copy()
    if use_gpu:
        params["device"] = "cuda"

    for c in CATS:
        X[c] = X[c].astype("category")
        X_test[c] = X_test[c].astype("category")

    num = [c for c in X.columns if c not in CATS]
    for df in (X, X_test):
        df[num] = df[num].replace([np.inf, -np.inf], np.nan)

    seeds_list = list(seeds)
    oof = np.zeros(len(X))
    test_pred = np.zeros(len(X_test))
    rounds = []
    splits = list(folds(X, y))
    n_models = len(splits) * len(seeds_list)

    print(f"--- Training XGBoost ({len(splits)} folds x {len(seeds_list)} seeds, GPU={use_gpu}) ---")
    for fold, (tr, va) in enumerate(splits, 1):
        for seed in seeds_list:
            clf = xgb.XGBClassifier(**params, random_state=seed, early_stopping_rounds=150)
            clf.fit(
                X.iloc[tr],
                y[tr],
                eval_set=[(X.iloc[va], y[va])],
                verbose=False,
            )
            oof[va] += clf.predict_proba(X.iloc[va])[:, 1] / len(seeds_list)
            test_pred += clf.predict_proba(X_test)[:, 1] / n_models
            rounds.append(clf.best_iteration or params["n_estimators"])
        print(f"fold {fold}  auc {roc_auc_score(y[va], oof[va]):.5f}")

    # Refit on all 24,000 samples at the average best iteration
    print("\nRefitting XGBoost on 100% of training data...")
    full_pred = np.zeros(len(X_test))
    avg_iters = max(100, int(np.mean(rounds)))
    for seed in seeds_list:
        full = xgb.XGBClassifier(**{**params, "n_estimators": avg_iters}, random_state=seed)
        full.fit(X, y, verbose=False)
        full_pred += full.predict_proba(X_test)[:, 1] / len(seeds_list)
    preds = 0.5 * test_pred + 0.5 * full_pred

    train_time = time.time() - t0
    print()
    metrics = score("xgboost OOF", y, oof)
    save("xgboost", oof, preds, ids)
    print(f"base rate {y.mean():.4f}  mean predicted {preds.mean():.4f}")

    log_model(
        name="XGBoost",
        auc=metrics["auc"],
        log_loss=metrics["log_loss"],
        training_time_sec=train_time,
        notes=f"Depth 4, L2 25, subsample 0.8, {len(seeds_list)} seeds, early stopping 150 (GPU={use_gpu})",
    )
    return metrics, oof, test_pred


def main():
    run()


if __name__ == "__main__":
    main()
