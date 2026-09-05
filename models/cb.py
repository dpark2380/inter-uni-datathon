"""CatBoost default-probability model.

Employs symmetric (oblivious) decision trees with native categorical support
and ordered boosting, providing low-overfitting models decorrelated from LightGBM.

Ready for local CPU or Kaggle GPU acceleration (task_type='GPU').
"""

import sys
import time
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common import CATS, folds, load, save, score
from src.tracker import log_model

SEEDS = (0, 1, 2)
PARAMS = dict(
    iterations=2500,
    learning_rate=0.03,
    depth=5,
    l2_leaf_reg=15,
    random_strength=0.8,
    bagging_temperature=0.2,
    eval_metric="Logloss",
    loss_function="Logloss",
    verbose=False,
    thread_count=-1,
)


def run(seeds=SEEDS, use_gpu=False):
    t0 = time.time()
    X, y, X_test, ids = load()

    params = PARAMS.copy()
    if use_gpu:
        params["task_type"] = "GPU"

    cat_indices = [X.columns.get_loc(c) for c in CATS]
    # For CatBoost, fill NaNs in numeric columns with median or allow CatBoost to handle them
    num = [c for c in X.columns if c not in CATS]
    for df in (X, X_test):
        df[num] = df[num].replace([np.inf, -np.inf], np.nan)
        df[CATS] = df[CATS].astype(int)

    seeds_list = list(seeds)
    oof = np.zeros(len(X))
    test_pred = np.zeros(len(X_test))
    splits = list(folds(X, y))
    n_models = len(splits) * len(seeds_list)

    print(f"--- Training CatBoost ({len(splits)} folds x {len(seeds_list)} seeds, GPU={use_gpu}) ---")
    test_pool = Pool(X_test, cat_features=cat_indices)

    rounds = []
    for fold, (tr, va) in enumerate(splits, 1):
        tr_pool = Pool(X.iloc[tr], y[tr], cat_features=cat_indices)
        va_pool = Pool(X.iloc[va], y[va], cat_features=cat_indices)
        for seed in seeds_list:
            cb = CatBoostClassifier(**params, random_seed=seed)
            cb.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=150, verbose=False)
            oof[va] += cb.predict_proba(va_pool)[:, 1] / len(seeds_list)
            test_pred += cb.predict_proba(test_pool)[:, 1] / n_models
            rounds.append(cb.get_best_iteration() or params["iterations"])
        print(f"fold {fold}  auc {roc_auc_score(y[va], oof[va]):.5f}")

    # Refit on all 24,000 samples at the average best iteration
    print("\nRefitting CatBoost on 100% of training data...")
    full_pool = Pool(X, y, cat_features=cat_indices)
    full_pred = np.zeros(len(X_test))
    avg_iters = max(100, int(np.mean(rounds)))
    for seed in seeds_list:
        full = CatBoostClassifier(**{**params, "iterations": avg_iters}, random_seed=seed)
        full.fit(full_pool, verbose=False)
        full_pred += full.predict_proba(test_pool)[:, 1] / len(seeds_list)
    preds = 0.5 * test_pred + 0.5 * full_pred

    train_time = time.time() - t0
    print()
    metrics = score("catboost OOF", y, oof)
    save("catboost", oof, preds, ids)
    print(f"base rate {y.mean():.4f}  mean predicted {preds.mean():.4f}")

    log_model(
        name="CatBoost",
        auc=metrics["auc"],
        log_loss=metrics["log_loss"],
        training_time_sec=train_time,
        notes=f"Depth 5, L2 15, {len(seeds_list)} seeds, early stopping 150 (GPU={use_gpu})",
    )
    return metrics, oof, test_pred


def main():
    run()


if __name__ == "__main__":
    main()
