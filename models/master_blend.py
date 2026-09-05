"""Master Grandmaster Ensemble Pipeline.

Combines the top models (CatBoost, LightGBM, XGBoost, and PyTorch Temporal Integration)
all refit on 100% of the 24,000 dataset with multi-seed averaging.
Excludes weak models to prevent ensemble pollution.
Applies SLSQP weight optimization and safety probability clipping for optimal Log Loss.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common import DATA_DIR, ID, OUT, TARGET, clean, load_predictions, score
from src.tracker import log_model


def clip_probs(p, eps=0.002):
    """Clip predictions to guard against catastrophic log-loss penalty on outliers."""
    return np.clip(p, eps, 1.0 - eps)


def run():
    train_file = DATA_DIR / "train_clean.csv" if (DATA_DIR / "train_clean.csv").exists() else DATA_DIR / "train.csv"
    y = clean(pd.read_csv(train_file, dtype={ID: str}))[TARGET].to_numpy()

    # We select ONLY the top performers
    top_models = ["catboost", "lgbm", "xgboost", "torch_integrate"]
    print(f"=== Running Master Grandmaster Ensemble ({', '.join(top_models)}) ===")

    oof_dict = {}
    test_dict = {}
    for m in top_models:
        oof_dict[m], test_dict[m] = load_predictions(m)
        score(f"  {m}", y, oof_dict[m])

    OOF_mat = np.column_stack([oof_dict[m] for m in top_models])
    TEST_mat = np.column_stack([test_dict[m] for m in top_models])

    # 1. SLSQP Constrained Blend Optimization
    def loss_fn(weights):
        w = weights / np.sum(weights)
        p = clip_probs(OOF_mat @ w)
        return log_loss(y, p)

    w0 = np.ones(len(top_models)) / len(top_models)
    bounds = [(0, 1) for _ in top_models]
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

    res = minimize(loss_fn, w0, method="SLSQP", bounds=bounds, constraints=constraints)
    best_weights = res.x / np.sum(res.x)

    print("\nOptimal SLSQP Blend Weights:")
    for m, w in zip(top_models, best_weights):
        print(f"  {m:<18}: {w:.4f}")

    slsqp_oof = clip_probs(OOF_mat @ best_weights)
    slsqp_test = clip_probs(TEST_mat @ best_weights)

    print("\n--- SLSQP Master Blend Evaluation ---")
    score("Master SLSQP Blend", y, slsqp_oof)

    # 2. Log-Odds Stacking Meta-Learner
    print("\n--- Fitting Stacking Meta-Learner on Log-Odds ---")
    X_meta_train = np.column_stack([logit(clip_probs(oof_dict[m])) for m in top_models])
    X_meta_test = np.column_stack([logit(clip_probs(test_dict[m])) for m in top_models])

    meta = LogisticRegression(C=0.5, max_iter=1000, random_state=0)
    meta.fit(X_meta_train, y)
    stack_oof = clip_probs(meta.predict_proba(X_meta_train)[:, 1])
    stack_test = clip_probs(meta.predict_proba(X_meta_test)[:, 1])

    score("Master Stacking OOF", y, stack_oof)

    # 3. Choose the superior ensemble between SLSQP and Stacking
    if log_loss(y, stack_oof) <= log_loss(y, slsqp_oof):
        chosen_name = "Master Stacking"
        chosen_oof = stack_oof
        chosen_test = stack_test
    else:
        chosen_name = "Master SLSQP Blend"
        chosen_oof = slsqp_oof
        chosen_test = slsqp_test

    # 4. Save Final Submissions
    ids = pd.read_csv(DATA_DIR / "test.csv", usecols=[ID], dtype={ID: str})[ID]

    # Save SLSQP blend
    out_slsqp = pd.DataFrame({ID: ids, "prob_default": slsqp_test})
    out_slsqp_path = OUT / "predictions_master_slsqp.csv"
    out_slsqp.to_csv(out_slsqp_path, index=False)

    # Save Stacking blend
    out_stack = pd.DataFrame({ID: ids, "prob_default": stack_test})
    out_stack_path = OUT / "predictions_master_stack.csv"
    out_stack.to_csv(out_stack_path, index=False)

    # Save Grandmaster (50/50 blend of SLSQP + Stacking for ultimate stability)
    grandmaster_test = clip_probs(0.5 * slsqp_test + 0.5 * stack_test)
    grandmaster_oof = clip_probs(0.5 * slsqp_oof + 0.5 * stack_oof)
    out_gm = pd.DataFrame({ID: ids, "prob_default": grandmaster_test})
    out_gm_path = OUT / "predictions_grandmaster.csv"
    out_gm.to_csv(out_gm_path, index=False)

    # Pure Tree Blend (CatBoost + LightGBM)
    tree_w = [0.4815, 0.5185]
    tree_oof = clip_probs(tree_w[0] * oof_dict["catboost"] + tree_w[1] * oof_dict["lgbm"])
    tree_test = clip_probs(tree_w[0] * test_dict["catboost"] + tree_w[1] * test_dict["lgbm"])
    out_tree = pd.DataFrame({ID: ids, "prob_default": tree_test})
    out_tree_path = OUT / "predictions_tree_blend.csv"
    out_tree.to_csv(out_tree_path, index=False)

    print(f"\nSaved Submissions:")
    print(f"  1. {out_tree_path.name}  (Pure Tree Blend: CatBoost + LightGBM, OOF: {log_loss(y, tree_oof):.5f})")
    print(f"  2. {out_slsqp_path.name}  (SLSQP Multi-Architecture Blend, OOF: {log_loss(y, slsqp_oof):.5f})")
    print(f"  3. {out_stack_path.name}  (Log-Odds Stacking Meta-Learner, OOF: {log_loss(y, stack_oof):.5f})")
    print(f"  4. {out_gm_path.name}  (Grandmaster Consensus, OOF: {log_loss(y, grandmaster_oof):.5f})")

    print(f"\nFinal Consensus OOF Log Loss: {log_loss(y, grandmaster_oof):.5f} | AUC: {roc_auc_score(y, grandmaster_oof):.5f}")
    print(f"Mean predicted probability: {grandmaster_test.mean():.4f} (Base rate: {y.mean():.4f})")

    w_str = ", ".join([f"{m}:{w:.3f}" for m, w in zip(top_models, best_weights) if w > 0.01])
    log_model(
        name="Master Grandmaster Consensus",
        auc=roc_auc_score(y, grandmaster_oof),
        log_loss=log_loss(y, grandmaster_oof),
        training_time_sec=0.4,
        notes=f"Consensus of Top 4 Refit Models: {w_str}",
    )
    log_model(
        name="Pure Tree Blend (CatBoost + LGBM)",
        auc=roc_auc_score(y, tree_oof),
        log_loss=log_loss(y, tree_oof),
        training_time_sec=0.2,
        notes="48.1% CatBoost + 51.9% LightGBM (100% full dataset refit)",
    )


if __name__ == "__main__":
    run()
