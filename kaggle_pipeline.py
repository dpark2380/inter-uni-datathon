"""Self-Contained Kaggle GPU Training & Blending Pipeline.

Designed to run standalone in a single Kaggle Notebook (with GPU accelerator).
Automatically detects datasets in /kaggle/input/ or local ./datasets/.
Trains LightGBM, CatBoost, and XGBoost with GPU acceleration, optimizes
blend weights, and outputs submission.csv ready for submission.
"""

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

# -------------------------------------------------------------------------
# 1. Dataset Path & Device Auto-Detection
# -------------------------------------------------------------------------
KAGGLE_INPUT = list(Path("/kaggle/input").glob("*/train.csv"))
if KAGGLE_INPUT:
    DATA_DIR = KAGGLE_INPUT[0].parent
    OUTPUT_DIR = Path("/kaggle/working")
else:
    DATA_DIR = Path("datasets") if Path("datasets").exists() else Path("../datasets")
    OUTPUT_DIR = Path(".output")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Detect GPU
try:
    import torch
    HAS_GPU = torch.cuda.is_available()
except ImportError:
    HAS_GPU = False

print(f"Dataset path : {DATA_DIR}")
print(f"Output path  : {OUTPUT_DIR}")
print(f"GPU Detected : {HAS_GPU}")

ID = "client_id"
TARGET = "default"
PAY = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
AMT = [f"PAY_AMT{i}" for i in range(1, 7)]
CATS = ["SEX", "EDUCATION", "MARRIAGE"]
SEED = 0

# -------------------------------------------------------------------------
# 2. Unified Feature Engineering Pipeline
# -------------------------------------------------------------------------
def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    X = df.drop(columns=[TARGET], errors="ignore").copy()
    lim = X["LIMIT_BAL"]

    late = X[PAY].clip(lower=0)
    X["pay_max"] = late.max(axis=1)
    X["pay_sum"] = late.sum(axis=1)
    X["pay_mean"] = late.mean(axis=1)
    X["pay_std"] = X[PAY].std(axis=1)
    X["n_late"] = (late > 0).sum(axis=1)
    X["n_late2plus"] = (late >= 2).sum(axis=1)
    X["trend_pay"] = late["PAY_0"] - late["PAY_6"]
    X["recent_late"] = late[["PAY_0", "PAY_2"]].mean(axis=1)
    X["ever_paid_full"] = (X[PAY] == -1).any(axis=1).astype(int)
    X["never_used"] = (X[PAY] == -2).all(axis=1).astype(int)

    run = np.zeros(len(X), dtype=int)
    best = np.zeros(len(X), dtype=int)
    for c in PAY:
        islate = (X[c] > 0).to_numpy()
        run = np.where(islate, run + 1, 0)
        best = np.maximum(best, run)
    X["max_late_streak"] = best
    X["months_since_late"] = (
        late.gt(0).to_numpy().argmax(axis=1).astype(float)
        + np.where(late.gt(0).any(axis=1), 0.0, np.nan)
    )
    X["months_since_late"] = X["months_since_late"].fillna(6)

    for i, c in enumerate(BILL, 1):
        X[f"util{i}"] = X[c] / lim
    utils = X[[f"util{i}" for i in range(1, 7)]]
    X["util_mean"] = utils.mean(axis=1)
    X["util_max"] = utils.max(axis=1)
    X["util_trend"] = X["util1"] - X["util6"]
    X["avail_credit"] = lim - X["BILL_AMT1"]

    for i in range(1, 6):
        prev_bill = X[f"BILL_AMT{i + 1}"]
        X[f"payratio{i}"] = np.where(
            prev_bill > 0, X[f"PAY_AMT{i}"] / prev_bill.replace(0, np.nan), np.nan
        )
    ratios = X[[f"payratio{i}" for i in range(1, 6)]]
    X["payratio_mean"] = ratios.mean(axis=1)
    X["payratio_min"] = ratios.min(axis=1)
    X["paid_full_months"] = (ratios >= 0.99).sum(axis=1)
    X["n_zero_pay"] = (X[AMT] == 0).sum(axis=1)

    X["bill_sum"] = X[BILL].sum(axis=1)
    X["bill_mean"] = X[BILL].mean(axis=1)
    X["bill_std"] = X[BILL].std(axis=1)
    X["amt_sum"] = X[AMT].sum(axis=1)
    X["amt_mean"] = X[AMT].mean(axis=1)
    X["amt_std"] = X[AMT].std(axis=1)
    X["coverage_total"] = X["amt_sum"] / X["bill_sum"].replace(0, np.nan)
    X["bill_growth"] = X["BILL_AMT1"] - X["BILL_AMT6"]
    X["amt_over_limit"] = X["amt_sum"] / lim
    X["log_limit"] = np.log1p(lim)

    # Delinquency velocity and acceleration
    X["pay_diff0_2"] = X["PAY_0"] - X["PAY_2"]
    X["pay_diff2_3"] = X["PAY_2"] - X["PAY_3"]
    X["pay_diff3_4"] = X["PAY_3"] - X["PAY_4"]
    X["pay_diff4_5"] = X["PAY_4"] - X["PAY_5"]
    X["pay_diff5_6"] = X["PAY_5"] - X["PAY_6"]
    X["pay_accelerating"] = ((X["pay_diff0_2"] > 0) & (X["pay_diff2_3"] >= 0)).astype(int)

    # Financial deficit & debt burn
    X["unpaid_bill1"] = X["BILL_AMT1"] - X["PAY_AMT1"]
    X["unpaid_bill_ratio"] = X["unpaid_bill1"] / lim
    X["total_unpaid"] = X["bill_sum"] - X["amt_sum"]
    X["net_burn_rate"] = (X["BILL_AMT1"] - X["BILL_AMT2"]) / lim
    X["util_acceleration"] = (X["util1"] - X["util2"]) - (X["util2"] - X["util3"])
    X["limit_per_age"] = lim / X["AGE"]
    X["bill1_per_age"] = X["BILL_AMT1"] / X["AGE"]

    # Log difference payment coverage
    for i in range(1, 6):
        prev_b = X[f"BILL_AMT{i + 1}"].clip(lower=0)
        paid_a = X[f"PAY_AMT{i}"].clip(lower=0)
        X[f"log_pay_diff{i}"] = np.log1p(paid_a) - np.log1p(prev_b)

    # Cross-branch interaction terms
    X["late_severity_per_limit"] = X["pay_max"] / (np.log1p(lim) + 1e-5)
    X["bill_pressure_to_age"] = X["BILL_AMT1"] / (X["AGE"] + 1e-5)
    X["streak_x_util"] = X["max_late_streak"] * X["util_mean"]

    return X


def load_data():
    train_file = DATA_DIR / "train_clean.csv" if (DATA_DIR / "train_clean.csv").exists() else DATA_DIR / "train.csv"
    train = clean(pd.read_csv(train_file, dtype={ID: str}))
    test = clean(pd.read_csv(DATA_DIR / "test.csv", dtype={ID: str}))

    X = extract_features(train.drop(columns=[ID]))
    X_test = extract_features(test.drop(columns=[ID]))[X.columns]
    y = train[TARGET].to_numpy()
    ids = test[ID]
    return X, y, X_test, ids


# -------------------------------------------------------------------------
# 3. Main Training Execution
# -------------------------------------------------------------------------
def main():
    print("=" * 60)
    print("🚀 STARTING KAGGLE TRAINING PIPELINE")
    print("=" * 60)

    X, y, X_test, ids = load_data()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(cv.split(X, y))

    oof_preds = {}
    test_preds = {}

    # ----- Model 1: LightGBM -----
    print("\n[1/3] Training LightGBM...")
    import lightgbm as lgb
    lgb_params = dict(
        objective="binary",
        learning_rate=0.03,
        num_leaves=12,
        max_depth=4,
        min_child_samples=100,
        feature_fraction=0.5,
        bagging_fraction=0.8,
        bagging_freq=1,
        reg_lambda=30.0,
        n_estimators=3000,
        verbose=-1,
        n_jobs=-1,
        random_state=0,
    )
    oof_lgb = np.zeros(len(X))
    test_lgb = np.zeros(len(X_test))

    for tr, va in splits:
        m = lgb.LGBMClassifier(**lgb_params)
        m.fit(X.iloc[tr], y[tr], eval_X=X.iloc[va], eval_y=y[va], eval_metric="auc", callbacks=[lgb.early_stopping(150, verbose=False)])
        oof_lgb[va] = m.predict_proba(X.iloc[va])[:, 1]
        test_lgb += m.predict_proba(X_test)[:, 1] / len(splits)

    print(f"LightGBM OOF AUC: {roc_auc_score(y, oof_lgb):.5f} | Log Loss: {log_loss(y, oof_lgb):.5f}")
    oof_preds["lgbm"] = oof_lgb
    test_preds["lgbm"] = test_lgb

    # ----- Model 2: CatBoost -----
    print("\n[2/3] Training CatBoost...")
    try:
        from catboost import CatBoostClassifier, Pool
        cb_params = dict(
            iterations=2000,
            learning_rate=0.03,
            depth=5,
            l2_leaf_reg=15,
            loss_function="Logloss",
            verbose=False,
            task_type="GPU" if HAS_GPU else "CPU",
        )
        cat_cols = [c for c in CATS if c in X.columns]
        X_cb = X.copy()
        X_test_cb = X_test.copy()
        for c in cat_cols:
            X_cb[c] = X_cb[c].astype(int)
            X_test_cb[c] = X_test_cb[c].astype(int)

        oof_cb = np.zeros(len(X))
        test_cb = np.zeros(len(X_test))

        for tr, va in splits:
            m = CatBoostClassifier(**cb_params, random_seed=0)
            m.fit(X_cb.iloc[tr], y[tr], eval_set=(X_cb.iloc[va], y[va]), cat_features=cat_cols, early_stopping_rounds=150, verbose=False)
            oof_cb[va] = m.predict_proba(X_cb.iloc[va])[:, 1]
            test_cb += m.predict_proba(X_test_cb)[:, 1] / len(splits)

        print(f"CatBoost OOF AUC: {roc_auc_score(y, oof_cb):.5f} | Log Loss: {log_loss(y, oof_cb):.5f}")
        oof_preds["catboost"] = oof_cb
        test_preds["catboost"] = test_cb
    except Exception as e:
        print(f"Skipping CatBoost: {e}")

    # ----- Model 3: XGBoost -----
    print("\n[3/3] Training XGBoost...")
    try:
        import xgboost as xgb
        xgb_params = dict(
            objective="binary:logistic",
            eval_metric="logloss",
            learning_rate=0.03,
            max_depth=4,
            min_child_weight=50,
            subsample=0.8,
            colsample_bytree=0.6,
            reg_lambda=25.0,
            n_estimators=2500,
            tree_method="hist",
            device="cuda" if HAS_GPU else "cpu",
            enable_categorical=True,
            random_state=0,
        )
        X_xgb = X.copy()
        X_test_xgb = X_test.copy()
        for c in CATS:
            X_xgb[c] = X_xgb[c].astype("category")
            X_test_xgb[c] = X_test_xgb[c].astype("category")

        oof_xgb = np.zeros(len(X))
        test_xgb = np.zeros(len(X_test))

        for tr, va in splits:
            m = xgb.XGBClassifier(**xgb_params, early_stopping_rounds=150)
            m.fit(X_xgb.iloc[tr], y[tr], eval_set=[(X_xgb.iloc[va], y[va])], verbose=False)
            oof_xgb[va] = m.predict_proba(X_xgb.iloc[va])[:, 1]
            test_xgb += m.predict_proba(X_test_xgb)[:, 1] / len(splits)

        print(f"XGBoost OOF AUC: {roc_auc_score(y, oof_xgb):.5f} | Log Loss: {log_loss(y, oof_xgb):.5f}")
        oof_preds["xgboost"] = oof_xgb
        test_preds["xgboost"] = test_xgb
    except Exception as e:
        print(f"Skipping XGBoost: {e}")

    # ---------------------------------------------------------------------
    # 4. Ensemble Optimization
    # ---------------------------------------------------------------------
    print("\n--- Optimizing Ensemble Blend Weights ---")
    model_keys = list(oof_preds.keys())
    OOF_mat = np.column_stack([oof_preds[k] for k in model_keys])
    TEST_mat = np.column_stack([test_preds[k] for k in model_keys])

    def loss_func(weights):
        weights = weights / np.sum(weights)
        pred = np.clip(OOF_mat @ weights, 1e-15, 1 - 1e-15)
        return log_loss(y, pred)

    w0 = np.ones(len(model_keys)) / len(model_keys)
    bounds = [(0, 1) for _ in model_keys]
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    res = minimize(loss_func, w0, method="SLSQP", bounds=bounds, constraints=constraints)
    best_weights = res.x / np.sum(res.x)

    for k, w in zip(model_keys, best_weights):
        print(f"Weight {k:<10}: {w:.4f}")

    final_oof = np.clip(OOF_mat @ best_weights, 1e-15, 1 - 1e-15)
    final_test = np.clip(TEST_mat @ best_weights, 1e-15, 1 - 1e-15)

    print(f"\nFinal Ensemble 5-Fold OOF AUC : {roc_auc_score(y, final_oof):.5f}")
    print(f"Final Ensemble 5-Fold Log Loss: {log_loss(y, final_oof):.5f}")

    # Output submission file
    sub_df = pd.DataFrame({ID: ids, "prob_default": final_test})
    out_file = OUTPUT_DIR / "submission.csv"
    sub_df.to_csv(out_file, index=False)
    print(f"\nSuccessfully generated {out_file} (rows: {len(sub_df)})")


if __name__ == "__main__":
    main()
