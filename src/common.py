"""Shared data loading and feature engineering for default-probability models.

All models (LightGBM, MLP, Random Forest, etc.) build their matrices here
so their out-of-fold predictions use identical rows, columns, and CV folds,
enabling direct and fair ensembling.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

# Project root directory: parent of src/
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "datasets"
OUT = ROOT / ".output"

ID = "client_id"
TARGET = "default"
PAY = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
AMT = [f"PAY_AMT{i}" for i in range(1, 7)]
CATS = ["SEX", "EDUCATION", "MARRIAGE"]
SEED = 0


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse unknown/undocumented categorical codes to 'other'."""
    df = df.copy()
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df


def features(df: pd.DataFrame) -> pd.DataFrame:
    """Feature engineering pipeline for tabular credit default prediction."""
    X = df.drop(columns=[TARGET], errors="ignore").copy()
    lim = X["LIMIT_BAL"]

    # Repayment-status history. PAY_0 is the most recent month.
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

    # Longest run of consecutive late months, most recent month first.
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

    # Credit utilization.
    for i, c in enumerate(BILL, 1):
        X[f"util{i}"] = X[c] / lim
    utils = X[[f"util{i}" for i in range(1, 7)]]
    X["util_mean"] = utils.mean(axis=1)
    X["util_max"] = utils.max(axis=1)
    X["util_trend"] = X["util1"] - X["util6"]
    X["avail_credit"] = lim - X["BILL_AMT1"]

    # Payment coverage: PAY_AMTi pays down BILL_AMT(i+1), the prior month's bill.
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

    # Absolute levels and momentum.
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
    # Status code frequencies (revolving, paid in full, unused)
    X["n_revolving"] = (X[PAY] == 0).sum(axis=1)
    X["n_paid_full"] = (X[PAY] == -1).sum(axis=1)
    X["n_unused"] = (X[PAY] == -2).sum(axis=1)

    # Monthly Shortfall (unpaid debt rollover) & Consumption/Spending
    for i in range(1, 6):
        b_prev = X[f"BILL_AMT{i + 1}"]
        p_curr = X[f"PAY_AMT{i}"]
        b_curr = X[f"BILL_AMT{i}"]

        # Shortfall: unpaid debt forced into rollover
        sf = np.maximum(0, b_prev - p_curr)
        X[f"shortfall_ratio{i}"] = sf / lim

        # Real consumption / new spending on the card
        spend = b_curr - (b_prev - p_curr)
        X[f"spend_ratio{i}"] = spend / lim

    X["shortfall_ratio_mean"] = X[[f"shortfall_ratio{i}" for i in range(1, 6)]].mean(axis=1)
    X["shortfall_ratio_max"] = X[[f"shortfall_ratio{i}" for i in range(1, 6)]].max(axis=1)
    X["shortfall_ratio_sum"] = X[[f"shortfall_ratio{i}" for i in range(1, 6)]].sum(axis=1)
    X["spend_ratio_mean"] = X[[f"spend_ratio{i}" for i in range(1, 6)]].mean(axis=1)
    X["spend_trend"] = X["spend_ratio1"] - X["spend_ratio5"]

    for c in CATS:
        X[c] = X[c].astype("category")
    return X


def load(data_dir=None):
    """Cleaned train/test matrices with identical columns, plus target and ids."""
    d = Path(data_dir) if data_dir else DATA_DIR
    train_file = d / "train_clean.csv" if (d / "train_clean.csv").exists() else d / "train.csv"
    test_file = d / "test.csv"

    train = clean(pd.read_csv(train_file, dtype={ID: str}))
    test = clean(pd.read_csv(test_file, dtype={ID: str}))

    X = features(train.drop(columns=[ID]))
    X_test = features(test.drop(columns=[ID]))[X.columns]
    return X, train[TARGET].to_numpy(), X_test, test[ID]


def folds(X, y, n_splits=5, seed=SEED):
    """Unified stratified CV split across all models for valid out-of-fold ensembling."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X, y)


def score(name: str, y, p):
    """Print standard competition metrics: ROC AUC and Log Loss."""
    auc = roc_auc_score(y, p)
    loss = log_loss(y, p)
    print(f"{name:<14} auc {auc:.5f}  log loss {loss:.5f}")
    return {"auc": auc, "log_loss": loss}


def save(name: str, oof: np.ndarray, test_pred: np.ndarray, ids: pd.Series, out_dir=None):
    """Save test predictions CSV and raw OOF/test arrays for blending."""
    output_dir = Path(out_dir) if out_dir else OUT
    output_dir.mkdir(parents=True, exist_ok=True)

    out = pd.DataFrame({ID: ids, "prob_default": test_pred})
    assert len(out) == len(ids), f"Output count {len(out)} doesn't match ID count {len(ids)}"
    assert out["prob_default"].between(0, 1).all(), "Predictions outside [0, 1] range"

    csv_path = output_dir / f"predictions_{name}.csv"
    oof_path = output_dir / f"oof_{name}.npy"
    test_path = output_dir / f"test_{name}.npy"

    out.to_csv(csv_path, index=False)
    np.save(oof_path, oof)
    np.save(test_path, test_pred)
    print(f"Saved: {csv_path.name}, {oof_path.name}, {test_path.name}")


def load_predictions(name: str, out_dir=None):
    """Load saved OOF and test prediction vectors for a given model name."""
    output_dir = Path(out_dir) if out_dir else OUT
    oof_file = output_dir / f"oof_{name}.npy"
    test_file = output_dir / f"test_{name}.npy"
    if not oof_file.exists() or not test_file.exists():
        raise FileNotFoundError(f"Missing predictions for model '{name}' in {output_dir}")
    return np.load(oof_file), np.load(test_file)
