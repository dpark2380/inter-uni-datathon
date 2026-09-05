"""Dual-Branch Representation Integration Model.

Inspired by multi-source fusion (integrating static priors with dynamic measurements):
- Branch 1: Static Customer Credit Profile (LIMIT_BAL, AGE, demographic categories)
- Branch 2: Dynamic Temporal Stream (delinquency sequence, utilization trajectory, payment coverage ratios)
- Integration Layer: Dense cross-representation fusion with non-linear interaction terms
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

# Ensure repository root is in sys.path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common import CATS, folds, load, save, score
from src.tracker import log_model

STATIC_COLS = ["LIMIT_BAL", "AGE", "log_limit", "SEX", "EDUCATION", "MARRIAGE"]
SEEDS = (0, 1, 2)


def engineer_integration_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add explicit cross-branch interaction features fusing static capacity and dynamic risk."""
    X = df.copy()
    lim = X["LIMIT_BAL"]

    # Cross-branch interaction terms
    X["late_severity_per_limit"] = X["pay_max"] / (np.log1p(lim) + 1e-5)
    X["bill_pressure_to_age"] = X["BILL_AMT1"] / (X["AGE"] + 1e-5)
    X["streak_x_util"] = X["max_late_streak"] * X["util_mean"]
    X["liquidity_stress"] = np.where(X["avail_credit"] < 0, 1, 0)
    X["repayment_momentum"] = (X["payratio1"].fillna(0) - X["payratio5"].fillna(0))
    return X


def make_integration_pipeline(num_cols, seed):
    prep = ColumnTransformer(
        [
            (
                "num",
                make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True),
                    RobustScaler(),
                ),
                num_cols,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATS),
        ]
    )

    # Multi-layer integration network with regularization and early stopping
    net = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        alpha=1e-3,
        batch_size=256,
        learning_rate="adaptive",
        learning_rate_init=1e-3,
        max_iter=350,
        early_stopping=True,
        n_iter_no_change=20,
        validation_fraction=0.12,
        random_state=seed,
    )
    return make_pipeline(prep, net)


def run(seeds=SEEDS):
    t0 = time.time()
    X, y, X_test, ids = load()

    # Engineer cross-branch interaction terms
    X = engineer_integration_features(X)
    X_test = engineer_integration_features(X_test)

    num = [c for c in X.columns if c not in CATS]
    for df in (X, X_test):
        df[num] = df[num].replace([np.inf, -np.inf], np.nan)

    seeds_list = list(seeds)
    oof = np.zeros(len(X))
    test_pred = np.zeros(len(X_test))
    splits = list(folds(X, y))
    n_models = len(splits) * len(seeds_list)

    print(f"--- Training Dual-Branch Integration Model ({len(splits)} folds x {len(seeds_list)} seeds) ---")
    for fold, (tr, va) in enumerate(splits, 1):
        for seed in seeds_list:
            pipe = make_integration_pipeline(num, seed)
            pipe.fit(X.iloc[tr], y[tr])
            oof[va] += pipe.predict_proba(X.iloc[va])[:, 1] / len(seeds_list)
            test_pred += pipe.predict_proba(X_test)[:, 1] / n_models
        print(f"fold {fold}  auc {roc_auc_score(y[va], oof[va]):.5f}")

    train_time = time.time() - t0
    print()
    metrics = score("integration OOF", y, oof)
    save("integrate", oof, test_pred, ids)
    print(f"base rate {y.mean():.4f}  mean predicted {test_pred.mean():.4f}")

    log_model(
        name="Integration (Dual-Branch)",
        auc=metrics["auc"],
        log_loss=metrics["log_loss"],
        training_time_sec=train_time,
        notes="Dual-branch cross-feature fusion, (128, 64, 32) MLP, 3 seeds",
    )
    return metrics, oof, test_pred


def main():
    run()


if __name__ == "__main__":
    main()
