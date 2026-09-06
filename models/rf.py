"""Random Forest default-probability model with probability calibration.

Trains a Random Forest classifier with median imputation for missing values
and one-hot encoding for categoricals, calibrated via isotonic regression
for well-calibrated probabilities evaluated on binary log loss.
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

# Ensure repository root is in sys.path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common import CATS, folds, load, save, score

N_ESTIMATORS = 300
LEAF = 50
SEEDS = (0, 1)


def make_model(num_cols, seed):
    prep = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATS),
        ]
    )
    base_rf = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        min_samples_leaf=LEAF,
        max_features="sqrt",
        random_state=seed,
        n_jobs=-1,
    )
    pipe = make_pipeline(prep, base_rf)
    return CalibratedClassifierCV(pipe, method="isotonic", cv=3)


def main(seeds=SEEDS):
    X, y, X_test, ids = load()
    num = [c for c in X.columns if c not in CATS]
    for df in (X, X_test):
        df[num] = df[num].replace([np.inf, -np.inf], np.nan)

    seeds_list = list(seeds)
    oof = np.zeros(len(X))
    test_pred = np.zeros(len(X_test))
    splits = list(folds(X, y))
    n_models = len(splits) * len(seeds_list)

    print(f"--- Training Random Forest ({len(splits)} folds x {len(seeds_list)} seeds) ---")
    for fold, (tr, va) in enumerate(splits, 1):
        for seed in seeds_list:
            model = make_model(num, seed)
            model.fit(X.iloc[tr], y[tr])
            oof[va] += model.predict_proba(X.iloc[va])[:, 1] / len(seeds_list)
            test_pred += model.predict_proba(X_test)[:, 1] / n_models
        print(f"fold {fold}  auc {roc_auc_score(y[va], oof[va]):.5f}")

    print()
    metrics = score("rf OOF", y, oof)
    save("rf", oof, test_pred, ids)
    print(f"base rate {y.mean():.4f}  mean predicted {test_pred.mean():.4f}")
    return metrics, oof, test_pred



if __name__ == "__main__":
    main()
