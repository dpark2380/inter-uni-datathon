"""Baseline Logistic Regression default-probability model.

Provides a fast, interpretable benchmark using scaled numeric features
and one-hot encoded categorical variables.
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Ensure repository root is in sys.path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common import CATS, folds, load, save, score


def make_model(num_cols):
    prep = ColumnTransformer(
        [
            (
                "num",
                make_pipeline(
                    SimpleImputer(strategy="median"),
                    StandardScaler(),
                ),
                num_cols,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATS),
        ]
    )
    clf = LogisticRegression(max_iter=2000, random_state=0)
    return make_pipeline(prep, clf)


def run():
    X, y, X_test, ids = load()
    num = [c for c in X.columns if c not in CATS]
    for df in (X, X_test):
        df[num] = df[num].replace([np.inf, -np.inf], np.nan)

    oof = np.zeros(len(X))
    test_pred = np.zeros(len(X_test))
    splits = list(folds(X, y))
    n_models = len(splits)

    print(f"--- Training Logistic Regression Baseline ({len(splits)} folds) ---")
    for fold, (tr, va) in enumerate(splits, 1):
        pipe = make_model(num)
        pipe.fit(X.iloc[tr], y[tr])
        oof[va] = pipe.predict_proba(X.iloc[va])[:, 1]
        test_pred += pipe.predict_proba(X_test)[:, 1] / n_models
        print(f"fold {fold}  auc {roc_auc_score(y[va], oof[va]):.5f}")

    print()
    metrics = score("baseline (logistic) OOF", y, oof)
    save("baseline", oof, test_pred, ids)
    print(f"base rate {y.mean():.4f}  mean predicted {test_pred.mean():.4f}")
    return metrics, oof, test_pred


def main():
    run()


if __name__ == "__main__":
    main()
