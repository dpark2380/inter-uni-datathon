# Model evolution

This page lists every model fitted in this repo, with its key settings, feature
count and out-of-fold (OOF) log loss, and then compares the best of them with
the final blend in the later repo
[dpark2380/datathon-inter-uni](https://github.com/dpark2380/datathon-inter-uni).

## Where each number comes from

Every number below carries one of three source tags.

- **[recorded]** printed in a committed notebook output or written in a
  docstring/comment in this repo.
- **[re-run]** this repo records no log loss for the script, so it was run once
  on 2026-12-12 (lightgbm 4.7.0, scikit-learn 1.10.0) and the printed value is
  copied here. The re-run LightGBM OOF AUC (0.78911) matches the 0.7891 written
  in `model.py`, and the re-run MLP OOF (0.78296 AUC, 0.42882 log loss) matches
  the MLP row in the later repo's `REPORT.md` to five decimals, so the re-runs
  reproduce the original results.
- **[later repo]** taken from `REPORT.md` or `README.md` in
  `dpark2380/datathon-inter-uni`.

Anything that is a reading of the code rather than a printed number is marked
*(inferred)*.

## Validation schemes are not all the same

The scripts and the notebook were scored differently, so their numbers are not
directly comparable.

| Scheme | Used by | Rows scored |
|---|---|---|
| Single 80/20 stratified split, `random_state=42` | Notebook RF and XGBoost cells | 4,800 validation rows |
| 10-fold stratified CV, `random_state=67` | Notebook XGBoost "K Folds" cell | all 24,000 rows (OOF) |
| 5-fold stratified CV, `random_state=0` (`common.folds`) | `model.py`, `nn_model.py`, `blend.py` | all 24,000 rows (OOF) |
| 5-fold stratified CV, `random_state=0` via `cross_val_score` | `main.py` | mean of 5 fold scores |

Only the `common.folds` rows can be compared to each other, and they are also
the closest match to the later repo, which uses the same `StratifiedKFold(5,
shuffle=True, random_state=seed)` repeated over seeds 0 to 5.

## Models in this repo

### 1. Notebook models (`Random Forest Predictor.ipynb`)

Features are the 23 raw columns of `datasets/train_clean.csv` for the first
four models, and 37 (23 raw plus 14 engineered) for the last two. The 37 was
counted by running the notebook's `engineer_features` cell.

| # | Model | Key settings | Features | Validation | Log loss |
|---|---|---|---|---|---|
| 1a | Random forest, baseline | 200 trees, gini, `class_weight="balanced"` | 23 | 80/20 split | 0.44682 [recorded] |
| 1b | Random forest, tuned | 1000 trees, `min_samples_leaf=40`, `max_features=0.3`, `max_depth=15` (from a 100-draw `RandomizedSearchCV`) | 23 | 80/20 split | 0.43304 [recorded] |
| 1c | XGBoost, hand-set | `eta=0.039`, `max_depth=2`, `subsample=0.8`, `colsample_bytree=0.9`, early stop 50 on logloss | 23 | 80/20 split | 0.43593 [recorded] |
| 1d | XGBoost, tuned | `eta=0.01`, `max_depth=6`, `subsample=0.8`, `colsample_bytree=0.6`, `min_child_weight=5`, `reg_alpha=1`, `reg_lambda=5` (from a 100-draw `RandomizedSearchCV`) | 23 | 80/20 split | 0.43313 [recorded] |
| 1e | XGBoost, tuned, engineered features | same as 1d, up to 3000 rounds, best iteration 492 | 37 | 80/20 split | 0.43263 [recorded] |
| 1f | XGBoost, 10-fold | same as 1e, one model per fold, test predictions averaged | 37 | 10-fold OOF | **0.42387** [recorded] |

The notebook also has a "Blend Random Forest and XG_Boost" cell, but its output
is empty in the committed file, so no blend score is recorded.

Model 1f is the one that writes `submission.csv` (columns `client_id,default`).
The committed `submission.csv` has that header and 6,000 rows, so it is most
likely the output of 1f *(inferred: the file is not hashed against a re-run)*.

### 2. Calibrated random forest and logistic regression (`main.py`)

Features are rebuilt from raw `datasets/train.csv` (not the cleaned file):
one-hot repayment-status states for `PAY_0..PAY_6` plus six lateness summaries.

| Model | Key settings | Validation | Log loss |
|---|---|---|---|
| Logistic regression | `StandardScaler` then `LogisticRegression(max_iter=2000)` | 5-fold `cross_val_score` | 0.43950 [re-run] |
| Random forest, isotonic calibrated | 500 trees, `min_samples_leaf=100`, `max_features="sqrt"`, wrapped in `CalibratedClassifierCV(method="isotonic", cv=5)` | 5-fold `cross_val_score` | 0.44031 [re-run] |

The docstring says `LEAF` comes from a sweep in `rf_test.py`, which is not in
the repo.

### 3. LightGBM (`model.py`)

64 features from `common.features()` (23 raw plus 41 engineered: repayment
history, credit utilisation, payment coverage, and levels/momentum). The count
was confirmed by calling `common.load()`, which returns a 24,000 × 64 matrix.

| Setting | Value |
|---|---|
| Boosting | gbdt *(inferred: `boosting_type` is not set, and gbdt is the LightGBM default)* |
| `learning_rate` | 0.03 |
| `num_leaves` / `max_depth` | 12 / 4 |
| `min_child_samples` | 100 |
| `feature_fraction` | 0.5 |
| `bagging_fraction` / `bagging_freq` | 0.8 / 1 |
| `reg_lambda` | 30.0 |
| `n_estimators` | up to 3000, early stopping after 150 rounds **on AUC** |
| Seeds | 0, 1, 2 per fold, so 15 fold models |
| Test prediction | 0.5 × fold ensemble + 0.5 × full-data refit at the mean best iteration |

OOF AUC 0.7891 [recorded], 0.78911 [re-run]. OOF log loss **0.42348** [re-run].

### 4. MLP (`nn_model.py`)

Same 64 features. Numeric columns are median-imputed (with missing-value
indicators) and standardised, the three categorical columns are one-hot encoded.
`MLPClassifier`, hidden layers (64, 32), `alpha=1e-4`, batch 256, early
stopping, 5 seeds per fold.

OOF AUC 0.7830 [recorded], 0.78296 [re-run]. OOF log loss **0.42882** [re-run].

### 5. LightGBM + MLP blend (`blend.py`)

Grid over the MLP weight from 0.00 to 0.50 in steps of 0.05, picking the weight
that **maximises OOF AUC**.

| | Value |
|---|---|
| OOF correlation, LightGBM vs MLP | 0.9723 [re-run] |
| Selected MLP weight | 0.20 [re-run] |
| OOF AUC at that weight | 0.78950, +0.00039 over LightGBM alone [re-run] |
| OOF log loss at that weight | **0.42312** [re-run, computed from the saved OOF vectors since `blend.py` prints only AUC for the blend] |

`blend.py` itself prints that the gain is under 0.001 and that plain LightGBM
is the safer pick.

### Summary

| Model | Features | OOF log loss | Comparable to later repo? |
|---|---|---|---|
| XGBoost 10-fold (notebook) | 37 | 0.42387 [recorded] | No, different folds |
| LightGBM (`model.py`) | 64 | 0.42348 [re-run] | Yes, same fold seed 0 |
| MLP (`nn_model.py`) | 64 | 0.42882 [re-run] | Yes |
| LightGBM + MLP blend (`blend.py`) | 64 | 0.42312 [re-run] | Yes |

The best model fitted here on the shared folds is the `blend.py` blend at
0.42312 OOF.

## The later blend in `dpark2380/datathon-inter-uni`

From that repo's `REPORT.md` and `README.md` [later repo].

| Model | Features | OOF log loss | Blend weight |
|---|---|---|---|
| LightGBM | 81 | 0.42211 | 0.45 |
| Bidirectional GRU | 6 timesteps × 8 channels panel | 0.42392 | 0.30 |
| TabPFN | 81 | 0.42345 | 0.25 |
| **Blend** | | **0.42136** | clipped to [1e-4, 1-1e-4] |

Hidden-test log loss of that blend is 0.40982. The 81-feature count was also
confirmed by calling that repo's `common.load()`.

## Limitations of this repo's models versus the later blend

Gap on comparable folds: 0.42312 here against 0.42136 later, about 0.0018 OOF.
The later repo puts its noise floor at 0.0005, so this gap is real. The items
below are the differences visible in the code. How much each one contributes
here was not isolated *(inferred)*, except where the later repo measured it.

1. **17 fewer features.** The later repo adds a spending decomposition
   (`spend_t = BILL_t - BILL_(t+1) + PAY_AMT_t`) and minimum-payment behaviour
   features on top of the same 64. Its report calls the spending features the
   largest gain of the project, +0.00046 OOF and 0.00173 on the hidden test set.
   This repo has neither family.
2. **Tuned for AUC, scored on log loss.** `model.py` early-stops on AUC and
   `blend.py` picks the weight that maximises AUC. The later repo early-stops on
   `binary_logloss` and searches blend weights on log loss; its first
   submission step is labelled "log-loss alignment".
3. **No sequence model.** Both models here read the six months as flat
   aggregates. The later repo's bidirectional GRU reads them in order and took
   0.30 of the blend. The MLP that this repo blends with LightGBM scored 0.42882
   in both repos and was displaced entirely once the GRU existed.
4. **No pretrained model.** TabPFN took 0.25 of the later blend.
5. **One CV partition.** This repo uses fold seed 0 only. The later repo averages
   over six 5-fold partitions (90 LightGBM fits instead of 15). Its report says
   this helped the hidden test set (0.00026 from three partitions) but is
   invisible to OOF scoring by construction.
6. **Same LightGBM settings.** The `PARAMS` dict in `model.py` is identical to
   the one in the later `models/lgbm_model.py`. The later repo tested 135
   LightGBM configurations and never beat it, so tuning is not where the gap
   comes from. The single-model gap (0.42348 here, 0.42211 later) therefore
   comes from items 1, 2 and 5 *(inferred)*.
7. **No output clipping.** Predictions are written unclipped. The later repo
   clips to [1e-4, 1-1e-4], which bounds the loss from any single confident
   error.
8. **Notebook models are scored apart from the rest.** The RF and XGBoost
   results use an 80/20 split or 10-fold CV with seed 67, so they cannot be
   ranked against the `common.folds` models without re-running. The notebook's
   payment ratio also pairs `PAY_AMT_i` with `BILL_AMT_i` (same month), where
   `common.py` pairs it with `BILL_AMT_(i+1)` (the bill being paid).
9. **Submission column name.** `submission.csv` uses a `default` column, while
   `common.save()` and the later repo use `prob_default`. Which one the
   competition expected is not recorded in either repo.
