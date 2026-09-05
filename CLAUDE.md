# Inter-Uni Datathon 2026 - Master Strategy & Project Architecture

## 🎯 Primary Objective & Metric
- **Target**: `default` (1 = default, 0 = no default).
- **Evaluation Metric**: **Binary Log Loss** evaluated on hidden 6,000-sample test set.
- **Key Directive**: Log Loss heavily penalizes overconfident tail errors. Every model and ensemble must maintain strict probability calibration and bounded prediction confidence.

---

## 🏆 The Master Modeling Strategy

### 1. Unified 5-Fold Stratified Out-of-Fold (OOF) Architecture
- **No Holdout Set**: We strictly preserve all 24,000 training records. A single holdout set sacrifices training sample size and introduces high evaluation variance.
- **Row-Aligned OOF Ensembling**: All base models evaluate on the identical Stratified 5-Fold split (`SEED=0`). Out-of-fold prediction vectors (`oof_<model>.npy`) line up row-for-row, allowing leakage-free Level-2 meta-learning.

### 2. Multi-Model Tier Hierarchy
- **Tier 1 (Core Workhorses)**:
  - **LightGBM**: Shallow regularized trees (`max_depth=4`, `num_leaves=12`, `reg_lambda=30.0`), early stopping on AUC, multi-seed averaging.
  - **CatBoost**: Oblivious symmetric trees (`depth=5`, `l2_leaf_reg=15`), native categorical target handling, low-overfitting.
  - **XGBoost**: Histogram tree method (`max_depth=4`, `subsample=0.8`, `colsample_bytree=0.6`, `reg_lambda=25.0`).
- **Tier 2 (Structural & Temporal Decorrelation)**:
  - **PyTorch Temporal Dual-Branch Integration**: 1D Temporal CNN + GRU on the 6-month chronological sequence $[t_6 \rightarrow t_5 \dots \rightarrow t_1]$ fused with static credit capacity embeddings. Provides non-tree representation diversity.
  - **Calibrated Random Forest**: Isotonically calibrated forest (300 trees, `min_samples_leaf=50`).
- **Tier 3 (Meta-Ensemble)**:
  - **Level-2 Log-Odds Stacking**: $L_2$-regularized Logistic Regression meta-learner on out-of-fold log-odds $\text{logit}(p)$.
  - **Constrained SLSQP Blending**: Optimal probability blending with bounded clipping ($[\epsilon, 1-\epsilon]$).

### 3. The 100% Full-Dataset Refit + Multi-Seed Averaging Rule
- To maximize test set performance, top models (LightGBM, CatBoost, XGBoost) are:
  1. Evaluated via 5-fold CV to record unbiased OOF arrays.
  2. Refit on **100% of all 24,000 training records** across multiple random seeds at the optimal iteration count.
  3. Blended 50/50 between the fold ensemble and full-refit models to achieve maximum variance reduction ($\approx 1/\sqrt{N}$).

---

## 📁 Repository Organization Rules
- `src/common.py`: The single source of truth for data loading, data cleaning, 64+ engineered features, CV splitting, and persistence.
- `src/tracker.py`: Auto-logs OOF metrics, training times, hyperparameters, and regenerates `LEADERBOARD.md`.
- `src/visualise.py`: Automated generator of diagnostic figures (`.output/figures/`).
- `models/`: Self-contained model training scripts:
  - `models/lgbm.py`, `models/cb.py`, `models/xgb.py`
  - `models/torch_integrate.py`
  - `models/rf.py`, `models/baseline.py`
  - `models/blend.py`, `models/stack.py`
  - `models/interrogate.py` (Demographic fairness, counterfactuals, stress tests)
- `kaggle_pipeline.py`: Standalone zero-dependency script for fast GPU execution on Kaggle.
- `main.py`: Top-level CLI orchestrator (`python main.py --help`).

---

## 🛠️ Execution Playbook
```bash
# Display live leaderboard
python main.py --leaderboard

# Train models
python main.py --model lgbm
python main.py --model cb
python main.py --model xgb
python main.py --model torch_integrate

# Optimize Ensembles
python main.py --blend
python main.py --stack

# Run Research Interrogations & Diagnostics
python main.py --interrogate
python main.py --visualize

# Run full end-to-end pipeline
python main.py --all
```
