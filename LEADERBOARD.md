# 🏆 Inter-Uni Datathon Model Leaderboard

> Competition evaluation metric: **Binary Log Loss** (lower is better).
> Evaluation scheme: **5-Fold Stratified Out-of-Fold (OOF)** on 24,000 training records.

| Rank | Model | 5-Fold OOF Log Loss | 5-Fold OOF AUC | Training Time | Key Hyperparameters / Weights | Updated |
| :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| **1** 🥇 | **Master Grandmaster Consensus** | **0.42198** | 0.79102 | 0.4s | Consensus of Top 4 Refit Models: catboost:0.250, lgbm:0.250, xgboost:0.250, torch_integrate:0.250 | 2026-09-05 18:27 |
| **2** 🥈 | **Stacked Meta-Learner** | **0.42224** | 0.79050 | 0.0s | LogisticRegression meta-learner on 8 log-odds models | 2026-09-05 17:35 |
| **3** 🥉 | **Ensemble Blend (8-way)** | **0.42245** | 0.79031 | 0.5s | SLSQP weights: catboost:0.222, lgbm:0.188, xgboost:0.175, torch_integrate:0.236, rf:0.111, nn:0.034, integrate:0.035 | 2026-09-05 17:35 |
| **4** | **Pure Tree Blend (CatBoost + LGBM)** | **0.42256** | 0.79021 | 0.2s | 48.1% CatBoost + 51.9% LightGBM (100% full dataset refit) | 2026-09-05 18:27 |
| **5** | **Ensemble Blend (6-way)** | **0.42277** | 0.78982 | 0.5s | SLSQP weights: catboost:0.460, lgbm:0.354, rf:0.012, nn:0.110, integrate:0.064 | 2026-09-05 17:06 |
| **6** | **LightGBM** | **0.42297** | 0.78999 | 13.2s | 3 seeds, 5 folds, shallow trees (leaves=12, depth=4, early_stopping=150) | 2026-09-05 18:27 |
| **7** | **CatBoost** | **0.42304** | 0.78927 | 58.0s | Depth 5, L2 15, 3 seeds, early stopping 150 (GPU=False) | 2026-09-05 17:51 |
| **8** | **Ensemble Blend (4-way)** | **0.42311** | 0.78941 | 1.2s | SLSQP optimal weights: lgbm:0.671, nn:0.167, rf:0.141, base:0.021 | 2026-09-05 16:57 |
| **9** | **XGBoost** | **0.42394** | 0.78863 | 22.7s | Depth 4, L2 25, subsample 0.8, 3 seeds, early stopping 150 (GPU=False) | 2026-09-05 17:51 |
| **10** | **Random Forest** | **0.42530** | 0.78635 | 58.2s | 300 trees, min_leaf=50, isotonic calibration (cv=3) | 2026-09-05 16:57 |
| **11** | **PyTorch Temporal Integration** | **0.42708** | 0.78189 | 2.7m | Dual-Branch 1D-CNN + GRU + Static Embedding (mps) | 2026-09-05 17:34 |
| **12** | **MLP Neural Net** | **0.42882** | 0.78296 | 42.1s | (64, 32) MLP, 5 seeds, SimpleImputer + StandardScaler | 2026-09-05 16:57 |
| **13** | **Baseline (Logistic)** | **0.43726** | 0.77644 | 1.8s | LogisticRegression, scaled numerics + OHE | 2026-09-05 16:57 |
| **14** | **Integration (Dual-Branch)** | **0.43801** | 0.77886 | 24.7s | Dual-branch cross-feature fusion, (128, 64, 32) MLP, 3 seeds | 2026-09-05 17:04 |

---
*Leaderboard is automatically regenerated on each model run via `src/tracker.py`.*
