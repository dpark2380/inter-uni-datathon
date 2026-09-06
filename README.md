# Inter-Uni Datathon 2026 - Credit Default Probability Prediction

This repository contains data exploration, feature engineering, predictive models, research interrogation, and ensembling pipelines for estimating customer probability of default on credit card accounts.

---

## Evaluation Metric

Submissions are evaluated using **Binary Log Loss**:

$$\text{Log Loss} = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \log(p_i) + (1 - y_i) \log(1 - p_i) \right]$$

- **Target**: `default` (1 = default, 0 = no default)
- **Prediction**: Probability estimate $p_i \in [0, 1]$
- **Stratified Datasets**: 24,000 training records, 6,000 hidden test records (base default rate $\approx 22.1\%$).

---

## 🏆 Current Leaderboard (Ranked by 5-Fold Log Loss)

*Tracked automatically via `src/tracker.py` and saved in [`LEADERBOARD.md`](LEADERBOARD.md)*.

| Rank | Model | 5-Fold OOF Log Loss | 5-Fold OOF AUC | Training Time | Key Hyperparameters / Best Weights |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **1** 🥇 | **Ensemble Blend (6-way)** | **0.42277** | **0.78982** | 0.5s | SLSQP: `cb: 0.460`, `lgbm: 0.354`, `nn: 0.110`, `integrate: 0.064`, `rf: 0.012` |
| **2** 🥈 | **Stacked Meta-Learner** | **0.42280** | **0.78971** | 0.1s | LogisticRegression meta-learner on 6 log-odds models |
| **3** 🥉 | **CatBoost** | **0.42311** | **0.78938** | 49.5s | Depth 5, L2 15, 3 seeds, early stopping 150 |
| **4** | **LightGBM** | 0.42348 | 0.78911 | 24.5s | 3 seeds, shallow regularized trees (leaves=12, depth=4) |
| **5** | **Random Forest** | 0.42530 | 0.78635 | 58.2s | 300 trees, min_leaf=50, isotonic calibration (cv=3) |
| **6** | **MLP Neural Net** | 0.42882 | 0.78296 | 42.1s | (64, 32) MLP, 5 seeds, SimpleImputer + StandardScaler |
| **7** | **Baseline (Logistic)** | 0.43726 | 0.77644 | 1.8s | LogisticRegression, scaled numerics + OHE |
| **8** | **Integration (Dual-Branch)** | 0.43801 | 0.77886 | 24.7s | Dual-branch cross-feature fusion, (128, 64, 32) MLP, 3 seeds |

---

## Repository Structure

```text
inter-uni-datathon/
├── README.md                 # Project documentation and guide
├── LEADERBOARD.md            # Live auto-generated leaderboard
├── main.py                   # Unified CLI runner for training & ensembling
├── kaggle_pipeline.py        # Standalone GPU script for Kaggle execution
├── pyproject.toml            # Python packaging & dependencies (uv / pip)
├── requirements.txt          # Pinned dependency requirements
├── .gitignore                # Git ignore rules for virtualenvs, outputs, and cache
├── info.md                   # Competition task description and data dictionary
│
├── datasets/                 # Datathon datasets
│   ├── train.csv             # Raw training data (24,000 rows)
│   ├── train_clean.csv       # Cleaned training data (unknown categoricals mapped)
│   └── test.csv              # Test features without labels (6,000 rows)
│
├── notebooks/                # Exploratory and diagnostic notebooks
│   ├── EDA.ipynb             # Exploratory data analysis & distribution checks
│   ├── Data Cleaning.ipynb   # Category standardization
│   └── 02_model_evaluation.ipynb # Visual diagnostics, calibration, cost curves & audits
│
├── src/                      # Shared core libraries
│   ├── __init__.py           # Package exports
│   ├── common.py             # Feature engineering, CV splits, metrics, and IO
│   ├── tracker.py            # Automated leaderboard tracking & timing
│   └── visualize.py          # Publication-ready figure generator
│
├── models/                   # Model architectures & training pipelines
│   ├── __init__.py           # Models package
│   ├── lgbm.py               # LightGBM (multi-seed, early stopping, full refit)
│   ├── cb.py                 # CatBoost (symmetric trees, GPU ready)
│   ├── xgb.py                # XGBoost (hist tree method, GPU ready)
│   ├── rf.py                 # Calibrated Random Forest (isotonic regression)
│   ├── nn.py                 # MLP Neural Network (multi-seed, scaled & imputed)
│   ├── integrate.py          # Dual-Branch Representation Integration model
│   ├── interrogate.py        # Research interrogation (fairness, counterfactuals, noise)
│   ├── stack.py              # Stacking meta-learner on out-of-fold log-odds
│   ├── blend.py              # Multi-model SLSQP blend optimizer
│   └── baseline.py           # Logistic Regression benchmark
│
└── .output/                  # Predictions, OOF numpy arrays, and figures
    └── figures/              # Publication-quality charts (calibration, ROC, cost curve, etc.)
```

---

## Setup & Installation

```bash
# Using uv (fastest)
uv sync

# Or using pip
pip install -r requirements.txt
```

---

## Quick Start & CLI Commands

```bash
# Display live model leaderboard
python main.py --leaderboard

# Train individual models
python main.py --model lgbm         # LightGBM (5-fold, 3 seeds)
python main.py --model cb           # CatBoost (CPU or pass --gpu)
python main.py --model xgb          # XGBoost (CPU or pass --gpu)
python main.py --model rf           # Calibrated Random Forest
python main.py --model nn           # MLP Neural Network
python main.py --model integrate    # Dual-Branch Integration Model
python main.py --model baseline     # Logistic Regression Benchmark

# Run Ensembling
python main.py --blend              # SLSQP linear blend optimization
python main.py --stack              # Log-odds Stacking Meta-Learner

# Run Research Interrogations & Audits
python main.py --interrogate        # Fairness audit, counterfactuals, stress tests

# Generate Diagnostic Figures
python main.py --visualize          # Creates 6 figures in .output/figures/

# Run complete pipeline end-to-end
python main.py --all
```

---

## Running on Kaggle (GPU Acceleration)

To run in a Kaggle notebook for fast GPU training:
1. Copy or upload `kaggle_pipeline.py` to your Kaggle notebook.
2. Ensure GPU is enabled (Settings $\rightarrow$ Accelerator $\rightarrow$ GPU T4 x2 or P100).
3. Run `python kaggle_pipeline.py`. It automatically detects `/kaggle/input/`, uses CUDA for CatBoost and XGBoost, optimizes blend weights, and writes `/kaggle/working/submission.csv`.
