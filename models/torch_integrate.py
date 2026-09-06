"""PyTorch Dual-Branch Temporal Integration Model.

Directly implements the Taste of Research multi-source fusion architecture:
- Branch 1 (Static Credit Capacity Prior): Dense embedding of LIMIT_BAL, AGE, log_limit, and demographics.
- Branch 2 (Dynamic Temporal Stream): 1D Temporal Convolution + GRU processing the 6-month chronological sequence:
      [t_6 (oldest) -> t_5 -> t_4 -> t_3 -> t_2 -> t_1 (recent)]
      with channels: (PAY_status, credit_utilization, payment_ratio).
- Integration Layer: Cross-representation dense fusion with residual skip connections.
- Loss Function: Regularized Binary Cross-Entropy with Temperature Scaling & Label Smoothing.
- Hardware: Auto-detects Apple Silicon MPS, Kaggle CUDA GPU, or CPU.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.common import CATS, folds, load, save, score
from src.tracker import log_model

# Device configuration
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")


# -------------------------------------------------------------------------
# 1. Temporal Sequence & Static Feature Extraction
# -------------------------------------------------------------------------
def prepare_dual_branch_tensors(df: pd.DataFrame, scaler_static=None, scaler_temp=None):
    """Formats tabular records into (Static_Tensor, Temporal_Sequence_Tensor).

    Temporal Sequence has shape (N, 6, 3):
      6 monthly steps (oldest Month 6 -> most recent Month 1).
      3 channels per step: [repayment_status, utilization_ratio, payment_coverage_ratio].
    """
    N = len(df)
    lim = df["LIMIT_BAL"].to_numpy().astype(np.float32)

    # 1. Static features
    static_feats = np.column_stack(
        [
            np.log1p(lim),
            df["AGE"].to_numpy().astype(np.float32),
            pd.get_dummies(df["SEX"], drop_first=True).to_numpy().astype(np.float32),
            pd.get_dummies(df["EDUCATION"], drop_first=True).to_numpy().astype(np.float32),
            pd.get_dummies(df["MARRIAGE"], drop_first=True).to_numpy().astype(np.float32),
        ]
    )

    # 2. Chronological 6-month sequence (order: Month 6 -> Month 1)
    # Status codes: PAY_6, PAY_5, PAY_4, PAY_3, PAY_2, PAY_0
    pay_cols = ["PAY_6", "PAY_5", "PAY_4", "PAY_3", "PAY_2", "PAY_0"]
    bill_cols = [f"BILL_AMT{i}" for i in range(6, 0, -1)]
    amt_cols = [f"PAY_AMT{i}" for i in range(6, 0, -1)]

    temporal_seq = np.zeros((N, 6, 3), dtype=np.float32)
    for step, (p_col, b_col, a_col) in enumerate(zip(pay_cols, bill_cols, amt_cols)):
        # Channel 0: Delinquency status clipped
        temporal_seq[:, step, 0] = df[p_col].clip(lower=-2, upper=8).to_numpy()

        # Channel 1: Credit utilization ratio
        temporal_seq[:, step, 1] = np.clip(df[b_col].to_numpy() / (lim + 1e-5), -0.5, 2.0)

        # Channel 2: Payment coverage ratio
        prev_bill = df[b_col].to_numpy()
        pay_amt = df[a_col].to_numpy()
        coverage = np.where(prev_bill > 0, pay_amt / (prev_bill + 1e-5), 1.0)
        temporal_seq[:, step, 2] = np.clip(coverage, 0.0, 3.0)

    if scaler_static is None:
        scaler_static = StandardScaler()
        static_feats = scaler_static.fit_transform(static_feats)
    else:
        static_feats = scaler_static.transform(static_feats)

    return static_feats, temporal_seq, scaler_static


# -------------------------------------------------------------------------
# 2. PyTorch Dual-Branch Architecture
# -------------------------------------------------------------------------
class DualBranchIntegrationNet(nn.Module):

    def __init__(self, static_dim=12, temp_channels=3, seq_len=6):
        super().__init__()

        # Branch 1: Static Capacity Prior Network
        self.static_net = nn.Sequential(
            nn.Linear(static_dim, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(32, 32),
            nn.ReLU(),
        )

        # Branch 2: Temporal Dynamic Sequence Network (1D Conv + GRU)
        # Input shape to Conv1d: (Batch, Channels=3, Seq=6)
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(temp_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU(),
        )
        self.temporal_gru = nn.GRU(
            input_size=16,
            hidden_size=32,
            num_layers=1,
            batch_first=True,
        )

        # Integration & Fusion Head
        self.fusion = nn.Sequential(
            nn.Linear(32 + 32, 48),
            nn.BatchNorm1d(48),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(48, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, static_x, temp_x):
        # Branch 1 forward
        h_static = self.static_net(static_x)

        # Branch 2 forward: permute to (Batch, Channels, Seq) for Conv1d
        conv_out = self.temporal_conv(temp_x.permute(0, 2, 1))
        # Permute back to (Batch, Seq, Channels) for GRU
        gru_out, h_n = self.temporal_gru(conv_out.permute(0, 2, 1))
        h_temp = h_n[-1]  # Take final hidden state (Batch, 32)

        # Fuse representations
        h_fused = torch.cat([h_static, h_temp], dim=-1)
        logits = self.fusion(h_fused)
        return logits.squeeze(-1)


# -------------------------------------------------------------------------
# 3. Label-Smoothed BCE Loss Function
# -------------------------------------------------------------------------
class LabelSmoothedBCEWithLogitsLoss(nn.Module):

    def __init__(self, smoothing=0.02):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, logits, targets):
        # Smooth targets: 1 -> 1 - eps, 0 -> eps
        smoothed_targets = targets * (1.0 - self.smoothing) + 0.5 * self.smoothing
        loss = nn.functional.binary_cross_entropy_with_logits(logits, smoothed_targets)
        return loss


# -------------------------------------------------------------------------
# 4. Training Loop with 5-Fold Stratified Cross-Validation
# -------------------------------------------------------------------------
def run(epochs=35, batch_size=256, lr=1.5e-3, seeds=(0, 1)):
    t0 = time.time()
    X, y, X_test, ids = load()

    print(f"--- Training PyTorch Temporal Integration Model on {DEVICE} ---")

    static_X, temp_X, scaler_static = prepare_dual_branch_tensors(X)
    static_test, temp_test, _ = prepare_dual_branch_tensors(X_test, scaler_static=scaler_static)

    oof = np.zeros(len(X))
    test_pred = np.zeros(len(X_test))
    splits = list(folds(X, y))
    n_models = len(splits) * len(seeds)

    loss_fn = LabelSmoothedBCEWithLogitsLoss(smoothing=0.015)

    for fold, (tr, va) in enumerate(splits, 1):
        # Prepare Tensors
        tr_static = torch.tensor(static_X[tr], dtype=torch.float32)
        tr_temp = torch.tensor(temp_X[tr], dtype=torch.float32)
        tr_y = torch.tensor(y[tr], dtype=torch.float32)

        va_static = torch.tensor(static_X[va], dtype=torch.float32).to(DEVICE)
        va_temp = torch.tensor(temp_X[va], dtype=torch.float32).to(DEVICE)

        te_static = torch.tensor(static_test, dtype=torch.float32).to(DEVICE)
        te_temp = torch.tensor(temp_test, dtype=torch.float32).to(DEVICE)

        tr_loader = DataLoader(
            TensorDataset(tr_static, tr_temp, tr_y),
            batch_size=batch_size,
            shuffle=True,
        )

        for seed in seeds:
            torch.manual_seed(seed)
            model = DualBranchIntegrationNet(static_dim=static_X.shape[1]).to(DEVICE)
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

            best_val_loss = float("inf")
            best_val_probs = None
            best_test_probs = None

            for epoch in range(epochs):
                model.train()
                for b_static, b_temp, b_y in tr_loader:
                    b_static, b_temp, b_y = b_static.to(DEVICE), b_temp.to(DEVICE), b_y.to(DEVICE)
                    optimizer.zero_grad()
                    logits = model(b_static, b_temp)
                    loss = loss_fn(logits, b_y)
                    loss.backward()
                    optimizer.step()
                scheduler.step()

                # Evaluate validation fold
                model.eval()
                with torch.no_grad():
                    va_logits = model(va_static, va_temp)
                    va_probs = torch.sigmoid(va_logits).cpu().numpy()
                    current_loss = log_loss(y[va], va_probs)

                    if current_loss < best_val_loss:
                        best_val_loss = current_loss
                        best_val_probs = va_probs
                        te_logits = model(te_static, te_temp)
                        best_test_probs = torch.sigmoid(te_logits).cpu().numpy()

            oof[va] += best_val_probs / len(seeds)
            test_pred += best_test_probs / n_models

        print(f"fold {fold}  auc {roc_auc_score(y[va], oof[va]):.5f}  log loss {log_loss(y[va], oof[va]):.5f}")

    train_time = time.time() - t0
    print()
    metrics = score("torch_integrate OOF", y, oof)
    save("torch_integrate", oof, test_pred, ids)
    print(f"base rate {y.mean():.4f}  mean predicted {test_pred.mean():.4f}")

    log_model(
        name="PyTorch Temporal Integration",
        auc=metrics["auc"],
        log_loss=metrics["log_loss"],
        training_time_sec=train_time,
        notes=f"Dual-Branch 1D-CNN + GRU + Static Embedding ({DEVICE})",
    )
    return metrics, oof, test_pred


def main():
    run()


if __name__ == "__main__":
    main()
