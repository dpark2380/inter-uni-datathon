"""Model tracking and leaderboard registry.

Logs cross-validation metrics, training times, best weights/hyperparameters,
and keeps an updated LEADERBOARD.md sorted by competition metric (Binary Log Loss).
"""

import json
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / ".output"
REGISTRY_PATH = OUT / "model_registry.json"
LEADERBOARD_PATH = ROOT / "LEADERBOARD.md"


def load_registry():
    if REGISTRY_PATH.exists():
        try:
            with open(REGISTRY_PATH, "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_registry(registry):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(REGISTRY_PATH, "w") as f:
        json.dump(registry, f, indent=2)


def update_leaderboard_md(registry):
    # Sort models by log_loss ascending (lower is better)
    sorted_models = sorted(
        registry.values(),
        key=lambda x: (x.get("log_loss", 999.0), -x.get("auc", 0.0)),
    )

    lines = [
        "# 🏆 Inter-Uni Datathon Model Leaderboard",
        "",
        "> Competition evaluation metric: **Binary Log Loss** (lower is better).",
        "> Evaluation scheme: **5-Fold Stratified Out-of-Fold (OOF)** on 24,000 training records.",
        "",
        "| Rank | Model | 5-Fold OOF Log Loss | 5-Fold OOF AUC | Training Time | Key Hyperparameters / Weights | Updated |",
        "| :---: | :--- | :---: | :---: | :---: | :--- | :--- |",
    ]

    for rank, entry in enumerate(sorted_models, 1):
        name = entry.get("name", "Unknown")
        loss = f"{entry.get('log_loss', 0.0):.5f}"
        auc = f"{entry.get('auc', 0.0):.5f}"
        t_sec = entry.get("training_time_sec", 0.0)
        t_str = f"{t_sec:.1f}s" if t_sec < 60 else f"{t_sec / 60:.1f}m"
        weights_notes = entry.get("notes", "-")
        updated = entry.get("timestamp", "-")
        badge = " 🥇" if rank == 1 else (" 🥈" if rank == 2 else (" 🥉" if rank == 3 else ""))
        lines.append(f"| **{rank}**{badge} | **{name}** | **{loss}** | {auc} | {t_str} | {weights_notes} | {updated} |")

    lines.append("")
    lines.append("---")
    lines.append("*Leaderboard is automatically regenerated on each model run via `src/tracker.py`.*")
    lines.append("")

    with open(LEADERBOARD_PATH, "w") as f:
        f.write("\n".join(lines))


def log_model(name: str, auc: float, log_loss: float, training_time_sec: float, notes: str = ""):
    """Record a model run in registry and regenerate LEADERBOARD.md."""
    registry = load_registry()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

    entry = {
        "name": name,
        "auc": float(auc),
        "log_loss": float(log_loss),
        "training_time_sec": float(training_time_sec),
        "notes": str(notes),
        "timestamp": now_str,
    }
    registry[name] = entry
    save_registry(registry)
    update_leaderboard_md(registry)

    # Print summary table
    print("\n" + "=" * 78)
    print(f"📊 LEADERBOARD UPDATED (Ranked by 5-Fold Log Loss)")
    print("=" * 78)
    sorted_models = sorted(
        registry.values(),
        key=lambda x: (x.get("log_loss", 999.0), -x.get("auc", 0.0)),
    )
    for rank, m in enumerate(sorted_models, 1):
        loss = m.get("log_loss", 0.0)
        auc = m.get("auc", 0.0)
        t = m.get("training_time_sec", 0.0)
        t_str = f"{t:.1f}s" if t < 60 else f"{t / 60:.1f}m"
        print(f"#{rank:<2} {m['name']:<18} | Log Loss: {loss:.5f} | AUC: {auc:.5f} | Time: {t_str:<6} | {m.get('notes', '')}")
    print("=" * 78 + "\n")
