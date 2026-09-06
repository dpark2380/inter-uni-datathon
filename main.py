"""Main CLI runner for Inter-Uni Datathon models, ensembling, and diagnostics.

Usage:
    python main.py --model lgbm         # Train LightGBM model
    python main.py --model nn           # Train MLP Neural Network
    python main.py --model rf           # Train Calibrated Random Forest
    python main.py --model baseline     # Train Logistic Regression baseline
    python main.py --model integrate    # Train Dual-Branch Integration model
    python main.py --model cb           # Train CatBoost model (--gpu for Kaggle)
    python main.py --model xgb          # Train XGBoost model (--gpu for Kaggle)
    python main.py --stack              # Train Stacked Meta-Learner on log-odds
    python main.py --blend              # Optimize linear blend weights
    python main.py --interrogate        # Run research interrogation & fairness suite
    python main.py --visualize          # Generate all diagnostic publication figures
    python main.py --leaderboard        # Display current model leaderboard
    python main.py --all                # Train all models and produce final ensemble
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models import baseline, blend, cb, integrate, interrogate, lgbm, nn, rf, stack, xgb
from src import visualize
from src.tracker import load_registry, update_leaderboard_md


def parse_args():
    parser = argparse.ArgumentParser(
        description="Inter-Uni Datathon Default-Probability Prediction Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        choices=["lgbm", "nn", "rf", "baseline", "integrate", "cb", "xgb", "all"],
        help="Train a specific model or all base models",
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="Enable GPU acceleration (for Kaggle CatBoost / XGBoost)",
    )
    parser.add_argument(
        "--blend",
        action="store_true",
        help="Optimize ensemble weights and write .output/predictions_blend.csv",
    )
    parser.add_argument(
        "--stack",
        action="store_true",
        help="Fit stacking meta-learner on out-of-fold log-odds (.output/predictions_stack.csv)",
    )
    parser.add_argument(
        "--interrogate",
        action="store_true",
        help="Run research interrogation suite (demographic fairness, counterfactuals, stress tests)",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Generate all diagnostic figures in .output/figures/",
    )
    parser.add_argument(
        "--leaderboard",
        action="store_true",
        help="Print the current model leaderboard",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run the complete training pipeline, ensembling, and visualization",
    )
    return parser.parse_args()


def display_leaderboard():
    registry = load_registry()
    if not registry:
        print("No models recorded in leaderboard yet.")
        return
    update_leaderboard_md(registry)
    print("\n" + "=" * 80)
    print("🏆 CURRENT DATATHON LEADERBOARD (Ranked by 5-Fold Log Loss)")
    print("=" * 80)
    sorted_models = sorted(
        registry.values(),
        key=lambda x: (x.get("log_loss", 999.0), -x.get("auc", 0.0)),
    )
    for rank, m in enumerate(sorted_models, 1):
        loss = m.get("log_loss", 0.0)
        auc = m.get("auc", 0.0)
        t = m.get("training_time_sec", 0.0)
        t_str = f"{t:.1f}s" if t < 60 else f"{t / 60:.1f}m"
        print(f"#{rank:<2} {m['name']:<22} | Log Loss: {loss:.5f} | AUC: {auc:.5f} | Time: {t_str:<6} | {m.get('notes', '')}")
    print("=" * 80 + "\n")


def main():
    args = parse_args()

    # If no flags provided, default to showing help and leaderboard
    if not any([args.model, args.gpu, args.blend, args.stack, args.interrogate, args.visualize, args.leaderboard, args.all]):
        print("No arguments provided. Displaying leaderboard...")
        display_leaderboard()
        print("Run `python main.py --help` to view all available commands.")
        return

    if args.leaderboard:
        display_leaderboard()
        return

    if args.interrogate:
        interrogate.run()

    if args.visualize:
        visualize.generate_all()

    if args.all or args.model == "all":
        print("\n=== [1/6] Training LightGBM ===")
        lgbm.run()
        print("\n=== [2/6] Training CatBoost ===")
        cb.run(use_gpu=args.gpu)
        print("\n=== [3/6] Training XGBoost ===")
        xgb.run(use_gpu=args.gpu)
        print("\n=== [4/6] Training Random Forest ===")
        rf.run()
        print("\n=== [5/6] Training Dual-Branch Integration Model ===")
        integrate.run()
        print("\n=== [6/6] Fitting Stacked Meta-Learner & Blending ===")
        stack.run()
        blend.run()
        visualize.generate_all()
        display_leaderboard()
        return

    if args.model == "lgbm":
        lgbm.run()
    elif args.model == "nn":
        nn.run()
    elif args.model == "rf":
        rf.run()
    elif args.model == "baseline":
        baseline.run()
    elif args.model == "integrate":
        integrate.run()
    elif args.model == "cb":
        cb.run(use_gpu=args.gpu)
    elif args.model == "xgb":
        xgb.run(use_gpu=args.gpu)

    if args.stack:
        stack.run()

    if args.blend:
        blend.run()


if __name__ == "__main__":
    main()