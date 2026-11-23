"""Train neural enhancement models with validation-based early stopping."""

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd
import torch

from analysis.experiment_utils import experiment_splits
from analysis.neural_models import train_models


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def nonnegative_float(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be finite and non-negative")
    return number


def write_results(output_dir, rows, *, plot=True):
    history = pd.DataFrame(rows)
    history.to_csv(output_dir / "epochs.csv", index=False)
    summary = history.groupby("model", sort=False).tail(1)[[
        "model", "epoch", "best_epoch", "best_validation_spectral_l1",
        "epochs_without_improvement", "stop_reason",
    ]].rename(columns={"epoch": "epochs_completed"})
    summary.to_csv(output_dir / "summary.csv", index=False)
    summary.to_latex(output_dir / "summary.tex", index=False, float_format="%.6f", escape=True)
    if not plot:
        return
    losses = history[["train_spectral_l1", "validation_spectral_l1"]]
    minimum, maximum = losses.min().min(), losses.max().max()
    padding = (maximum - minimum) * 0.05 if maximum > minimum else max(abs(minimum) * 0.05, 0.001)
    limits = (minimum - padding, maximum + padding)

    def save_plot(fig, ax, name, max_epoch):
        ax.set(xlabel="Epoch", ylabel="Loss", ylim=limits)
        if max_epoch <= 10:
            ax.set_xticks(range(1, max_epoch + 1))
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / f"{name}.png", dpi=150)
        fig.savefig(output_dir / f"{name}.pdf")
        plt.close(fig)

    for model, data in history.groupby("model", sort=False):
        curves = (
            ("train_spectral_l1", "Training loss", "C0"),
            ("validation_spectral_l1", "Validation loss", "C1"),
        )
        for suffix, selected in (
            ("loss", curves),
            ("training_loss", curves[:1]),
            ("validation_loss", curves[1:]),
        ):
            fig, ax = plt.subplots()
            for column, label, color in selected:
                ax.plot(data["epoch"], data[column], label=label, color=color)
            ax.set_title(model)
            save_plot(fig, ax, f"{model}_{suffix}", int(data["epoch"].max()))

    fig, ax = plt.subplots()
    for model, data in history.groupby("model", sort=False):
        ax.plot(data["epoch"], data["validation_spectral_l1"], label=model)
    ax.set_title("Validation loss by model")
    save_plot(fig, ax, "validation_loss_comparison", int(history["epoch"].max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("quick", "full"), default="full")
    parser.add_argument("--quick-train-samples", type=positive_int, default=16)
    parser.add_argument("--max-epochs", type=positive_int, default=100)
    parser.add_argument("--patience", type=positive_int, default=5)
    parser.add_argument("--min-delta", type=nonnegative_float, default=0.0001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("Loading dataset...", flush=True)
    training, validation, _ = experiment_splits(args.mode, quick_train_samples=args.quick_train_samples)
    print(f"Loaded {len(training)} training files and {len(validation)} validation files", flush=True)
    
    run_name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    output_dir = ROOT / "steps_output" / "neural_training" / run_name
    output_dir.mkdir(parents=True, exist_ok=False)
    metadata = {
        **vars(args), "started_utc": datetime.now(timezone.utc).isoformat(),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "torch_version": str(torch.__version__),
        "training_files": [p.name for p in training],
        "validation_files": [p.name for p in validation],
    }
    (output_dir / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Output: {output_dir}", flush=True)
    print(f"Mode: {args.mode}, Max epochs: {args.max_epochs}, Patience: {args.patience}", flush=True)
    print("Starting training...", flush=True)
    rows = []

    def record_epoch(name, stats):
        rows.append({"model": name, **stats})
        write_results(output_dir, rows)

    train_models(
        training, validation, output_dir, args.mode, epochs=args.max_epochs, seed=args.seed,
        patience=args.patience, min_delta=args.min_delta, epoch_callback=record_epoch,
    )
    print(f"Finished. Results: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
