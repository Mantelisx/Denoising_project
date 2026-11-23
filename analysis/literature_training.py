"""Training entry point shared by the separate literature-model steps."""

import argparse
import json
import math
import random
import time
from datetime import datetime, timezone
from uuid import uuid4

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from analysis.experiment_utils import ROOT, SAMPLE_RATE, experiment_splits
from analysis.literature_models import CHUNK_SAMPLES, MODELS, LiteratureDiscriminator, loss_for_model
from analysis.neural_models import SpeechPairs
from steps.neural_training import nonnegative_float, positive_int


def crop(noisy, clean, name, training):
    length = CHUNK_SAMPLES[name]
    available = noisy.shape[-1] - length
    start = random.randint(0, available) if training and available > 0 else 0
    return noisy[:, start:start + length], clean[:, start:start + length]


def main(name):
    parser = argparse.ArgumentParser(description=f"Train the literature-based {name.upper()} model.")
    parser.add_argument("--mode", choices=("quick", "full"), default="full")
    parser.add_argument("--quick-train-samples", type=positive_int, default=16)
    parser.add_argument("--max-epochs", type=positive_int, default=50)
    parser.add_argument("--patience", type=positive_int, default=5)
    parser.add_argument("--min-delta", type=nonnegative_float, default=0.0001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(12, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    training, validation, _ = experiment_splits(args.mode, quick_train_samples=args.quick_train_samples)
    if {p.speaker for p in training} & {p.speaker for p in validation}:
        raise ValueError("Training and validation speakers overlap")
    train_loader = DataLoader(SpeechPairs(training), batch_size=1, shuffle=True, num_workers=0)
    val_loader = DataLoader(SpeechPairs(validation), batch_size=1, shuffle=False, num_workers=0)
    model = MODELS[name]().to(device)
    discriminator = LiteratureDiscriminator().to(device) if name == "gan" else None
    optimizer_class = torch.optim.RMSprop if name == "gan" else torch.optim.Adam
    learning_rate = 0.0015 if name in {"park_cnn", "park_rnn"} else (0.001 if name == "rnn" else 0.0002)
    optimizer = optimizer_class(model.parameters(), lr=learning_rate)
    d_optimizer = optimizer_class(discriminator.parameters(), lr=learning_rate) if discriminator else None
    run_name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    output = ROOT / "steps_output" / f"literature_{name}" / run_name
    output.mkdir(parents=True, exist_ok=False)
    metadata = {
        **vars(args), "architecture": name, "sample_rate_hz": SAMPLE_RATE,
        "device": str(device), "torch_version": str(torch.__version__), "batch_size": 1,
        "learning_rate": learning_rate, "training_files": [p.name for p in training],
        "validation_files": [p.name for p in validation],
    }
    (output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Training {name} on {device}; output: {output}", flush=True)
    rows = []
    best_loss = patience_reference = float("inf")
    best_epoch = stale = 0
    for epoch in range(1, args.max_epochs + 1):
        started = time.perf_counter()
        model.train()
        if discriminator is not None:
            discriminator.train()
        losses = []
        progress = tqdm(train_loader, desc=f"{name} epoch {epoch}/{args.max_epochs}", unit="file")
        for noisy, clean in progress:
            noisy, clean = crop(noisy.to(device), clean.to(device), name, True)
            reconstruction, gan_data = loss_for_model(name, model, noisy, clean, training=True)
            loss = reconstruction
            if discriminator is not None and d_optimizer is not None:
                gan_noisy, predicted, target = gan_data
                d_optimizer.zero_grad()
                real = discriminator(gan_noisy, target)
                fake = discriminator(gan_noisy, predicted.detach())
                d_loss = 0.5 * (F.mse_loss(real, torch.ones_like(real)) + F.mse_loss(fake, torch.zeros_like(fake)))
                d_loss.backward()
                d_optimizer.step()
                for parameter in discriminator.parameters():
                    parameter.requires_grad_(False)
                fake = discriminator(gan_noisy, predicted)
                loss = 100 * reconstruction + 0.5 * F.mse_loss(fake, torch.ones_like(fake))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if discriminator is not None:
                for parameter in discriminator.parameters():
                    parameter.requires_grad_(True)
            value = float(loss.detach().cpu())
            if not math.isfinite(value):
                raise ValueError(f"{name} produced non-finite training loss at epoch {epoch}")
            losses.append(value)
            progress.set_postfix(loss=f"{value:.5f}")
        model.eval()
        validation_losses = []
        with torch.no_grad():
            for noisy, clean in val_loader:
                noisy, clean = crop(noisy.to(device), clean.to(device), name, False)
                value, _ = loss_for_model(name, model, noisy, clean)
                validation_losses.append(float(value.cpu()))
        train_loss, val_loss = float(np.mean(losses)), float(np.mean(validation_losses))
        if not math.isfinite(val_loss):
            raise ValueError(f"{name} produced non-finite validation loss at epoch {epoch}")
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            checkpoint = {
                **metadata, "model": model.state_dict(), "best_epoch": best_epoch,
                "best_validation_loss": best_loss,
            }
            if discriminator is not None:
                checkpoint["discriminator"] = discriminator.state_dict()
            temporary = output / "model.tmp"
            torch.save(checkpoint, temporary)
            temporary.replace(output / "model.pt")
        if val_loss < patience_reference and val_loss <= patience_reference - args.min_delta:
            patience_reference, stale = val_loss, 0
        else:
            stale += 1
        reason = "early_stopping" if stale >= args.patience else ("max_epochs" if epoch == args.max_epochs else "")
        rows.append({
            "epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss,
            "best_epoch": best_epoch, "best_validation_loss": best_loss,
            "epochs_without_improvement": stale, "seconds": time.perf_counter() - started,
            "stop_reason": reason,
        })
        history = pd.DataFrame(rows)
        history.to_csv(output / "epochs.csv", index=False)
        history.tail(1).to_csv(output / "summary.csv", index=False)
        history.tail(1).to_latex(output / "summary.tex", index=False, float_format="%.6f")
        for column, title in (("train_loss", "Training loss"), ("validation_loss", "Validation loss")):
            fig, ax = plt.subplots()
            ax.plot(history["epoch"], history[column], marker=".")
            ax.set(xlabel="Epoch", ylabel="Loss", title=f"{name.upper()} {title}")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            fig.tight_layout()
            fig.savefig(output / f"{column}.png", dpi=150)
            fig.savefig(output / f"{column}.pdf")
            plt.close(fig)
        print(f"{name} epoch {epoch}/{args.max_epochs}: train={train_loss:.6f} "
              f"val={val_loss:.6f} best={best_loss:.6f} patience={stale}/{args.patience}", flush=True)
        if reason:
            break
    print(f"Finished. Results: {output}", flush=True)
