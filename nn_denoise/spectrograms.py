"""Spectrograms of noisy / clean / denoised audio for the same test file, one panel per system.

Reads the example WAVs that evaluate.py already saved (runs/*/eval/examples), so no model is run.

In a notebook:
    from spectrograms import show_spectrograms
    show_spectrograms("p232_016")                      # all evaluated systems
    show_spectrograms("p232_016", ["cnn", "rnn"])      # only some

Command line (saves PNGs for all 10 example files into results/spectrograms/):
    python spectrograms.py
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch

from utils import ALL_MODELS, DPI, ROOT, SR, STFT, latest_experiment, load_splits

RUNS = ROOT / "runs"


def example_wav(system, file, kind, runs=RUNS):
    """Path of an example WAV for a system ('noisy', 'wiener', 'cnn', 'rnn', ...), or None if not evaluated."""
    if system in ("noisy", "wiener"):
        folder = runs / "baselines" / system / "eval" / "examples"
    else:
        experiment = latest_experiment(runs, system, "eval/EVAL_DONE")
        if experiment is None:
            return None
        seeds = sorted(experiment.glob("seed*/eval/EVAL_DONE"))
        folder = seeds[0].parent / "examples"
    path = folder / f"{file}_{kind}.wav"
    return path if path.exists() else None


def spectrogram_db(path):
    audio, _ = sf.read(path, dtype="float32")
    magnitude = STFT()(torch.from_numpy(audio)[None])[0].abs().numpy()
    return 20 * np.log10(magnitude + 1e-8)


def show_spectrograms(file, systems=None, save_to=None, runs=RUNS):
    """One row of spectrograms: noisy, clean, then each system. `file` like 'p232_016' (with or without .wav)."""
    file = file.replace(".wav", "")
    systems = systems or ["wiener", *ALL_MODELS]
    panels = [("noisy", example_wav("noisy", file, "noisy", runs)), ("clean", example_wav("noisy", file, "clean", runs))]
    panels += [(s, example_wav(s, file, "denoised", runs)) for s in systems]
    panels = [(name, spectrogram_db(p)) for name, p in panels if p is not None]
    top = max(db.max() for _, db in panels)
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 3.4), squeeze=False)
    for ax, (name, db) in zip(axes[0], panels):
        ax.imshow(db, origin="lower", aspect="auto", cmap="magma", vmin=top - 80, vmax=top,
                  extent=(0, db.shape[1] * 128 / SR, 0, SR / 2000))
        ax.set(title=name, xlabel="time (s)")
    axes[0, 0].set_ylabel("frequency (kHz)")
    fig.suptitle(file)
    fig.tight_layout()
    if save_to:
        Path(save_to).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_to, dpi=DPI)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out_dir", default=str(ROOT / "results" / "spectrograms"))
    p.add_argument("--models", nargs="+", default=None, help="default: wiener + every model that is evaluated")
    args = p.parse_args()
    for file in load_splits()["example_files"]:
        name = file.replace(".wav", "")
        plt.close(show_spectrograms(name, args.models, Path(args.out_dir) / f"{name}.png"))
    print(f"saved {len(load_splits()['example_files'])} spectrogram figures -> {args.out_dir}")


if __name__ == "__main__":
    main()
