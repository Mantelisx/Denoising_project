"""Shared helpers: paths, run folders, config guard, logging, metrics, plots."""
import json
import logging
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio.functional as AF

ROOT = Path(__file__).resolve().parent
SR = 16000
MODELS = ("cnn", "unet", "rnn", "gan")          # default set of run_all.py
ALL_MODELS = (*MODELS, "rnn_v2", "rnn_2d")              # every model that can be trained / evaluated
SNR_LEVELS = (2.5, 7.5, 12.5, 17.5)
DPI = 150
EPS = 1e-8
COMPRESS = 0.3


# ------------------------------------------------- audio and spectrogram helpers
def read_16k(path):
    """Read a WAV file as mono int16 at 16 kHz (resampled from 48 kHz)."""
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = torch.from_numpy(x.mean(1))
    if sr != SR:
        x = AF.resample(x, sr, SR)
    return (x.clamp(-1, 1) * 32767).round().short().numpy()


class STFT(torch.nn.Module):
    """float32 STFT / iSTFT with a Hann window. Wave (B, L) <-> complex spectrum (B, F, T)."""

    def __init__(self, n_fft=512, hop=128):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

    def forward(self, wav):
        return torch.stft(wav.float(), self.n_fft, self.hop, window=self.window, return_complex=True)

    def inverse(self, spec, length):
        return torch.istft(spec, self.n_fft, self.hop, window=self.window, length=length)


def compress(spec):
    """|spec| ** 0.3 (compressed magnitude). The small EPS keeps the gradient finite at 0."""
    power = spec.real ** 2 + spec.imag ** 2 if spec.is_complex() else spec ** 2
    return (power + EPS) ** (COMPRESS / 2)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def estimate_mask(net, noisy_spec):
    """Mask (B, F, T) between 0 and 1 for the complex noisy spectrum. Only the network runs in bf16."""
    x = compress(noisy_spec).unsqueeze(1)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=noisy_spec.is_cuda):
        mask = net(x)
    return mask.float().squeeze(1)


def spectral_loss(net, stft, noisy, clean):
    """Base loss of all models: L1 between the compressed magnitudes of (mask * noisy) and clean.
    Returns (loss, mask, noisy spectrum)."""
    noisy_spec = stft(noisy)
    mask = estimate_mask(net, noisy_spec)
    loss = (compress(mask * noisy_spec) - compress(stft(clean))).abs().mean()
    return loss, mask, noisy_spec


@torch.no_grad()
def enhance(net, stft, noisy):
    """Noisy wave (B, L) -> (denoised wave of the same length, mask). The noisy phase is reused."""
    noisy_spec = stft(noisy)
    mask = estimate_mask(net, noisy_spec)
    return stft.inverse(mask * noisy_spec, noisy.shape[-1]), mask


# ---------------------------------------------------------------- arguments
def add_common_args(p):
    p.add_argument("--data_dir", default=str(ROOT.parent / "sound_data"), help="raw 48 kHz Valentini folder")
    p.add_argument("--cache_dir", default=str(ROOT / "cache_16k"), help="packed 16 kHz cache (auto-built)")
    p.add_argument("--out_dir", default=str(ROOT / "runs"))
    p.add_argument("--tag", default="", help="optional experiment name -> runs/<model>_<tag>_<date>/")
    p.add_argument("--force", action="store_true",
                   help="train: start a new dated run even if an identical finished one exists (nothing is deleted). "
                        "evaluate: evaluate again")
    return p


def add_train_args(p):
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=None, help="default 1e-3 (cnn, rnn), 2e-4 (gan)")
    p.add_argument("--channels", type=int, default=128, help="CNN / GAN generator channels")
    p.add_argument("--unet_channels", type=int, default=32, help="U-Net first-level channels (doubles per level)")
    p.add_argument("--rnn_hidden", type=int, default=208)
    p.add_argument("--lstm_hidden", type=int, default=180, help="rnn_v2 (LSTM) hidden size")
    p.add_argument("--rnn2d_hidden", type=int, default=96, help="rnn_2d (time + frequency LSTM) hidden size")
    p.add_argument("--crop_seconds", type=float, default=1.0, help="1 s keeps an epoch under ~3 min on an 8 GB laptop GPU")
    p.add_argument("--n_fft", type=int, default=512)
    p.add_argument("--hop", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--l1_weight", type=float, default=100.0, help="GAN")
    p.add_argument("--pretrain_epochs", type=int, default=5, help="GAN")
    return p


def make_config(args, seed):
    """Only the settings that affect the result of this model (a different config means a new dated run folder)."""
    lr = args.lr if args.lr is not None else (2e-4 if args.model == "gan" else 1e-3)
    cfg = dict(model=args.model, seed=seed, tag=args.tag, epochs=args.epochs, batch_size=args.batch_size,
               lr=lr, crop_seconds=args.crop_seconds, n_fft=args.n_fft, hop=args.hop)
    if args.model in ("cnn", "gan"):
        cfg.update(channels=args.channels)
    if args.model == "unet":
        cfg.update(unet_channels=args.unet_channels)
    if args.model == "rnn":
        cfg.update(rnn_hidden=args.rnn_hidden)
    if args.model == "rnn_v2":
        cfg.update(lstm_hidden=args.lstm_hidden)
    if args.model == "rnn_2d":
        cfg.update(rnn2d_hidden=args.rnn2d_hidden)
    if args.model == "gan":
        cfg.update(l1_weight=args.l1_weight, pretrain_epochs=args.pretrain_epochs)
    return cfg


def model_name(model, tag=""):
    return f"{model}_{tag}" if tag else model


# Every training experiment is a folder runs/<model>[_<tag>]_<YYYY_MM_DD_HH_MM>/ holding seed0, seed1, ...
# (an older undated folder runs/<model>[_<tag>] is still recognised). Nothing is ever overwritten.
STAMP = re.compile(r"_\d{4}_\d{2}_\d{2}_\d{2}_\d{2}")


def experiment_dirs(out_dir, base):
    """All experiment folders of `base` (= model or model_tag), oldest first."""
    folders = [p for p in Path(out_dir).iterdir() if p.is_dir() and (p.name == base or (
        p.name.startswith(base) and STAMP.fullmatch(p.name[len(base):])))] if Path(out_dir).is_dir() else []
    return sorted(folders, key=lambda p: p.name)


def latest_experiment(out_dir, base, marker="DONE"):
    """Newest experiment of `base` that has at least one seed with the marker file (DONE or eval/EVAL_DONE)."""
    for d in reversed(experiment_dirs(out_dir, base)):
        if any(d.glob(f"seed*/{marker}")):
            return d
    return None


def experiment_for_training(out_dir, model, tag, cfg, force=False):
    """Reuse the newest experiment with the same settings (-> skip finished seeds, resume unfinished ones),
    otherwise a new dated folder. --force always gives a new dated folder."""
    base = model_name(model, tag)
    if not force:
        wanted = {k: v for k, v in cfg.items() if k != "seed"}
        for d in reversed(experiment_dirs(out_dir, base)):
            for config_file in sorted(d.glob("seed*/config.json")):
                old = json.loads(config_file.read_text())
                if {k: v for k, v in old.items() if k != "seed"} == wanted:
                    return d
    now = time.time()
    while True:  # one folder per minute: a second new run within the same minute gets the next free minute
        new = Path(out_dir) / f"{base}_{time.strftime('%Y_%m_%d_%H_%M', time.localtime(now))}"
        if not new.exists():
            return new
        now += 60


# ------------------------------------------------------------------ general
def set_seed(seed):
    """Make a run with the same seed repeatable: seeds everything and forces deterministic GPU algorithms."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for deterministic matrix multiplications
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False        # no automatic (run-dependent) choice of the fastest algorithm
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def get_logger(path, name):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S")
    for h in (logging.FileHandler(path, mode="a", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def write_env(path):
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                         stderr=subprocess.DEVNULL).strip()
    except Exception:
        commit = "unknown"
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    path.write_text(f"python: {platform.python_version()}\ntorch: {torch.__version__}\n"
                    f"cuda: {torch.version.cuda}\ngpu: {gpu}\nplatform: {platform.platform()}\n"
                    f"git_commit: {commit}\n")


def remove_dir(path):
    if path.exists():
        shutil.rmtree(path)


def load_splits():
    path = ROOT / "splits.json"
    if not path.exists():
        sys.exit("splits.json not found - run: python prepare_data.py")
    return json.loads(path.read_text())


# -------------------------------------------------------------------- tables
def tex_escape(t):
    return str(t).replace("_", r"\_").replace("±", r"$\pm$").replace("%", r"\%")


def latex_table(header, rows, caption, label, bold=None):
    """booktabs table (needs \\usepackage{booktabs}). bold: set of (row, col) cells to print in bold."""
    bold = bold or set()
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small",
             r"\begin{tabular}{l" + "r" * (len(header) - 1) + "}", r"\toprule",
             " & ".join(tex_escape(h) for h in header) + r" \\", r"\midrule"]
    for i, r in enumerate(rows):
        cells = [r"\textbf{" + tex_escape(c) + "}" if (i, j) in bold else tex_escape(c) for j, c in enumerate(r)]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}"]
    return "\n".join(lines) + "\n"


# -------------------------------------------------------------------- plots
def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def plot_run_curves(rdir):
    log = pd.read_csv(rdir / "train_log.csv")
    pdir = rdir / "plots"
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(log.epoch, log.train_loss, label="train")
    ax.plot(log.epoch, log.val_loss, label="val")
    ax.set(xlabel="epoch", ylabel="L1 loss (compressed magnitude)", title="Loss")
    ax.legend()
    _save(fig, pdir / "loss_curve.png")
    for col, name, label in (("val_sisdr_improvement", "val_sisdr.png", "val SI-SDR improvement (dB)"),
                             ("val_pesq", "val_pesq.png", "val PESQ (50 files)")):
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(log.epoch, log[col])
        ax.set(xlabel="epoch", ylabel=label)
        _save(fig, pdir / name)
    if "g_loss" in log:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(log.epoch, log.g_loss, label="generator (adv + l1_weight*L1)")
        ax.plot(log.epoch, log.d_loss, label="discriminator")
        ax.set(xlabel="epoch", ylabel="loss", title="GAN losses (D is 0 during pretraining)")
        ax.legend()
        _save(fig, pdir / "gan_losses.png")


def plot_model_curves(mdir):
    """All finished seeds of one model in one figure."""
    runs = sorted(p for p in Path(mdir).glob("seed*") if (p / "DONE").exists())
    if not runs:
        return
    cols = [("train_loss", "train loss"), ("val_loss", "val loss"),
            ("val_sisdr_improvement", "val SI-SDR impr. (dB)"), ("val_pesq", "val PESQ")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for r in runs:
        log = pd.read_csv(r / "train_log.csv")
        for ax, (c, t) in zip(axes.ravel(), cols):
            ax.plot(log.epoch, log[c], label=r.name)
            ax.set(xlabel="epoch", title=t)
    axes[0, 0].legend()
    fig.suptitle(Path(mdir).name)
    _save(fig, Path(mdir) / "plots" / "training_curves.png")


def plot_spectrograms(path, rows):
    """rows: list of (title, noisy_mag, clean_mag, est_mag, mask) with magnitudes (F, T)."""
    fig, axes = plt.subplots(len(rows), 4, figsize=(16, 3.2 * len(rows)), squeeze=False)
    for r, (title, noisy, clean, est, mask) in enumerate(rows):
        for c, (name, m) in enumerate((("noisy", noisy), ("clean", clean), ("denoised", est))):
            db = 20 * np.log10(m + 1e-8)
            axes[r, c].imshow(db, origin="lower", aspect="auto", vmin=db.max() - 80, vmax=db.max(), cmap="magma")
            axes[r, c].set_title(f"{title} - {name}")
        axes[r, 3].imshow(mask, origin="lower", aspect="auto", vmin=0, vmax=1, cmap="viridis")
        axes[r, 3].set_title(f"{title} - mask")
        axes[r, 0].set_ylabel("frequency bin")
    _save(fig, path)
