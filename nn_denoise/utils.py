"""Shared helpers: paths, run folders, config guard, logging, metrics, plots."""
import json
import logging
import platform
import random
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
SR = 16000
MODELS = ("cnn", "unet", "rnn", "gan")
SNR_LEVELS = (2.5, 7.5, 12.5, 17.5)
DPI = 150


# ---------------------------------------------------------------- arguments
def add_common_args(p):
    p.add_argument("--data_dir", default=str(ROOT.parent / "sound_data"), help="raw 48 kHz Valentini folder")
    p.add_argument("--cache_dir", default=str(ROOT / "cache_16k"), help="packed 16 kHz cache (auto-built)")
    p.add_argument("--out_dir", default=str(ROOT / "runs"))
    p.add_argument("--tag", default="", help="optional experiment name -> runs/<model>_<tag>/")
    p.add_argument("--force", action="store_true", help="delete and rerun only the selected model/seeds")
    return p


def add_train_args(p):
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=None, help="default 1e-3 (cnn, rnn), 2e-4 (gan)")
    p.add_argument("--channels", type=int, default=112, help="CNN / GAN generator channels")
    p.add_argument("--dilations", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    p.add_argument("--unet_channels", type=int, default=16, help="U-Net first-level channels (doubles per level)")
    p.add_argument("--rnn_hidden", type=int, default=208)
    p.add_argument("--crop_seconds", type=float, default=1.0, help="1 s keeps an epoch under ~3 min on an 8 GB laptop GPU")
    p.add_argument("--n_fft", type=int, default=512)
    p.add_argument("--hop", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--l1_weight", type=float, default=100.0, help="GAN")
    p.add_argument("--pretrain_epochs", type=int, default=5, help="GAN")
    return p


def make_config(args, seed):
    """Only the settings that affect the result of this model (used for the mismatch guard)."""
    lr = args.lr if args.lr is not None else (2e-4 if args.model == "gan" else 1e-3)
    cfg = dict(model=args.model, seed=seed, tag=args.tag, epochs=args.epochs, batch_size=args.batch_size,
               lr=lr, crop_seconds=args.crop_seconds, n_fft=args.n_fft, hop=args.hop)
    if args.model in ("cnn", "gan"):
        cfg.update(channels=args.channels, dilations=list(args.dilations))
    if args.model == "unet":
        cfg.update(unet_channels=args.unet_channels)
    if args.model == "rnn":
        cfg.update(rnn_hidden=args.rnn_hidden)
    if args.model == "gan":
        cfg.update(l1_weight=args.l1_weight, pretrain_epochs=args.pretrain_epochs)
    return cfg


def model_name(model, tag=""):
    return f"{model}_{tag}" if tag else model


def model_dir(out_dir, model, tag=""):
    return Path(out_dir) / model_name(model, tag)


def run_dir(out_dir, model, tag, seed):
    return model_dir(out_dir, model, tag) / f"seed{seed}"


def check_config(rdir, cfg):
    """Stop with a clear message if an existing run was made with different settings."""
    path = rdir / "config.json"
    if not path.exists():
        return
    old = json.loads(path.read_text())
    diff = {k: (old.get(k), cfg.get(k)) for k in set(old) | set(cfg) if old.get(k) != cfg.get(k)}
    if diff:
        lines = "\n".join(f"  {k}: existing={a!r} new={b!r}" for k, (a, b) in sorted(diff.items()))
        sys.exit(f"ERROR: {rdir} was created with different settings:\n{lines}\n"
                 f"Use --tag <name> for a new experiment, or --force to overwrite this run.")


# ------------------------------------------------------------------ general
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


# ------------------------------------------------------------------ metrics
def si_sdr_torch(ref, est, eps=1e-8):
    """SI-SDR in dB for (..., L) tensors."""
    ref = ref - ref.mean(-1, keepdim=True)
    est = est - est.mean(-1, keepdim=True)
    proj = (est * ref).sum(-1, keepdim=True) * ref / (ref.pow(2).sum(-1, keepdim=True) + eps)
    return 10 * torch.log10(proj.pow(2).sum(-1) / ((est - proj).pow(2).sum(-1) + eps) + eps)


def si_sdr_np(ref, est, eps=1e-8):
    return float(si_sdr_torch(torch.from_numpy(ref).double(), torch.from_numpy(est).double(), eps))


def snr_np(ref, est, eps=1e-12):
    return float(10 * np.log10((np.sum(ref ** 2) + eps) / (np.sum((ref - est) ** 2) + eps)))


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
