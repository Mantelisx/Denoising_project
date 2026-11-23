"""Shared data, metrics, and reporting utilities for speech experiments."""

from collections import defaultdict, deque
from dataclasses import dataclass
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import tempfile
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pesq import pesq
from pystoi import stoi
from scipy.io import wavfile
from scipy.signal import spectrogram

from steps.denoise_lib.audio import read_wav, snr_db


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "sound_data"
SAMPLE_RATE = 16000
DNSMOS_COMMIT = "591184a9fcb2cbdec02520fed81a32bbbf9d73ff"
DNSMOS_FILES = {
    "DNSMOS/dnsmos_local.py": "e32032e97541fde9a98fdc12745d5c1e09e5c7f1",
    "DNSMOS/DNSMOS/model_v8.onnx": "15f1da4d9142bffa65ac6e9dc2e89857fc85b845",
    "DNSMOS/DNSMOS/sig_bak_ovr.onnx": "814b8dc6dafa729c0b821a64bef2e7156dc0c01a",
}


@dataclass(frozen=True)
class Pair:
    name: str
    speaker: str
    clean: Path
    noisy: Path


def paired_files(split):
    if split not in {"trainset_56spk", "testset"}:
        raise ValueError(f"Unknown dataset split: {split}")
    folders = [DATA / f"{kind}_{split}_wav" for kind in ("clean", "noisy")]
    for folder in folders:
        if not folder.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {folder}")
    clean, noisy = ({p.name: p for p in folder.glob("*.wav")} for folder in folders)
    if not clean or not noisy:
        raise ValueError(f"No WAV files in one or both {split} directories")
    if clean.keys() != noisy.keys():
        raise ValueError(
            f"Unmatched {split} WAV filenames: "
            f"{len(noisy.keys() - clean.keys())} missing clean, "
            f"{len(clean.keys() - noisy.keys())} missing noisy"
        )
    pairs = []
    for name in sorted(clean):
        match = re.fullmatch(r"(p\d+)_\d+\.wav", name, re.IGNORECASE)
        if not match:
            raise ValueError(f"Unexpected WAV filename: {name}")
        pairs.append(Pair(name, match.group(1).lower(), clean[name], noisy[name]))
    return pairs


def round_robin(pairs, limit):
    groups = defaultdict(deque)
    for pair in pairs:
        groups[pair.speaker].append(pair)
    result = []
    while len(result) < limit and any(groups.values()):
        for speaker in sorted(groups):
            if groups[speaker] and len(result) < limit:
                result.append(groups[speaker].popleft())
    return result


def experiment_splits(mode, *, quick_train_samples=16):
    if mode not in {"quick", "full"}:
        raise ValueError("Mode must be 'quick' or 'full'")
    if isinstance(quick_train_samples, bool) or not isinstance(quick_train_samples, int) or quick_train_samples < 1:
        raise ValueError("quick_train_samples must be a positive integer")
    train = paired_files("trainset_56spk")
    test = paired_files("testset")
    speakers = sorted({pair.speaker for pair in train})
    if len(speakers) < 2:
        raise ValueError("At least two training speakers are needed for validation")
    validation_speakers = set(speakers[-max(1, len(speakers) // 10):])
    training = [pair for pair in train if pair.speaker not in validation_speakers]
    validation = [pair for pair in train if pair.speaker in validation_speakers]
    if {pair.speaker for pair in train} & {pair.speaker for pair in test}:
        raise ValueError("Training and test speakers overlap")
    if mode == "quick":
        if quick_train_samples > len(training):
            raise ValueError(
                f"Requested {quick_train_samples} quick training pairs, but only "
                f"{len(training)} are available after reserving validation speakers"
            )
        evaluation_samples = max(1, (quick_train_samples + 3) // 4)
        for split_name, pairs in (("validation", validation), ("test", test)):
            if evaluation_samples > len(pairs):
                raise ValueError(
                    f"Quick mode requires {evaluation_samples} {split_name} pairs "
                    f"(25% of {quick_train_samples} training pairs, rounded up), "
                    f"but only {len(pairs)} are available. Reduce QUICK_TRAIN_SAMPLES "
                    f"or use full mode."
                )
        training = round_robin(training, quick_train_samples)
        validation = round_robin(validation, evaluation_samples)
        test = round_robin(test, evaluation_samples)
    return training, validation, test


def load_pair(pair):
    clean, clean_rate = read_wav(pair.clean, SAMPLE_RATE)
    noisy, noisy_rate = read_wav(pair.noisy, SAMPLE_RATE)
    if clean_rate != SAMPLE_RATE or noisy_rate != SAMPLE_RATE or len(clean) != len(noisy):
        raise ValueError(f"Unaligned clean/noisy pair: {pair.name}")
    if not len(clean) or not np.isfinite(clean).all() or not np.isfinite(noisy).all():
        raise ValueError(f"Empty or invalid audio: {pair.name}")
    return clean.astype(np.float32), noisy.astype(np.float32)


def ensure_dnsmos():
    destination = ROOT / "analysis" / "external" / "microsoft_dnsmos"
    base = f"https://raw.githubusercontent.com/microsoft/DNS-Challenge/{DNSMOS_COMMIT}/"
    for name, expected in DNSMOS_FILES.items():
        path = destination / name
        if not path.exists():
            print(f"Downloading official DNSMOS file: {name}")
            with urllib.request.urlopen(base + name, timeout=120) as response:
                content = response.read()
            blob_hash = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
            if blob_hash != expected:
                raise ValueError(f"DNSMOS download checksum mismatch: {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        content = path.read_bytes()
        blob_hash = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
        if blob_hash != expected:
            raise ValueError(f"DNSMOS file checksum mismatch: {path}")
    license_path = destination / "LICENSE"
    if not license_path.exists():
        with urllib.request.urlopen(base + "LICENSE", timeout=120) as response:
            license_path.write_bytes(response.read())
    script = destination / "DNSMOS" / "dnsmos_local.py"
    spec = importlib.util.spec_from_file_location("microsoft_dnsmos", script)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import DNSMOS implementation: {script}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    models = destination / "DNSMOS" / "DNSMOS"
    return module.ComputeScore(str(models / "sig_bak_ovr.onnx"), str(models / "model_v8.onnx"))


def evaluate_signal(reference, estimate, scorer):
    if reference.shape != estimate.shape or reference.ndim != 1:
        raise ValueError("Reference and estimate must be aligned mono signals")
    if not np.isfinite(estimate).all():
        raise ValueError("Enhanced signal contains non-finite values")
    estimate = np.clip(estimate, -1.0, 1.0).astype(np.float32)
    with tempfile.TemporaryDirectory(prefix="speech_dnsmos_") as folder:
        path = Path(folder) / "signal.wav"
        wavfile.write(path, SAMPLE_RATE, estimate)
        dns = scorer(str(path), SAMPLE_RATE, False)
    row = {
        "snr_db": float(snr_db(reference, estimate)),
        "pesq_wb": float(pesq(SAMPLE_RATE, reference, estimate, "wb")),
        "stoi": float(stoi(reference, estimate, SAMPLE_RATE, extended=False)),
        "dnsmos_ovrl": float(dns["OVRL"]),
        "dnsmos_sig": float(dns["SIG"]),
        "dnsmos_bak": float(dns["BAK"]),
        "dnsmos_p808": float(dns["P808_MOS"]),
    }
    if not all(np.isfinite(value) for value in row.values()):
        raise ValueError("Metric returned a non-finite value")
    return row


def evaluate_methods(test_pairs, methods, output_dir, mode, example_name="p232_001.wav",
                     *, include_noisy=True, checkpoint_path=None):
    if not methods and not include_noisy:
        raise ValueError("At least one method is required when the noisy baseline is disabled")
    if "noisy" in methods:
        raise ValueError("'noisy' is reserved for the unprocessed baseline")
    output_dir.mkdir(parents=True, exist_ok=True)
    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        with checkpoint_path.open("x", encoding="utf-8", newline="") as checkpoint:
            checkpoint.write("file,speaker,method,snr_db,pesq_wb,stoi,dnsmos_ovrl,dnsmos_sig,dnsmos_bak,dnsmos_p808\n")
    scorer = ensure_dnsmos()
    rows = []
    example = None
    for pair in test_pairs:
        clean, noisy = load_pair(pair)
        signals = {"noisy": noisy} if include_noisy else {}
        for name, method in methods.items():
            enhanced = np.asarray(method(noisy), dtype=np.float32)
            if enhanced.shape != noisy.shape:
                raise ValueError(f"{name} returned the wrong signal length for {pair.name}")
            signals[name] = np.clip(enhanced, -1.0, 1.0)
        for name, signal in signals.items():
            metrics = evaluate_signal(clean, signal, scorer)
            rows.append({"file": pair.name, "speaker": pair.speaker, "method": name, **metrics})
            print(f"{pair.name} {name}: SNR {metrics['snr_db']:.2f} dB")
        if checkpoint_path is not None:
            pd.DataFrame(rows[-len(signals):]).to_csv(checkpoint_path, mode="a", header=False, index=False)
        if pair.name == example_name:
            example = (clean, signals)
    if example is None:
        raise ValueError(f"Example {example_name} is not in the selected test subset")
    per_file = pd.DataFrame(rows)
    metrics = ["snr_db", "pesq_wb", "stoi", "dnsmos_ovrl", "dnsmos_sig", "dnsmos_bak", "dnsmos_p808"]
    summary = per_file.groupby("method", sort=False)[metrics].mean().reset_index()
    summary.insert(1, "n_files", per_file.groupby("method", sort=False).size().to_numpy())
    per_file.to_csv(output_dir / "metrics_per_file.csv", index=False)
    summary.to_csv(output_dir / "metrics_summary.csv", index=False)
    per_file.to_latex(output_dir / "metrics_per_file.tex", index=False, float_format="%.3f", escape=True)
    summary.to_latex(output_dir / "metrics_summary.tex", index=False, float_format="%.3f", escape=True)
    (output_dir / "run.json").write_text(json.dumps({
        "mode": mode,
        "test_files": [pair.name for pair in test_pairs],
        "sample_rate_hz": SAMPLE_RATE,
        "methods": list(methods),
        "includes_noisy_baseline": include_noisy,
        "dnsmos": "Microsoft DNSMOS P.835 regular (not personalized)",
        "dnsmos_commit": DNSMOS_COMMIT,
    }, indent=2), encoding="utf-8")
    plot_example(example_name, *example, per_file, output_dir)
    return per_file, summary


def plot_example(name, clean, signals, per_file, output_dir):
    items = list(signals.items())
    fig, axes = plt.subplots(len(items), 1, figsize=(11, 2.4 * len(items)), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, (label, signal) in zip(axes, items):
        frequencies, times, power = spectrogram(signal, SAMPLE_RATE, nperseg=512, noverlap=384)
        image = ax.pcolormesh(times, frequencies, 10 * np.log10(np.maximum(power, 1e-12)),
                              vmin=-100, vmax=-30, shading="auto", cmap="magma")
        ax.set(title=label, ylabel="Hz", ylim=(0, 8000))
    axes[-1].set_xlabel("Seconds")
    fig.colorbar(image, ax=axes, label="Power spectral density (dB)")
    fig.suptitle(f"Noisy and enhanced spectrograms: {name}")
    fig.savefig(output_dir / "example_spectrograms.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 3), constrained_layout=True)
    frequencies, times, power = spectrogram(clean, SAMPLE_RATE, nperseg=512, noverlap=384)
    image = ax.pcolormesh(times, frequencies, 10 * np.log10(np.maximum(power, 1e-12)),
                          vmin=-100, vmax=-30, shading="auto", cmap="magma")
    ax.set(title=f"Clean reference spectrogram: {name}", xlabel="Seconds", ylabel="Hz", ylim=(0, 8000))
    fig.colorbar(image, ax=ax, label="Power spectral density (dB)")
    fig.savefig(output_dir / "example_clean_reference.png", dpi=150)
    plt.close(fig)
    selected = per_file[per_file["file"] == name]
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    ax.bar(selected["method"], selected["snr_db"])
    ax.set(title=f"SNR vs clean reference: {name}", ylabel="SNR (dB)")
    ax.tick_params(axis="x", labelrotation=25)
    fig.savefig(output_dir / "example_snr.png", dpi=150)
    plt.close(fig)
