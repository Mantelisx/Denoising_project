"""Evaluate the RNN2D + simple comb-filter hybrid on the test set.

Run from nn_denoise:
    python hybrid_model.py                   # full test set
    python hybrid_model.py --max_files 10    # first 10 test files
"""
import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import evaluate
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from data import Cache
from utils import ROOT, SR, load_splits

DEFAULT_RUN = ROOT / "runs" / "fresh_5seeds" / "rnn_2d_2026_12_02_13_31" / "seed4"
RESULT_FILES = ("per_file_metrics.csv", "summary.csv", "hybrid_config.json", "EVAL_DONE")


def _validate_filter_settings(threshold, contribution, n_fft, hop):
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    if not math.isfinite(contribution) or not 0 <= contribution <= 1:
        raise ValueError("contribution must be between 0 and 1")
    if not isinstance(n_fft, int) or n_fft % 2 or n_fft <= SR // 70:
        raise ValueError("n_fft must be even and greater than the largest pitch lag")
    if not isinstance(hop, int) or not 0 < hop <= n_fft // 2:
        raise ValueError("hop must be between 1 and n_fft // 2")


def comb_postfilter(wave, threshold=0.7, contribution=0.05, n_fft=512, hop=128):
    """Apply a pitch-based comb filter to RNN output shaped (batch, samples).

    The default 512-sample frames are 32 ms long at 16 kHz, with an 8 ms hop.
    Strongly periodic frames are mixed with a pitch-delayed copy of the same
    waveform; other frames pass through unchanged.
    """
    _validate_filter_settings(threshold, contribution, n_fft, hop)
    if not isinstance(wave, torch.Tensor):
        raise TypeError("wave must be a torch.Tensor")
    if wave.ndim != 2 or wave.shape[0] == 0 or wave.shape[1] == 0:
        raise ValueError("wave must have shape (batch, samples) with non-empty dimensions")
    if wave.dtype not in (torch.float32, torch.float64):
        raise TypeError("wave must contain float32 or float64 samples")
    if not torch.isfinite(wave).all():
        raise ValueError("wave must contain only finite samples")

    # Pad the ends so overlapping frames also cover the beginning and end.
    # blocks has shape (batch, frames, samples per frame).
    blocks = F.pad(wave, (n_fft // 2, n_fft // 2)).unfold(-1, n_fft, hop)
    # Remove each frame's average only for pitch detection, not for filtering.
    centered = blocks - blocks.mean(dim=-1, keepdim=True)
    # Try pitch periods from about 350 Hz to 70 Hz: 45 to 228 samples at 16 kHz.
    # arange excludes its upper bound, so +1 includes the last possible delay.
    lags = torch.arange(SR // 350, SR // 70 + 1, device=wave.device)
    # Autocorrelation compares each frame to delayed copies of itself.
    # Zero-padding the FFT to twice the frame length avoids circular overlap.
    fft = torch.fft.rfft(centered, n=2 * n_fft)
    corr = torch.fft.irfft(fft.abs().square(), n=2 * n_fft)[..., lags]
    # Divide by the energy of the two overlapping portions at each delay.
    # Cumulative squared samples let us calculate those energies efficiently.
    energy = F.pad(centered.square().cumsum(-1), (1, 0))
    norm = (energy[..., n_fft - lags] *
            (energy[..., -1:] - energy[..., lags])).clamp_min(1e-12).sqrt()
    # max(-1) searches the last dimension (possible lags), not "max minus 1".
    # strength is the best normalized match; best is its index in lags.
    strength, best = (corr / norm).max(-1)
    delay = lags[best]

    # Look up the pitch-delayed samples in the original RNN output, including
    # samples before the current frame. The added padding supplies zeros when
    # a delay reaches before the start of the recording.
    positions = (torch.arange(n_fft, device=wave.device) +
                 torch.arange(blocks.shape[1], device=wave.device)[:, None] * hop)
    history = F.pad(wave, (n_fft // 2 + SR // 70, n_fft // 2))
    indices = positions + SR // 70 - delay[..., None]
    delayed = history.gather(1, indices.flatten(1)).reshape_as(blocks)
    # Only use the delayed copy if the correlation exceeds the threshold.
    # With default settings this is 0.95 * current + 0.05 * delayed;
    # otherwise mix is zero and the frame is unchanged.
    mix = contribution * (strength > threshold).float()[..., None]
    filtered = (1 - mix) * blocks + mix * delayed

    # Blend overlapping frames with a Hann window. Divide by the summed
    # window weights to avoid changing the level where frames overlap.
    window = torch.hann_window(n_fft, dtype=wave.dtype).to(wave.device)
    out_len = (blocks.shape[1] - 1) * hop + n_fft

    def add(values):
        return F.fold(values.transpose(1, 2), (1, out_len),
                      (1, n_fft), stride=(1, hop)).flatten(1)

    summed = add(filtered * window)
    weight = add(window.expand(1, blocks.shape[1], -1))
    # Remove the initial padding and return the original recording length.
    start = n_fft // 2
    return (summed / weight.clamp_min(1e-8))[:, start:start + wave.shape[1]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--run_dir", type=Path, default=DEFAULT_RUN,
                        help="trained seed directory containing config.json and best.pt")
    parser.add_argument("--cache_dir", type=Path, default=ROOT / "cache_16k")
    parser.add_argument("--out_dir", type=Path, default=None,
                        help="output directory; existing result files are not overwritten")
    parser.add_argument("--max_files", type=int, default=None,
                        help="evaluate the first N test files instead of the full test set")
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--contribution", type=float, default=0.05,
                        help="delayed-signal weight")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    names = list(load_splits()["test"])
    if not names or len(set(names)) != len(names):
        raise ValueError("The test split must contain unique files")
    if args.max_files is not None:
        if not 1 <= args.max_files <= len(names):
            parser.error(f"--max_files must be between 1 and {len(names)}")
        names = names[:args.max_files]
    folder = "model" if args.max_files is None else f"model_first{len(names)}"
    out_dir = args.out_dir if args.out_dir is not None else ROOT / "runs" / "hybrid" / folder
    existing = [name for name in RESULT_FILES if (out_dir / name).exists()]
    if existing:
        parser.error(f"Result files already exist in {out_dir}: {', '.join(existing)}. "
                     "Use --out_dir to choose a new directory.")

    cfg = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
    _validate_filter_settings(args.threshold, args.contribution, cfg["n_fft"], cfg["hop"])
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available")
    device = torch.device("cuda" if args.device == "cuda" or
                          (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    cache = Cache(args.cache_dir, "test")

    # Reuse the project's DNSMOS setup and best-checkpoint RNN inference.
    print(f"Evaluating {len(names)} test files on {device}; output: {out_dir}")
    evaluate._init_worker()
    rnn_enhancer, n_params, best_epoch = evaluate.neural_enhancer(args.run_dir, device)
    rnn_outputs, _ = rnn_enhancer(cache, names)
    if len(rnn_outputs) != len(names):
        raise RuntimeError("The neural enhancer did not return one output per test file")

    rows = []
    with torch.inference_mode():
        for name, rnn_output in tqdm(zip(names, rnn_outputs), total=len(names), desc="Scoring hybrid"):
            noisy, clean = cache.get_by_name(name)
            if len(rnn_output) != len(noisy):
                raise ValueError(f"{name}: RNN output length does not match the input")
            rnn_wave = torch.from_numpy(rnn_output).to(device)[None]
            filtered = comb_postfilter(rnn_wave, args.threshold, args.contribution,
                                       cfg["n_fft"], cfg["hop"])[0].cpu().numpy()
            # Use the shared scorer for SNR, PESQ, STOI, DNSMOS and related metrics.
            row = evaluate.score_file((name, clean.numpy(), noisy.numpy(), filtered))
            invalid = [metric for metric in ["input_snr_db", *evaluate.METRICS]
                       if not math.isfinite(row[metric])]
            if invalid:
                raise ValueError(f"{name}: non-finite metric(s): {', '.join(invalid)}. "
                                 "No final results were saved.")
            rows.append(row)

    results = pd.DataFrame(rows)
    summary = {"system": f"{cfg['model']}+comb", "n_files": len(results),
               **{metric: results[metric].mean() for metric in evaluate.METRICS},
               "best_epoch": best_epoch, "params": n_params}
    settings = {"run_dir": str(args.run_dir.resolve()), "checkpoint": str((args.run_dir / "best.pt").resolve()),
                "test_files": len(names), "sample_rate": SR, "n_fft": cfg["n_fft"], "hop": cfg["hop"],
                "threshold": args.threshold, "contribution": args.contribution, "device": str(device)}

    # Write only after every file has valid scores; "x" prevents overwriting.
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "per_file_metrics.csv").open("x", encoding="utf-8", newline="") as output:
        results.to_csv(output, index=False)
    with (out_dir / "summary.csv").open("x", encoding="utf-8", newline="") as output:
        pd.DataFrame([summary]).to_csv(output, index=False)
    with (out_dir / "hybrid_config.json").open("x", encoding="utf-8") as output:
        json.dump(settings, output, indent=2)
    with (out_dir / "EVAL_DONE").open("x", encoding="utf-8") as output:
        output.write(datetime.now().isoformat(timespec="seconds"))

    print(pd.DataFrame([summary]).round(4).to_string(index=False))
    print(f"Results saved in {out_dir}")


if __name__ == "__main__":
    main()
