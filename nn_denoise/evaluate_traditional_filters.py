"""Evaluate traditional_filters.py on the same full test set as the neural models."""
import argparse
import time
from pathlib import Path

from evaluate import METRICS, evaluate_system

import numpy as np
import pandas as pd

import data
from traditional_filters import METHODS
from utils import ROOT, SR, latex_table, load_splits


def make_enhancer(name, function):
    """Adapt one filter to the interface used by evaluate_system."""
    def enhance(cache, names):
        outputs, audio_seconds = [], 0.0
        start = time.perf_counter()
        for filename in names:
            # The filter receives only noisy audio; the clean signal is used later for metrics.
            noisy, _ = cache.get_by_name(filename)
            signal = noisy.numpy()
            result = np.asarray(function(signal))
            if result.shape != signal.shape or not np.isfinite(result).all():
                raise ValueError(f"{name} returned invalid audio for {filename}")
            outputs.append(result.astype(np.float32))
            audio_seconds += len(signal) / SR
        if audio_seconds <= 0:
            raise ValueError(f"{name} received no audio")

        # Real-time factor includes loading/filtering time divided by audio duration.
        return outputs, (time.perf_counter() - start) / audio_seconds

    return enhance


def write_results(out_dir, names):
    """Combine completed filters' test-set summaries into CSV and LaTeX tables."""
    summaries = []
    expected = set(names)
    if len(expected) != len(names) or not names:
        raise ValueError("The test split must contain unique files")
    for name in METHODS:
        edir = out_dir / name
        # Ignore filters that have not completed evaluation.
        if not (edir / "EVAL_DONE").exists():
            continue

        # Check that every test file appears once and all reported metrics are finite.
        per_file = pd.read_csv(edir / "per_file_metrics.csv")
        if (len(per_file) != len(names) or per_file["file"].duplicated().any()
                or set(per_file["file"]) != expected):
            raise ValueError(f"{name}: saved results do not match the test split: {edir}")
        values = per_file[METRICS].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            bad_rows = per_file.loc[~np.isfinite(values).all(axis=1), "file"].tolist()
            raise ValueError(f"{name}: non-finite metrics for {bad_rows[:5]} in {edir}")
        summary = pd.read_csv(edir / "summary.csv")
        if len(summary) != 1 or summary.iloc[0]["system"] != name or summary.iloc[0]["n_files"] != len(names):
            raise ValueError(f"{name}: invalid saved summary in {edir}")
        summaries.append(summary)
    if not summaries:
        raise ValueError(f"No completed traditional-filter evaluations in {out_dir}")

    # Each summary contains the mean metric values for one filter over the test files.
    result = pd.concat(summaries, ignore_index=True)
    result.to_csv(out_dir / "results.csv", index=False)
    header = ["Method", "SNR", "SI-SDR", "SI-SDRi", "PESQ", "STOI", "ESTOI", "SIG", "BAK", "OVRL"]
    rows = [[row["system"], *[f"{row[metric]:.3f}" for metric in METRICS]]
            for _, row in result.iterrows()]
    table = latex_table(header, rows,
                        "Traditional filters on the full test set. SNR, SI-SDR and SI-SDRi are in dB; "
                        "SIG, BAK and OVRL are DNSMOS scores.",
                        "tab:traditional-filters")
    (out_dir / "results.tex").write_text(table, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=tuple(METHODS), default=list(METHODS),
                        help="filters to evaluate (default: all four)")
    parser.add_argument("--cache_dir", default=str(ROOT / "cache_16k"))
    parser.add_argument("--out_dir", default=str(ROOT / "runs" / "traditional_filters"))
    parser.add_argument("--metric_workers", type=int, default=1,
                        help="parallel metric processes (default: 1 to reduce RAM use)")
    args = parser.parse_args()
    if args.metric_workers < 1:
        parser.error("--metric_workers must be at least 1")

    # Use the same test filenames and 16 kHz audio cache as neural-model evaluation.
    names = load_splits()["test"]
    cache = data.Cache(args.cache_dir, "test")
    out_dir = Path(args.out_dir)

    # Process filters one at a time; repeated method names are evaluated only once.
    for name in dict.fromkeys(args.methods):
        # The shared evaluator saves per-file metrics, a summary, example WAVs,
        # and EVAL_DONE in each filter's folder; completed evaluations are skipped.
        evaluate_system(name, out_dir / name,
                        make_enhancer(name, METHODS[name]),
                        cache, names, args, {})

        # Update the combined tables after each completed filter.
        write_results(out_dir, names)
    print(f"Combined tables: {out_dir / 'results.csv'} and {out_dir / 'results.tex'}")


if __name__ == "__main__":
    main()
