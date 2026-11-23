"""Documented library alternatives to the report's classical filters."""

import numpy as np
import padasip as pa
import pandas as pd
import pyroomacoustics as pra
from skimage.restoration import denoise_wavelet, estimate_sigma

from analysis.experiment_utils import ROOT, SAMPLE_RATE

FRAME_LENGTH = 512
HOP = FRAME_LENGTH // 2
METRICS = (
    "snr_db", "pesq_wb", "stoi", "dnsmos_ovrl", "dnsmos_sig",
    "dnsmos_bak", "dnsmos_p808",
)
METHODS = (
    "wiener", "spectral_subtraction_mild", "spectral_subtraction_strong",
    "adaptive_nlms", "wavelet",
)


def _streaming_filter(noisy, filter_function):
    noisy = np.asarray(noisy, dtype=np.float64)
    if noisy.ndim != 1 or not len(noisy) or not np.isfinite(noisy).all():
        raise ValueError("Expected a non-empty, finite mono signal")
    if not np.any(noisy):
        return noisy.copy()
    padded = np.pad(noisy, (0, (-len(noisy)) % HOP + HOP))
    result = filter_function(padded)
    result = result[HOP:HOP + len(noisy)]
    if result.shape != noisy.shape or not np.isfinite(result).all():
        raise ValueError("The library filter returned an invalid signal")
    return result


def wiener(noisy):
    # IterativeWiener normalizes its spectrum by sqrt(frame_len).
    return _streaming_filter(
        noisy, lambda x: pra.denoise.apply_iterative_wiener(x, frame_len=FRAME_LENGTH)
    ) * np.sqrt(FRAME_LENGTH)


def _dithered(function):
    # pyroomacoustics divides by the frame energy; exactly silent frames (such
    # as the zero padding) give 0/0, so add inaudible (-200 dB) seeded noise.
    def apply(x):
        return function(x + np.random.default_rng(0).normal(0.0, 1e-10, len(x)))
    return apply


def spectral_subtraction(noisy, beta, min_gain):
    return _streaming_filter(
        noisy,
        _dithered(lambda x: pra.denoise.apply_spectral_sub(
            x, nfft=FRAME_LENGTH, db_reduc=-20 * np.log10(min_gain),
            lookback=12, beta=beta, alpha=0.5,
        )),
    )


def adaptive_nlms(noisy):
    noisy = np.asarray(noisy, dtype=np.float64)
    if noisy.ndim != 1 or not len(noisy) or not np.isfinite(noisy).all():
        raise ValueError("Expected a non-empty, finite mono signal")
    taps = 32
    delay = round(0.002 * SAMPLE_RATE)
    start = delay + taps - 1
    if len(noisy) <= start:
        return noisy.copy()
    history = np.lib.stride_tricks.sliding_window_view(noisy, taps)[:len(noisy) - start, ::-1]
    adaptive_filter = pa.filters.FilterNLMS(n=taps, mu=0.1, eps=1e-8, w="zeros")
    prediction, _, _ = adaptive_filter.run(noisy[start:], history)
    return np.concatenate((noisy[:start], prediction))


def wavelet(noisy):
    noisy = np.asarray(noisy, dtype=np.float64)
    if noisy.ndim != 1 or len(noisy) < round(0.2 * SAMPLE_RATE) or not np.isfinite(noisy).all():
        raise ValueError("Expected a finite mono signal of at least 200 ms")
    initial = noisy[:round(0.2 * SAMPLE_RATE)]
    if not np.any(initial):
        return noisy.copy()
    sigma = estimate_sigma(initial, channel_axis=None)
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("The wavelet library returned an invalid noise estimate")
    if sigma == 0:
        return noisy.copy()
    return denoise_wavelet(
        noisy, sigma=sigma, wavelet="db4", mode="soft", wavelet_levels=4,
        method="VisuShrink", rescale_sigma=False, channel_axis=None,
    )


def library_methods():
    return {
        "wiener": wiener,
        "spectral_subtraction_mild": lambda x: spectral_subtraction(x, beta=1.0, min_gain=0.05),
        "spectral_subtraction_strong": lambda x: spectral_subtraction(x, beta=4.0, min_gain=0.01),
        "adaptive_nlms": adaptive_nlms,
        "wavelet": wavelet,
    }


def load_original_metrics(test_pairs):
    """Load saved full-run results and require a matching row for every test file."""
    base = ROOT / "result" / "experiments" / "full"
    original = pd.concat(
        [pd.read_csv(base / folder / "metrics_per_file.csv")
         for folder in ("filters", "additional_filters")],
        ignore_index=True,
    )
    original = original[original["method"].isin(METHODS)]
    if original.duplicated(["file", "method"]).any():
        raise ValueError("Saved original results contain duplicate file/method rows")
    expected = pd.MultiIndex.from_product(
        [[pair.name for pair in test_pairs], METHODS], names=["file", "method"]
    )
    missing = expected.difference(pd.MultiIndex.from_frame(original[["file", "method"]]))
    if len(missing):
        raise ValueError(f"Saved full-run original results are missing {len(missing)} file/method rows")
    if not np.isfinite(original[list(METRICS)].to_numpy()).all():
        raise ValueError("Saved original results contain non-finite metrics")
    return original


def compare_with_original(per_file, original, output_dir):
    paired = per_file.merge(
        original[["file", "method", *METRICS]], on=["file", "method"],
        how="left", suffixes=("_library", "_original"), validate="one_to_one",
        indicator=True,
    )
    if (paired["_merge"] != "both").any():
        raise ValueError("Some library results have no matching saved original result")
    rows = []
    for method in METHODS:
        group = paired[paired["method"] == method]
        if group.empty:
            raise ValueError(f"No library results for {method}")
        row = {"method": method, "n_files": len(group)}
        for metric in METRICS:
            row[f"{metric}_original"] = group[f"{metric}_original"].mean()
            row[f"{metric}_library"] = group[f"{metric}_library"].mean()
            row[f"{metric}_diff"] = row[f"{metric}_library"] - row[f"{metric}_original"]
        rows.append(row)
    comparison = pd.DataFrame(rows)
    comparison.to_csv(output_dir / "comparison_with_original.csv", index=False)
    return comparison
