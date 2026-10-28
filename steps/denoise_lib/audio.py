"""Paths, wav input/output and signal measures shared by all steps."""
from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOUND_DATA = PROJECT_ROOT / "sound_data"
RESULT_ROOT = PROJECT_ROOT / "result"


def output_dir(script_file):
    """result/<python_file_name>/ for the step that calls this function."""
    path = RESULT_ROOT / Path(script_file).stem
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_wav(path, target_sr=None):
    """Read a wav as mono float64 in [-1, 1], optionally resampled."""
    sr, data = wavfile.read(path)
    if np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.float64) / np.iinfo(data.dtype).max
    else:
        data = data.astype(np.float64)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if target_sr is not None and sr != target_sr:
        g = gcd(int(sr), int(target_sr))
        data = resample_poly(data, target_sr // g, sr // g)
        sr = target_sr
    return data, sr


def write_wav(path, signal, sr):
    """Write 16-bit PCM. The level is not normalised, so loudness stays
    comparable between filters; it is only lowered if it would clip."""
    peak = np.max(np.abs(signal))
    if peak > 0.99:
        signal = signal * (0.99 / peak)
    wavfile.write(path, sr, np.round(signal * 32767).astype(np.int16))


def snr_db(reference, estimate):
    noise = reference - estimate
    return 10 * np.log10(np.sum(reference**2) / (np.sum(noise**2) + 1e-12))


def si_sdr_db(reference, estimate):
    """Scale-invariant SDR (Le Roux et al., 2019)."""
    reference = reference - reference.mean()
    estimate = estimate - estimate.mean()
    target = (np.dot(estimate, reference) / (np.dot(reference, reference) + 1e-12)) * reference
    error = estimate - target
    return 10 * np.log10(np.sum(target**2) / (np.sum(error**2) + 1e-12))
