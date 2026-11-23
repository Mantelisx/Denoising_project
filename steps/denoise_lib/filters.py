"""Classical single-channel speech enhancement filters."""
import numpy as np
from scipy.signal import istft, stft

N_FFT = 512
HOP = 128


def to_stft(x, sr):
    _, _, Y = stft(x, fs=sr, window="hann", nperseg=N_FFT, noverlap=N_FFT - HOP)
    return Y


def from_stft(Y, sr, length):
    _, x = istft(Y, fs=sr, window="hann", nperseg=N_FFT, noverlap=N_FFT - HOP)
    x = x[:length]
    return np.pad(x, (0, length - len(x)))


def initial_noise_estimate(Y, sr, noise_ms, p):
    """Average of |Y|^p over the first frames, assumed to contain no speech."""
    frames = max(1, int(round(noise_ms / 1000 * sr / HOP)))
    return np.mean(np.abs(Y[:, :frames]) ** p, axis=1, keepdims=True)


def spectral_subtraction(x, sr, noise_ms=200, p=2.0, a=1.0, b=0.0):
    """|S| = [max(|Y|^p - a*D, b*D)]^(1/p) with D the noise estimate
    (Boll 1979; oversubtraction a and floor b from Berouti et al. 1979)."""
    Y = to_stft(x, sr)
    D = initial_noise_estimate(Y, sr, noise_ms, p)
    mag = np.maximum(np.abs(Y) ** p - a * D, b * D) ** (1 / p)
    return from_stft(mag * np.exp(1j * np.angle(Y)), sr, len(x))


def wiener_decision_directed(x, sr, noise_ms=200, eta=0.98, xi_min_db=-15.0):
    """Frequency-domain Wiener gain G = xi / (1 + xi) with the a priori SNR
    estimated by the decision-directed rule of Ephraim and Malah (1984)."""
    Y = to_stft(x, sr)
    D = initial_noise_estimate(Y, sr, noise_ms, 2)[:, 0] + 1e-12
    xi_min = 10 ** (xi_min_db / 10)
    S = np.empty_like(Y)
    prev_power = np.abs(Y[:, 0]) ** 2
    for m in range(Y.shape[1]):
        power = np.abs(Y[:, m]) ** 2
        gamma = power / D
        xi = eta * prev_power / D + (1 - eta) * np.maximum(gamma - 1, 0)
        xi = np.maximum(xi, xi_min)
        S[:, m] = xi / (1 + xi) * Y[:, m]
        prev_power = np.abs(S[:, m]) ** 2
    return from_stft(S, sr, len(x))


def wiener_oracle(noisy, clean, sr):
    """Wiener gain computed from the true speech and noise power. It needs the
    clean signal, so it is only an upper bound for this gain, not a usable
    denoiser."""
    Y = to_stft(noisy, sr)
    S_pow = np.abs(to_stft(clean, sr)) ** 2
    V_pow = np.abs(to_stft(noisy - clean, sr)) ** 2
    return from_stft(S_pow / (S_pow + V_pow + 1e-12) * Y, sr, len(noisy))


def adaptive_line_enhancer(x, sr, delay_ms=2.0, taps=32, step_size=0.1, epsilon=1e-8):
    """Estimate predictable signal components using delayed-input NLMS."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Input must be a finite mono signal")
    if (not np.isfinite([sr, delay_ms, step_size, epsilon]).all()
            or sr <= 0 or delay_ms <= 0 or isinstance(taps, bool)
            or not isinstance(taps, (int, np.integer)) or taps < 1
            or not 0 < step_size < 2 or epsilon <= 0):
        raise ValueError("Invalid adaptive filter parameters")
    delay = max(1, round(delay_ms * sr / 1000))
    start = delay + taps - 1
    result = x.copy()
    weights = np.zeros(taps)
    for n in range(start, len(x)):
        reference = x[n - delay - taps + 1:n - delay + 1][::-1]
        prediction = np.dot(weights, reference)
        error = x[n] - prediction
        weights += (step_size * error / (epsilon + np.dot(reference, reference))) * reference
        result[n] = prediction
    return result


def wavelet_threshold(x, sr, noise_ms=200, wavelet="db4", level=4):
    """Soft-threshold wavelet details using noise from the initial segment."""
    import pywt

    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Input must be a finite mono signal")
    if (not np.isfinite([sr, noise_ms]).all() or sr <= 0 or noise_ms <= 0
            or isinstance(level, bool) or not isinstance(level, (int, np.integer))
            or level < 1):
        raise ValueError("Invalid wavelet filter parameters")
    wavelet = pywt.Wavelet(wavelet)
    noise_samples = min(len(x), max(1, round(sr * noise_ms / 1000)))
    if pywt.dwt_max_level(noise_samples, wavelet.dec_len) < level:
        raise ValueError("Initial noise segment is too short for the wavelet level")
    coeffs = pywt.wavedec(x, wavelet, mode="symmetric", level=level)
    noise_coeffs = pywt.wavedec(x[:noise_samples], wavelet, mode="symmetric", level=level)
    filtered = [coeffs[0]]
    for detail, noise_detail in zip(coeffs[1:], noise_coeffs[1:]):
        sigma = np.median(np.abs(noise_detail - np.median(noise_detail))) / 0.6744897501960817
        threshold = sigma * np.sqrt(2 * np.log(len(detail)))
        filtered.append(pywt.threshold(detail, threshold, mode="soft") if threshold > 0 else detail)
    return pywt.waverec(filtered, wavelet, mode="symmetric")[:len(x)]
