"""Classical single-channel filters (see report section 2: spectral subtraction
and Wiener filtering). All of them work on the STFT and keep the noisy phase."""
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
