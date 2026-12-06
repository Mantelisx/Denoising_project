"""Single-channel traditional filters for 16 kHz audio."""
import numpy as np
from padasip.filters import FilterNLMS
from pyroomacoustics.denoise.iterative_wiener import compute_wiener_filter
from scipy.signal import istft, stft
from skimage.restoration import denoise_wavelet

SAMPLE_RATE = 16000
FRAME_LENGTH = 512
HOP = 128
NOISE_SECONDS = 0.2


def _audio(signal):
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim != 1 or not signal.size or not np.isfinite(signal).all():
        raise ValueError("Expected non-empty, finite mono audio")
    return signal


def _spectrum(signal):
    padded = np.pad(signal, (0, max(0, FRAME_LENGTH - len(signal))))
    _, _, spectrum = stft(padded, fs=SAMPLE_RATE, window="hann",
                          nperseg=FRAME_LENGTH, noverlap=FRAME_LENGTH - HOP)
    return spectrum


def _reconstruct(spectrum, length):
    _, result = istft(spectrum, fs=SAMPLE_RATE, window="hann",
                      nperseg=FRAME_LENGTH, noverlap=FRAME_LENGTH - HOP)
    result = result[:length]
    if result.shape != (length,) or not np.isfinite(result).all():
        raise ValueError("STFT reconstruction returned invalid audio")
    return result


def _noise_power(spectrum):
    # The first 0.2 seconds are assumed to contain noise without speech.
    frames = max(1, round(NOISE_SECONDS * SAMPLE_RATE / HOP))
    return np.mean(np.abs(spectrum[:, :frames]) ** 2, axis=1)


def wiener(signal):
    """Decision-directed spectral Wiener gain applied to each STFT frame."""
    signal = _audio(signal)
    if not np.any(signal):
        return signal.copy()

    # Convert the noisy waveform to a complex STFT (Hann window, 512/128 samples).
    noisy_stft = _spectrum(signal)

    # Estimate noise power from the first 0.2 s, assumed to be speech-free.
    noise_power = _noise_power(noisy_stft) + 1e-12
    enhanced_stft = np.empty_like(noisy_stft)
    previous_speech_power = np.abs(noisy_stft[:, 0]) ** 2

    for frame in range(noisy_stft.shape[1]):
        noisy_power = np.abs(noisy_stft[:, frame]) ** 2
        posterior_snr = noisy_power / noise_power

        # Decision-directed estimate: combine the previous output and current frame.
        prior_snr = (0.98 * previous_speech_power / noise_power
                     + 0.02 * np.maximum(posterior_snr - 1, 0))
        prior_snr = np.maximum(prior_snr, 10 ** (-15 / 10))
        speech_power = prior_snr * noise_power

        # Wiener gain = speech_power / (speech_power + noise_power).
        gain = compute_wiener_filter(speech_power, noise_power)
        enhanced_stft[:, frame] = gain * noisy_stft[:, frame]
        previous_speech_power = np.abs(enhanced_stft[:, frame]) ** 2

    # Reconstruct a waveform with the same length as the input.
    return _reconstruct(enhanced_stft, len(signal))


def spectral_subtraction(signal):
    """Power spectral subtraction with an estimated noise floor."""
    signal = _audio(signal)
    if not np.any(signal):
        return signal.copy()

    # Estimate noise from the first 0.2 s, assumed to be speech-free.
    noisy_stft = _spectrum(signal)
    noise_power = _noise_power(noisy_stft)[:, None]
    noisy_power = np.abs(noisy_stft) ** 2

    # Subtract noise power, retaining a floor of 5% of the estimated noise power.
    clean_power = np.maximum(noisy_power - noise_power, 0.05 * noise_power)

    # Combine the estimated magnitude with the noisy phase, then reconstruct.
    enhanced_stft = np.sqrt(clean_power) * np.exp(1j * np.angle(noisy_stft))
    return _reconstruct(enhanced_stft, len(signal))


def adaptive_nlms(signal):
    """padasip NLMS predicts each sample using a delayed noisy signal."""
    signal = _audio(signal)

    # Use 32 delayed samples as input; the delay is 2 ms at 16 kHz.
    taps, delay = 32, 32
    start = delay + taps - 1
    if len(signal) <= start:
        raise ValueError("NLMS requires audio longer than the delay and filter history")
    history = np.lib.stride_tricks.sliding_window_view(signal, taps)[:len(signal) - start, ::-1]

    # Predict the current sample from its delayed history using the library's NLMS filter.
    adaptive_filter = FilterNLMS(n=taps, mu=0.1, eps=1e-8, w="zeros")
    prediction, _, _ = adaptive_filter.run(signal[start:], history)

    # Keep the initial samples unchanged until enough delayed history is available.
    result = np.concatenate((signal[:start], prediction))
    if result.shape != signal.shape or not np.isfinite(result).all():
        raise ValueError("NLMS returned invalid audio")
    return result


def wavelet(signal):
    """scikit-image BayesShrink wavelet denoising with soft thresholding."""
    signal = _audio(signal)
    if len(signal) < 32:
        raise ValueError("Wavelet denoising requires at least 32 samples")
    if not np.any(signal):
        return signal.copy()

    # The library estimates noise from the signal and soft-thresholds wavelet coefficients.
    result = denoise_wavelet(signal, wavelet="db1", mode="soft", method="BayesShrink",
                             channel_axis=None)
    if not np.isfinite(result).all():
        raise ValueError("Wavelet denoising returned non-finite audio")
    return result


METHODS = {
    "wiener": wiener,
    "spectral_subtraction": spectral_subtraction,
    "adaptive_nlms": adaptive_nlms,
    "wavelet": wavelet,
}
