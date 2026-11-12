import unittest

import numpy as np

from steps.denoise_lib.audio import snr_db
from steps.denoise_lib.filters import wavelet_threshold


class WaveletThresholdTests(unittest.TestCase):
    def test_silence_and_length(self):
        for length in (16000, 16001):
            signal = np.zeros(length)
            enhanced = wavelet_threshold(signal, 16000)
            self.assertEqual(enhanced.shape, signal.shape)
            np.testing.assert_array_equal(enhanced, signal)

    def test_reduces_noise_on_synthetic_signal(self):
        rng = np.random.default_rng(42)
        sr = 16000
        time = np.arange(sr * 2) / sr
        clean = np.where(time < 0.2, 0, 0.3 * np.sin(2 * np.pi * 200 * time))
        noisy = clean + rng.normal(0, 0.1, len(time))
        enhanced = wavelet_threshold(noisy, sr)
        self.assertTrue(np.isfinite(enhanced).all())
        self.assertGreater(snr_db(clean, enhanced), snr_db(clean, noisy))

    def test_rejects_invalid_inputs(self):
        for signal, kwargs in [
            (np.array([[1.0]]), {}),
            (np.array([np.nan]), {}),
            (np.zeros(10), {}),
            (np.zeros(10000), {"noise_ms": 0}),
            (np.zeros(10000), {"level": 1.5}),
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                wavelet_threshold(signal, 16000, **kwargs)


if __name__ == "__main__":
    unittest.main()
