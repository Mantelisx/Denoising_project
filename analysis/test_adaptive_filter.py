import unittest

import numpy as np

from steps.denoise_lib.audio import snr_db
from steps.denoise_lib.filters import adaptive_line_enhancer


class AdaptiveLineEnhancerTests(unittest.TestCase):
    def test_suppresses_uncorrelated_noise_on_periodic_signal(self):
        sr = 16000
        time = np.arange(2 * sr) / sr
        clean = 0.25 * np.sin(2 * np.pi * 200 * time) + 0.1 * np.sin(2 * np.pi * 340 * time)
        noisy = clean + np.random.default_rng(42).normal(0, 0.12, len(clean))
        enhanced = adaptive_line_enhancer(noisy, sr)
        self.assertEqual(enhanced.shape, noisy.shape)
        self.assertTrue(np.isfinite(enhanced).all())
        self.assertGreater(snr_db(clean, enhanced), snr_db(clean, noisy) + 2)

    def test_short_and_silent_signals(self):
        for signal in (np.zeros(16000), np.array([0.1, -0.2])):
            np.testing.assert_array_equal(adaptive_line_enhancer(signal, 16000), signal)

    def test_output_is_causal(self):
        signal = np.random.default_rng(1).normal(0, 0.1, 2000)
        modified = signal.copy()
        modified[1000:] += 1
        np.testing.assert_array_equal(
            adaptive_line_enhancer(signal, 16000)[:1000],
            adaptive_line_enhancer(modified, 16000)[:1000],
        )

    def test_rejects_invalid_input_and_parameters(self):
        for signal, kwargs in [
            (np.array([[1.0]]), {}),
            (np.array([np.nan]), {}),
            (np.ones(100), {"delay_ms": 0}),
            (np.ones(100), {"taps": 2.5}),
            (np.ones(100), {"step_size": 2}),
            (np.ones(100), {"epsilon": np.nan}),
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                adaptive_line_enhancer(signal, 16000, **kwargs)


if __name__ == "__main__":
    unittest.main()
