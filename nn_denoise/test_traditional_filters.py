import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluate import METRICS
from evaluate_traditional_filters import make_enhancer, write_results
from traditional_filters import METHODS, _reconstruct, _spectrum, adaptive_nlms, spectral_subtraction, wavelet, wiener
from steps.denoise_lib.filters import spectral_subtraction as reference_spectral_subtraction
from steps.denoise_lib.filters import wiener_decision_directed


class Cache:
    def get_by_name(self, name):
        return torch.tensor([0.1, 0.2, 0.3]), torch.zeros(3)


class TraditionalFilterTests(unittest.TestCase):
    def test_filter_outputs(self):
        signal = np.random.default_rng(42).normal(0, 0.1, 4001)
        for name, method in METHODS.items():
            with self.subTest(method=name):
                result = method(signal)
                self.assertEqual(result.shape, signal.shape)
                self.assertTrue(np.isfinite(result).all())
                np.testing.assert_array_equal(method(np.zeros(4001)), np.zeros(4001))

    def test_filters_reject_invalid_audio(self):
        for name, method in METHODS.items():
            with self.subTest(method=name):
                with self.assertRaises(ValueError):
                    method(np.array([np.nan]))
        for method in (adaptive_nlms, wavelet):
            with self.assertRaises(ValueError):
                method(np.ones(4))

    def test_spectral_filters_match_report_formulas(self):
        signal = np.random.default_rng(42).normal(0, 0.1, 4001)
        np.testing.assert_allclose(wiener(signal), wiener_decision_directed(signal, 16000), atol=1e-12)
        np.testing.assert_allclose(
            spectral_subtraction(signal),
            reference_spectral_subtraction(signal, 16000, p=2, a=1.0, b=0.05), atol=1e-12,
        )

    def test_spectral_filters_handle_silent_initial_noise(self):
        signal = np.concatenate((np.zeros(4000), np.ones(512) * 0.1))
        for method in (wiener, spectral_subtraction):
            with self.subTest(method=method.__name__):
                result = method(signal)
                self.assertEqual(result.shape, signal.shape)
                self.assertTrue(np.isfinite(result).all())

    def test_stft_roundtrip_preserves_alignment_and_tail(self):
        rng = np.random.default_rng(17)
        for length in (1, 123, 512, 4001):
            with self.subTest(length=length):
                signal = rng.normal(0, 0.1, length)
                np.testing.assert_allclose(_reconstruct(_spectrum(signal), length), signal, atol=1e-12)
                self.assertEqual(wiener(signal).shape, signal.shape)
                self.assertEqual(spectral_subtraction(signal).shape, signal.shape)

    def test_enhancer_validates_audio(self):
        outputs, rtf = make_enhancer("test", lambda x: x * 2)(Cache(), ["a.wav"])
        np.testing.assert_allclose(outputs[0], [0.2, 0.4, 0.6])
        self.assertGreaterEqual(rtf, 0)
        with self.assertRaisesRegex(ValueError, "a.wav"):
            make_enhancer("test", lambda x: np.array([np.nan]))(Cache(), ["a.wav"])

    def test_combined_tables_include_completed_methods_and_all_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("wiener", "wavelet"):
                edir = root / name
                edir.mkdir(parents=True)
                rows = [{"file": filename, **{metric: 1.0 for metric in METRICS}}
                        for filename in ("a.wav", "b.wav")]
                pd.DataFrame(rows).to_csv(edir / "per_file_metrics.csv", index=False)
                pd.DataFrame([{"system": name, "n_files": 2, **{metric: 1.0 for metric in METRICS}}]
                             ).to_csv(edir / "summary.csv", index=False)
                (edir / "EVAL_DONE").touch()
            write_results(root, ["a.wav", "b.wav"])
            result = pd.read_csv(root / "results.csv")
            self.assertEqual(list(result["system"]), ["wiener", "wavelet"])
            self.assertTrue(set(METRICS).issubset(result.columns))
            table = (root / "results.tex").read_text(encoding="utf-8")
            self.assertIn("SI-SDRi", table)
            self.assertIn("wavelet", table)
            self.assertEqual(table.count(r" \\"), len(result) + 1)

            bad = root / "wiener" / "per_file_metrics.csv"
            frame = pd.read_csv(bad)
            frame.loc[0, "pesq"] = np.nan
            frame.to_csv(bad, index=False)
            with self.assertRaisesRegex(ValueError, "non-finite metrics"):
                write_results(root, ["a.wav", "b.wav"])
            frame.loc[0, "pesq"] = 1.0
            frame.loc[0, "file"] = "b.wav"
            frame.to_csv(bad, index=False)
            with self.assertRaisesRegex(ValueError, "do not match the test split"):
                write_results(root, ["a.wav", "b.wav"])


if __name__ == "__main__":
    unittest.main()
