import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyroomacoustics as pra

from analysis.experiment_utils import evaluate_methods
from analysis.imported_filters import (
    HOP, METRICS, METHODS, _streaming_filter, adaptive_nlms,
    compare_with_original, library_methods, load_original_metrics,
)
from steps.denoise_lib.filters import adaptive_line_enhancer


class ImportedFilterTests(unittest.TestCase):
    def test_streaming_unity_gain_preserves_alignment_and_tail(self):
        signal = np.random.default_rng(42).normal(0, 0.1, 1603)
        result = _streaming_filter(
            signal, lambda x: pra.denoise.apply_spectral_sub(
                x, nfft=HOP * 2, db_reduc=0, lookback=12, beta=0, alpha=0.5
            ),
        )
        np.testing.assert_allclose(result, signal, atol=1e-12)

    def test_nlms_matches_original_settings(self):
        signal = np.random.default_rng(42).normal(0, 0.1, 4000)
        np.testing.assert_allclose(
            adaptive_nlms(signal), adaptive_line_enhancer(signal, 16000),
            atol=1e-12, rtol=1e-12,
        )

    def test_library_outputs_are_finite_and_preserve_length(self):
        signal = np.random.default_rng(17).normal(0, 0.03, 4001)
        for name, method in library_methods().items():
            with self.subTest(method=name):
                result = method(signal)
                self.assertEqual(result.shape, signal.shape)
                self.assertTrue(np.isfinite(result).all())

    def test_silence_is_preserved(self):
        signal = np.zeros(4000)
        for name, method in library_methods().items():
            with self.subTest(method=name):
                np.testing.assert_array_equal(method(signal), signal)

    def test_comparison_uses_paired_saved_rows(self):
        rows = [
            {"file": file, "method": method, **{metric: value for metric in METRICS}}
            for file, value in (("a.wav", 1.0), ("b.wav", 2.0))
            for method in METHODS
        ]
        original = pd.DataFrame(rows)
        library = original.copy()
        library.loc[:, list(METRICS)] += 0.5
        with tempfile.TemporaryDirectory() as directory:
            result = compare_with_original(library, original, Path(directory))
            self.assertTrue((Path(directory) / "comparison_with_original.csv").is_file())
            np.testing.assert_array_equal(result["n_files"], 2)
            np.testing.assert_allclose(result["pesq_wb_diff"], 0.5)
            with self.assertRaisesRegex(ValueError, "no matching"):
                compare_with_original(library, original.iloc[1:], Path(directory))

    def test_original_metrics_reject_missing_and_duplicate_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "result" / "experiments" / "full"
            for folder in ("filters", "additional_filters"):
                (base / folder).mkdir(parents=True)
            rows = [
                {"file": "a.wav", "method": method, **{metric: 1.0 for metric in METRICS}}
                for method in METHODS
            ]
            pd.DataFrame(rows[:3]).to_csv(base / "filters" / "metrics_per_file.csv", index=False)
            pd.DataFrame(rows[3:]).to_csv(base / "additional_filters" / "metrics_per_file.csv", index=False)
            with patch("analysis.imported_filters.ROOT", root):
                self.assertEqual(len(load_original_metrics([SimpleNamespace(name="a.wav")])), 5)
                with self.assertRaisesRegex(ValueError, "missing"):
                    load_original_metrics([SimpleNamespace(name="b.wav")])
                pd.DataFrame(rows).to_csv(base / "additional_filters" / "metrics_per_file.csv", index=False)
                with self.assertRaisesRegex(ValueError, "duplicate"):
                    load_original_metrics([SimpleNamespace(name="a.wav")])

    def test_partial_checkpoint_is_written_without_overwriting(self):
        pair = SimpleNamespace(name="a.wav", speaker="p1")
        signal = np.zeros(4000)
        metrics = {name: 1.0 for name in METRICS}
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            checkpoint = output_dir / "partial.csv"
            with patch("analysis.experiment_utils.ensure_dnsmos"), \
                    patch("analysis.experiment_utils.load_pair", return_value=(signal, signal)), \
                    patch("analysis.experiment_utils.evaluate_signal", return_value=metrics), \
                    patch("analysis.experiment_utils.plot_example"):
                evaluate_methods(
                    [pair], {"test": lambda x: x}, output_dir, "quick", "a.wav",
                    include_noisy=False, checkpoint_path=checkpoint,
                )
                rows = pd.read_csv(checkpoint)
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows.iloc[0]["method"], "test")
                with self.assertRaises(FileExistsError):
                    evaluate_methods(
                        [pair], {"test": lambda x: x}, output_dir, "quick", "a.wav",
                        include_noisy=False, checkpoint_path=checkpoint,
                    )


if __name__ == "__main__":
    unittest.main()
