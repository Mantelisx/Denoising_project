"""Focused tests for the RNN + simple comb filter."""
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import torch

import hybrid_model
from hybrid_model import comb_postfilter
from utils import SR


class HybridCombTests(unittest.TestCase):
    def test_zero_contribution_preserves_a_batch_and_length(self):
        generator = torch.Generator().manual_seed(7)
        wave = torch.randn((2, 1703), generator=generator, dtype=torch.float64) * 0.1
        filtered = comb_postfilter(wave, contribution=0.0)
        self.assertEqual(filtered.shape, wave.shape)
        torch.testing.assert_close(filtered, wave, rtol=1e-6, atol=1e-7)

    def test_unvoiced_noise_and_short_silence_pass_through(self):
        generator = torch.Generator().manual_seed(2)
        noise = torch.randn((1, SR), generator=generator) * 0.1
        torch.testing.assert_close(comb_postfilter(noise), noise, rtol=1e-6, atol=1e-7)
        silence = torch.zeros((1, 1))
        torch.testing.assert_close(comb_postfilter(silence), silence)

    def test_periodic_speech_with_noise_is_filtered(self):
        generator = torch.Generator().manual_seed(4)
        time = torch.arange(SR, dtype=torch.float32) / SR
        speech = 0.3 * torch.sin(2 * torch.pi * 160 * time)
        wave = speech + 0.06 * torch.randn(SR, generator=generator)
        filtered = comb_postfilter(wave[None])[0]
        interior = slice(512, -512)
        before = (wave[interior] - speech[interior]).square().mean()
        after = (filtered[interior] - speech[interior]).square().mean()
        self.assertLess(after.item(), before.item())

    def test_rejects_invalid_audio_and_settings(self):
        valid = torch.zeros((1, 512))
        for wave in (torch.zeros(512), torch.zeros((1, 0)), torch.tensor([[float("nan")]])):
            with self.subTest(wave=wave.shape):
                with self.assertRaises(ValueError):
                    comb_postfilter(wave)
        for settings in ({"threshold": -0.1}, {"contribution": 1.1},
                         {"n_fft": 128}, {"hop": 300}):
            with self.subTest(settings=settings):
                with self.assertRaises(ValueError):
                    comb_postfilter(valid, **settings)


class HybridEvaluationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run_dir = self.root / "seed4"
        self.run_dir.mkdir()
        (self.run_dir / "config.json").write_text(
            json.dumps({"model": "rnn_2d", "n_fft": 512, "hop": 128}), encoding="utf-8"
        )
        self.names = ["a.wav", "b.wav", "c.wav"]
        wave = torch.zeros(512)
        cache = Mock()
        cache.get_by_name.return_value = (wave, wave)

        def enhancer(_cache, names):
            return [wave.numpy() for _ in names], 0.0

        def mock(target, name, **kwargs):
            patcher = patch.object(target, name, **kwargs)
            result = patcher.start()
            self.addCleanup(patcher.stop)
            return result

        mock(hybrid_model, "ROOT", new=self.root)
        mock(hybrid_model, "load_splits", return_value={"test": self.names})
        mock(hybrid_model, "Cache", return_value=cache)
        self.init_worker = mock(hybrid_model.evaluate, "_init_worker")
        mock(hybrid_model.evaluate, "neural_enhancer", return_value=(enhancer, 123, 50))
        self.score = mock(hybrid_model.evaluate, "score_file", side_effect=self._score)

    def _score(self, item):
        name, clean, noisy, estimate = item
        self.assertEqual(clean.shape, estimate.shape)
        self.assertEqual(noisy.shape, estimate.shape)
        value = float(self.names.index(name) + 1)
        return {"file": name, "input_snr_db": value,
                **{metric: value for metric in hybrid_model.evaluate.METRICS}}

    def _run(self, *args):
        argv = ["hybrid_model.py", "--run_dir", str(self.run_dir), "--device", "cpu", *args]
        with patch("sys.argv", argv), redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            hybrid_model.main()

    def test_full_and_subset_outputs(self):
        for args, folder, count in (((), "model", 3), (("--max_files", "2"), "model_first2", 2)):
            with self.subTest(folder=folder):
                self._run(*args)
                out = self.root / "runs" / "hybrid" / folder
                rows = pd.read_csv(out / "per_file_metrics.csv")
                summary = pd.read_csv(out / "summary.csv").iloc[0]
                settings = json.loads((out / "hybrid_config.json").read_text(encoding="utf-8"))
                self.assertEqual(rows["file"].tolist(), self.names[:count])
                self.assertEqual(summary["n_files"], count)
                for metric in hybrid_model.evaluate.METRICS:
                    self.assertAlmostEqual(summary[metric], (count + 1) / 2)
                self.assertEqual(settings["test_files"], count)
                self.assertEqual(settings["threshold"], 0.7)
                self.assertEqual(settings["contribution"], 0.05)
                self.assertTrue((out / "EVAL_DONE").is_file())

    def test_existing_results_are_not_overwritten(self):
        self._run("--max_files", "1")
        result = self.root / "runs" / "hybrid" / "model_first1" / "per_file_metrics.csv"
        original = result.read_bytes()
        with self.assertRaises(SystemExit) as error:
            self._run("--max_files", "1")
        self.assertEqual(error.exception.code, 2)
        self.assertEqual(result.read_bytes(), original)
        self.init_worker.assert_called_once()

    def test_nonfinite_metric_stops_without_saving_results(self):
        self.score.side_effect = lambda item: {**self._score(item), "pesq": float("nan")}
        with self.assertRaisesRegex(ValueError, r"a\.wav: non-finite metric\(s\): pesq"):
            self._run("--max_files", "1")
        self.assertFalse((self.root / "runs" / "hybrid" / "model_first1").exists())


if __name__ == "__main__":
    unittest.main()
