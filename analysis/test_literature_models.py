import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn

from analysis.experiment_utils import SAMPLE_RATE
from analysis.literature_models import enhance
from analysis.park_models import ParkCNN, ParkRNN, loss as park_loss
from steps.literature_evaluation import compare_baseline, load_method, main, write_report_table


class Identity(nn.Module):
    def forward(self, value):
        return value


class LiteratureModelTests(unittest.TestCase):
    def test_park_models_train_and_reconstruct_short_audio(self):
        torch.manual_seed(4)
        noisy = torch.randn(1, 512) * 0.1
        clean = noisy * 0.8
        for name, cls in (("park_cnn", ParkCNN), ("park_rnn", ParkRNN)):
            with self.subTest(model=name):
                model = cls()
                objective = park_loss(model, noisy, clean)
                self.assertTrue(torch.isfinite(objective))
                objective.backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in model.parameters()))
                model.eval()
                for length in (32, 513):
                    result = enhance(name, model, np.ones(length, dtype=np.float32) * .1,
                                     torch.device("cpu"))
                    self.assertEqual(result.shape, (length,))
                    self.assertTrue(np.isfinite(result).all())

    def test_waveform_inference_handles_short_and_uneven_lengths(self):
        for name in ("cnn", "gan"):
            for length in (127, 17001):
                noisy = np.random.default_rng(42).uniform(-0.2, 0.2, length).astype(np.float32)
                result = enhance(name, Identity(), noisy, torch.device("cpu"))
                self.assertEqual(result.shape, noisy.shape)
                np.testing.assert_allclose(result, noisy, atol=1e-6)

    def test_checkpoint_rejects_test_speaker_overlap(self):
        checkpoint = {
            "architecture": "cnn", "sample_rate_hz": SAMPLE_RATE,
            "training_files": ["p1_001.wav"], "validation_files": ["p2_001.wav"],
            "model": {}, "mode": "full", "best_epoch": 1,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "overlap"):
                load_method(path, [SimpleNamespace(speaker="p2")])
            with patch.dict("steps.literature_evaluation.MODELS", {"cnn": Identity}):
                name, _, method = load_method(path, [SimpleNamespace(speaker="p3")])
                self.assertEqual(name, "cnn")
                self.assertTrue(callable(method))

    def test_comparison_rejects_missing_or_duplicate_recordings(self):
        metrics = dict(snr_db=1, pesq_wb=2, stoi=.8, dnsmos_ovrl=2,
                       dnsmos_sig=2, dnsmos_bak=2, dnsmos_p808=2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "baseline.csv"
            rows = [dict(file="a.wav", speaker="p1", method=name, **metrics)
                    for name in ("noisy", "cnn", "rnn", "gan")]
            pd.DataFrame(rows).to_csv(path, index=False)
            current = pd.DataFrame([dict(file="a.wav", speaker="p1",
                                         method="literature_cnn", **metrics)])
            compare_baseline(current, path, Path(directory))
            summary = pd.read_csv(Path(directory) / "comparison_summary.csv")
            self.assertEqual(set(summary["method"]), {"noisy", "cnn", "rnn", "gan", "literature_cnn"})
            pd.DataFrame(rows + [rows[1]]).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "do not match"):
                compare_baseline(current, path, Path(directory))

    def test_report_table_contains_noisy_and_model_metrics(self):
        metrics = dict(snr_db=1.23456, pesq_wb=2.34567, stoi=.8,
                       dnsmos_ovrl=2, dnsmos_sig=3, dnsmos_bak=4, dnsmos_p808=2)
        summary = pd.DataFrame([
            dict(method="noisy", n_files=824, **metrics),
            dict(method="literature_gan", n_files=824, **metrics),
        ])
        with tempfile.TemporaryDirectory() as directory:
            path = write_report_table(summary, "gan", Path(directory))
            text = path.read_text(encoding="utf-8")
            self.assertEqual(path.name, "literature_gan_evaluation.tex")
            for value in ("Noisy", "GAN", "824", "1.235", "2.346", "P.808"):
                self.assertIn(value, text)
            self.assertNotIn("literature\\_gan", text)
            with self.assertRaisesRegex(ValueError, "No report table"):
                write_report_table(summary, "park_cnn", Path(directory))

    def test_report_table_rejects_limited_evaluation(self):
        with patch("sys.argv", [
            "literature_evaluation.py", "--checkpoint", "model.pt",
            "--limit", "1", "--report-table",
        ]):
            with self.assertRaises(SystemExit) as error:
                main()
            self.assertEqual(error.exception.code, 2)

    def test_completed_evaluation_publishes_report_table(self):
        metrics = dict(snr_db=1, pesq_wb=2, stoi=.8, dnsmos_ovrl=2,
                       dnsmos_sig=2, dnsmos_bak=2, dnsmos_p808=2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report_dir = root / "report" / "5_results"
            report_dir.mkdir(parents=True)
            checkpoint = root / "model.pt"
            checkpoint.write_bytes(b"checkpoint")
            pair = SimpleNamespace(name="p3_001.wav", speaker="p3")

            def evaluate(pairs, methods, output, mode, **kwargs):
                (output / "run.json").write_text("{}", encoding="utf-8")
                summary = pd.DataFrame([
                    dict(method="noisy", n_files=1, **metrics),
                    dict(method="literature_cnn", n_files=1, **metrics),
                ])
                return pd.DataFrame(), summary

            with patch("sys.argv", ["literature_evaluation.py", "--checkpoint",
                                    str(checkpoint), "--report-table"]), \
                 patch("steps.literature_evaluation.ROOT", root), \
                 patch("steps.literature_evaluation.experiment_splits",
                       return_value=([], [], [pair])), \
                 patch("steps.literature_evaluation.load_method",
                       return_value=("cnn", {"mode": "full", "best_epoch": 1}, lambda x: x)), \
                 patch("steps.literature_evaluation.evaluate_methods", side_effect=evaluate):
                main()
            self.assertIn("CNN", (report_dir / "literature_cnn_evaluation.tex").read_text(
                encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
