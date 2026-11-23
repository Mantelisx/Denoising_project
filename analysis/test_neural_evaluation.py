import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from analysis.experiment_utils import SAMPLE_RATE
from analysis.individual_tests import load_neural_method
from analysis.neural_models import CNNMask, HOP, N_FFT


class NeuralEvaluationTests(unittest.TestCase):
    def test_explicit_cnn_checkpoint_and_speaker_disjointness(self):
        checkpoint = {
            "model": CNNMask().state_dict(),
            "mode": "full", "sample_rate_hz": SAMPLE_RATE, "n_fft": N_FFT, "hop": HOP,
            "training_files": ["p1_001.wav"], "validation_files": ["p2_001.wav"],
            "epochs": 3,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cnn.pt"
            torch.save(checkpoint, path)
            with patch("torch.cuda.is_available", return_value=False):
                method, metadata = load_neural_method(
                    "cnn", "full", [SimpleNamespace(speaker="p3")], checkpoint_path=path,
                )
                self.assertTrue(callable(method))
                self.assertEqual(metadata["checkpoint"], str(path))
                self.assertEqual(metadata["epochs"], 3)
                with self.assertRaisesRegex(ValueError, "overlap"):
                    load_neural_method(
                        "cnn", "full", [SimpleNamespace(speaker="p2")], checkpoint_path=path,
                    )
                with self.assertRaisesRegex(ValueError, "configuration"):
                    load_neural_method(
                        "cnn", "quick", [SimpleNamespace(speaker="p3")], checkpoint_path=path,
                    )


if __name__ == "__main__":
    unittest.main()
