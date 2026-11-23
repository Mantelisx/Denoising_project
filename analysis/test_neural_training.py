import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import torch
from matplotlib.figure import Figure
from torch import nn
from torch.utils.data import Dataset

from analysis.neural_models import train_models
from steps.neural_training import write_results


class ToyPairs(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        return torch.zeros(8), torch.zeros(8)


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))
        self.validation_calls = 0


def toy_loss(model, noisy, clean, device):
    predicted = model.weight.expand(len(noisy), 8, 8)
    if model.training:
        loss = model.weight.square()
    else:
        losses = [1.0, 0.99, 0.9895, 0.99]
        loss = model.weight * 0 + losses[model.validation_calls]
        model.validation_calls += 1
    return loss, predicted, torch.zeros_like(predicted)


class NeuralTrainingTests(unittest.TestCase):
    def test_loss_plots_share_scale_and_compare_models_with_different_epochs(self):
        rows = []
        for model, values in (("cnn", [(0.8, 0.7), (0.6, 0.5)]),
                              ("rnn", [(1.0, 0.9)]), ("gan", [(0.4, 0.3)])):
            for epoch, (train, validation) in enumerate(values, 1):
                rows.append({
                    "model": model, "epoch": epoch, "train_spectral_l1": train,
                    "validation_spectral_l1": validation, "best_epoch": epoch,
                    "best_validation_spectral_l1": validation,
                    "epochs_without_improvement": 0, "stop_reason": "",
                })
        plots = {}

        def capture(fig, path, **kwargs):
            ax = fig.axes[0]
            plots[Path(path).name] = {
                "ylim": ax.get_ylim(),
                "ylabel": ax.get_ylabel(),
                "lines": [(line.get_label(), list(line.get_xdata()), list(line.get_ydata()))
                          for line in ax.lines],
            }

        with tempfile.TemporaryDirectory() as directory, patch.object(Figure, "savefig", capture):
            write_results(Path(directory), rows)

        self.assertEqual(len(plots), 20)
        self.assertEqual(len({plot["ylim"] for plot in plots.values()}), 1)
        self.assertTrue(all(plot["ylabel"] == "Loss" for plot in plots.values()))
        self.assertEqual([line[0] for line in plots["cnn_loss.png"]["lines"]],
                         ["Training loss", "Validation loss"])
        self.assertEqual([line[0] for line in plots["cnn_training_loss.png"]["lines"]], ["Training loss"])
        self.assertEqual([line[0] for line in plots["cnn_validation_loss.png"]["lines"]], ["Validation loss"])
        self.assertEqual(plots["validation_loss_comparison.png"]["lines"], [
            ("cnn", [1, 2], [0.7, 0.5]), ("rnn", [1], [0.9]), ("gan", [1], [0.3]),
        ])

    def test_early_stopping_saves_and_restores_lowest_loss_not_last_epoch(self):
        training = [SimpleNamespace(name="p1_001.wav", speaker="p1")]
        validation = [SimpleNamespace(name="p2_001.wav", speaker="p2")]
        rows = []
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)

            def record(name, stats):
                rows.append({"model": name, **stats})
                write_results(output, rows)

            with patch("analysis.neural_models.SpeechPairs", ToyPairs), \
                    patch("analysis.neural_models.CNNMask", ToyModel), \
                    patch("analysis.neural_models.RNNMask", ToyModel), \
                    patch("analysis.neural_models.spectral_loss", toy_loss):
                models, _ = train_models(
                    training, validation, output, "quick", epochs=10,
                    patience=2, min_delta=0.005, epoch_callback=record,
                )
            table = pd.read_csv(output / "epochs.csv")
            summary = pd.read_csv(output / "summary.csv")
            self.assertEqual(len(table), 12)
            self.assertEqual(summary["epochs_completed"].tolist(), [4, 4, 4])
            self.assertEqual(summary["best_epoch"].tolist(), [3, 3, 3])
            self.assertEqual(summary["stop_reason"].tolist(), ["early_stopping"] * 3)
            for name, model in models.items():
                checkpoint = torch.load(output / f"{name}.pt", map_location="cpu", weights_only=True)
                self.assertEqual(checkpoint["epochs"], 3)
                self.assertTrue(torch.equal(model.weight.cpu(), checkpoint["model"]["weight"]))
                self.assertTrue((output / f"{name}_loss.pdf").is_file())
            self.assertIn("discriminator", torch.load(output / "gan.pt", weights_only=True))
            self.assertTrue((output / "summary.tex").is_file())

    def test_invalid_early_stopping_settings_are_rejected(self):
        training = [SimpleNamespace(name="a", speaker="p1")]
        validation = [SimpleNamespace(name="b", speaker="p2")]
        with tempfile.TemporaryDirectory() as directory:
            for kwargs in ({"patience": 0}, {"patience": 1, "min_delta": float("nan")}):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    train_models(training, validation, Path(directory), "quick", **kwargs)

    def test_exact_minimum_improvement_resets_patience(self):
        training = [SimpleNamespace(name="a", speaker="p1")]
        validation = [SimpleNamespace(name="b", speaker="p2")]
        rows = []

        def loss(model, noisy, clean, device):
            if model.training:
                return toy_loss(model, noisy, clean, device)
            values = [1.0, 0.875, 0.875]
            value = values[model.validation_calls]
            model.validation_calls += 1
            predicted = model.weight.expand(len(noisy), 8, 8)
            return model.weight * 0 + value, predicted, torch.zeros_like(predicted)

        with tempfile.TemporaryDirectory() as directory, \
                patch("analysis.neural_models.SpeechPairs", ToyPairs), \
                patch("analysis.neural_models.CNNMask", ToyModel), \
                patch("analysis.neural_models.RNNMask", ToyModel), \
                patch("analysis.neural_models.spectral_loss", loss):
            train_models(
                training, validation, Path(directory), "quick", epochs=3, patience=1,
                min_delta=0.125, epoch_callback=lambda name, stats: rows.append((name, stats)),
            )
        for name in ("cnn", "rnn", "gan"):
            self.assertEqual([stats["epoch"] for model, stats in rows if model == name], [1, 2, 3])
            self.assertEqual([stats["stop_reason"] for model, stats in rows if model == name][-1], "early_stopping")


if __name__ == "__main__":
    unittest.main()
