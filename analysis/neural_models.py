"""Small spectrogram-based speech enhancement baselines for the notebooks."""

import json
import math
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from analysis.experiment_utils import SAMPLE_RATE, load_pair


N_FFT = 512
HOP = 128
FREQUENCIES = N_FFT // 2 + 1


class SpeechPairs(Dataset):
    def __init__(self, pairs, seconds=2):
        self.pairs = pairs
        self.samples = int(seconds * SAMPLE_RATE)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        clean, noisy = load_pair(self.pairs[index])
        clean = clean[:self.samples]
        noisy = noisy[:self.samples]
        clean = np.pad(clean, (0, self.samples - len(clean)))
        noisy = np.pad(noisy, (0, self.samples - len(noisy)))
        return torch.from_numpy(noisy), torch.from_numpy(clean)


class CNNMask(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 1, 3, padding=1), nn.Sigmoid(),
        )

    def forward(self, magnitude):
        return self.layers(torch.log1p(magnitude).unsqueeze(1)).squeeze(1)


class RNNMask(nn.Module):
    def __init__(self):
        super().__init__()
        self.recurrent = nn.GRU(FREQUENCIES, 96, batch_first=True, bidirectional=True)
        self.output = nn.Sequential(nn.Linear(192, FREQUENCIES), nn.Sigmoid())

    def forward(self, magnitude):
        features = torch.log1p(magnitude).transpose(1, 2)
        hidden, _ = self.recurrent(features)
        return self.output(hidden).transpose(1, 2)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 8, 3, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 1),
        )

    def forward(self, magnitude):
        return self.layers(torch.log1p(magnitude).unsqueeze(1))


def spectrum(audio, device):
    window = torch.hann_window(N_FFT, device=device)
    return torch.stft(audio, N_FFT, hop_length=HOP, window=window, return_complex=True)


def spectral_loss(model, noisy, clean, device):
    noisy_magnitude = spectrum(noisy, device).abs()
    clean_magnitude = spectrum(clean, device).abs()
    predicted = model(noisy_magnitude) * noisy_magnitude
    return nn.functional.l1_loss(predicted, clean_magnitude), predicted, clean_magnitude


def train_models(training, validation, output_dir, mode, epochs=None, seed=42, *,
                 patience=None, min_delta=0.0, epoch_callback=None):
    if mode not in {"quick", "full"}:
        raise ValueError("Mode must be 'quick' or 'full'")
    if not training or not validation:
        raise ValueError("Training and validation sets must not be empty")
    if {p.speaker for p in training} & {p.speaker for p in validation}:
        raise ValueError("Training and validation speakers overlap")
    if epochs is None:
        epochs = 1 if mode == "quick" else 5
    if epochs < 1:
        raise ValueError("At least one epoch is required")
    if patience is not None and (isinstance(patience, bool) or not isinstance(patience, int) or patience < 1):
        raise ValueError("patience must be a positive integer or None")
    if not math.isfinite(min_delta) or min_delta < 0:
        raise ValueError("min_delta must be finite and non-negative")
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(min(12, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}. Train files: {len(training)}. Validation files: {len(validation)}.", flush=True)
    train_loader = DataLoader(SpeechPairs(training), batch_size=2, shuffle=True, num_workers=0)
    val_loader = DataLoader(SpeechPairs(validation), batch_size=2, shuffle=False, num_workers=0)
    output_dir.mkdir(parents=True, exist_ok=True)
    models = {}
    histories = {}
    for name in tqdm(("cnn", "rnn", "gan"), desc="Models", position=0, leave=True):
        model = RNNMask() if name == "rnn" else CNNMask()
        model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        discriminator = Discriminator().to(device) if name == "gan" else None
        d_optimizer = torch.optim.Adam(discriminator.parameters(), lr=0.001) if discriminator else None
        history = []
        best_loss = float("inf")
        best_epoch = 0
        patience_reference = float("inf")
        stale_epochs = 0
        checkpoint_path = output_dir / f"{name}.pt"
        pbar = tqdm(range(epochs), desc=f"{name:6s}", position=1, leave=True)
        for epoch in pbar:
            epoch_start = time.perf_counter()
            model.train()
            train_losses = []
            train_spectral_losses = []
            discriminator_losses = []
            for noisy, clean in train_loader:
                noisy, clean = noisy.to(device), clean.to(device)
                reconstruction, predicted, target = spectral_loss(model, noisy, clean, device)
                train_spectral_losses.append((float(reconstruction.detach().cpu()), len(noisy)))
                if discriminator is not None and d_optimizer is not None:
                    d_optimizer.zero_grad()
                    real_logits = discriminator(target.detach())
                    fake_logits = discriminator(predicted.detach())
                    d_loss = (
                        nn.functional.binary_cross_entropy_with_logits(real_logits, torch.ones_like(real_logits))
                        + nn.functional.binary_cross_entropy_with_logits(fake_logits, torch.zeros_like(fake_logits))
                    ) / 2
                    d_loss.backward()
                    d_optimizer.step()
                    discriminator_losses.append((float(d_loss.detach().cpu()), len(noisy)))
                    fake_logits = discriminator(predicted)
                    reconstruction = reconstruction + 0.02 * nn.functional.binary_cross_entropy_with_logits(
                        fake_logits, torch.ones_like(fake_logits)
                    )
                optimizer.zero_grad()
                reconstruction.backward()
                optimizer.step()
                train_losses.append((float(reconstruction.detach().cpu()), len(noisy)))
            model.eval()
            val_losses = []
            with torch.no_grad():
                for noisy, clean in val_loader:
                    loss, _, _ = spectral_loss(model, noisy.to(device), clean.to(device), device)
                    val_losses.append((float(loss.cpu()), len(noisy)))
            def mean_loss(values):
                return sum(value * count for value, count in values) / sum(count for _, count in values)

            epoch_stats = {
                "epoch": epoch + 1,
                "train_loss": mean_loss(train_losses) if patience is not None else float(np.mean([v for v, _ in train_losses])),
                "validation_spectral_l1": mean_loss(val_losses) if patience is not None else float(np.mean([v for v, _ in val_losses])),
            }
            if not all(math.isfinite(value) for value in epoch_stats.values()):
                raise ValueError(f"{name} epoch {epoch + 1} produced non-finite loss")
            if patience is not None:
                if not all(math.isfinite(value) for value, _ in train_spectral_losses + discriminator_losses):
                    raise ValueError(f"{name} epoch {epoch + 1} produced non-finite loss")
                val_loss = epoch_stats["validation_spectral_l1"]
                if val_loss < best_loss:
                    best_loss = val_loss
                    best_epoch = epoch + 1
                    checkpoint = {
                        "model": model.state_dict(), "mode": mode, "epochs": best_epoch, "seed": seed,
                        "training_files": [p.name for p in training],
                        "validation_files": [p.name for p in validation],
                        "sample_rate_hz": SAMPLE_RATE, "n_fft": N_FFT, "hop": HOP,
                        "best_validation_spectral_l1": best_loss,
                    }
                    if discriminator is not None:
                        checkpoint["discriminator"] = discriminator.state_dict()
                    torch.save(checkpoint, checkpoint_path)
                if val_loss < patience_reference and val_loss <= patience_reference - min_delta:
                    patience_reference = val_loss
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                stop_reason = ""
                if stale_epochs >= patience:
                    stop_reason = "early_stopping"
                elif epoch + 1 == epochs:
                    stop_reason = "max_epochs"
                epoch_stats.update({
                    "train_spectral_l1": mean_loss(train_spectral_losses),
                    "discriminator_loss": mean_loss(discriminator_losses) if discriminator_losses else None,
                    "seconds": time.perf_counter() - epoch_start,
                    "best_epoch": best_epoch,
                    "best_validation_spectral_l1": best_loss,
                    "epochs_without_improvement": stale_epochs,
                    "stop_reason": stop_reason,
                })
            history.append(epoch_stats)
            pbar.set_postfix({
                "train": f"{epoch_stats['train_loss']:.4f}",
                "val": f"{epoch_stats['validation_spectral_l1']:.4f}",
                "best": f"{best_loss:.4f}",
                "no_imp": stale_epochs,
            })
            print(f"\n{name} epoch {epoch + 1}/{epochs}: train={epoch_stats['train_loss']:.6f} | val={epoch_stats['validation_spectral_l1']:.6f} | best={best_loss:.6f} | patience={stale_epochs}/{patience if patience else 'inf'}", flush=True)
            if epoch_callback is not None:
                epoch_callback(name, epoch_stats.copy())
            if patience is not None and stop_reason:
                pbar.close()
                break
        pbar.close()
        if patience is None:
            torch.save({
                "model": model.state_dict(), "mode": mode, "epochs": epochs, "seed": seed,
                "training_files": [p.name for p in training],
                "validation_files": [p.name for p in validation],
                "sample_rate_hz": SAMPLE_RATE, "n_fft": N_FFT, "hop": HOP,
            }, checkpoint_path)
        else:
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
            model.load_state_dict(checkpoint["model"])
        model.eval()
        models[name] = model
        histories[name] = history
    (output_dir / "training_history.json").write_text(json.dumps(histories, indent=2), encoding="utf-8")
    return models, device


def enhance(model, noisy, device):
    waveform = torch.as_tensor(noisy, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        noisy_stft = spectrum(waveform, device)
        mask = model(noisy_stft.abs())
        window = torch.hann_window(N_FFT, device=device)
        enhanced = torch.istft(noisy_stft * mask, N_FFT, hop_length=HOP,
                               window=window, length=len(noisy))
    return enhanced.squeeze(0).cpu().numpy()
