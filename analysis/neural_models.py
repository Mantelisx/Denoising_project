"""Small spectrogram-based speech enhancement baselines for the notebooks."""

import json
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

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


def train_models(training, validation, output_dir, mode, epochs=None, seed=42):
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
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}. Train files: {len(training)}. Validation files: {len(validation)}.")
    train_loader = DataLoader(SpeechPairs(training), batch_size=2, shuffle=True, num_workers=0)
    val_loader = DataLoader(SpeechPairs(validation), batch_size=2, shuffle=False, num_workers=0)
    output_dir.mkdir(parents=True, exist_ok=True)
    models = {}
    histories = {}
    for name in ("cnn_2d", "rnn", "gan"):
        model = RNNMask() if name == "rnn" else CNNMask()
        model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        discriminator = Discriminator().to(device) if name == "gan" else None
        d_optimizer = torch.optim.Adam(discriminator.parameters(), lr=0.001) if discriminator else None
        history = []
        for epoch in range(epochs):
            model.train()
            train_losses = []
            for noisy, clean in train_loader:
                noisy, clean = noisy.to(device), clean.to(device)
                reconstruction, predicted, target = spectral_loss(model, noisy, clean, device)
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
                    fake_logits = discriminator(predicted)
                    reconstruction = reconstruction + 0.02 * nn.functional.binary_cross_entropy_with_logits(
                        fake_logits, torch.ones_like(fake_logits)
                    )
                optimizer.zero_grad()
                reconstruction.backward()
                optimizer.step()
                train_losses.append(float(reconstruction.detach().cpu()))
            model.eval()
            val_losses = []
            with torch.no_grad():
                for noisy, clean in val_loader:
                    loss, _, _ = spectral_loss(model, noisy.to(device), clean.to(device), device)
                    val_losses.append(float(loss.cpu()))
            epoch_stats = {
                "epoch": epoch + 1,
                "train_loss": float(np.mean(train_losses)),
                "validation_spectral_l1": float(np.mean(val_losses)),
            }
            history.append(epoch_stats)
            print(f"{name} epoch {epoch + 1}/{epochs}: {epoch_stats}")
        torch.save({
            "model": model.state_dict(), "mode": mode, "epochs": epochs, "seed": seed,
            "training_files": [p.name for p in training],
            "validation_files": [p.name for p in validation],
            "sample_rate_hz": SAMPLE_RATE, "n_fft": N_FFT, "hop": HOP,
        }, output_dir / f"{name}.pt")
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
