"""Adaptations of Park and Lee's spectral R-CED and ReLU RNN."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


N_FFT = 256
HOP = 64
CONTEXT = 8
FREQUENCIES = N_FFT // 2 + 1


class ParkCNN(nn.Module):
    def __init__(self):
        super().__init__()
        channels = [8, 10, 12, 14, 15, 19, 21, 23, 25, 23, 21, 19, 15, 14, 12, 10]
        widths = [11, 7, 5, 5, 5, 5, 7, 11, 7, 5, 5, 5, 5, 7, 11]
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Conv1d(a, b, width, padding=width // 2),
                          nn.ReLU(), nn.BatchNorm1d(b))
            for a, b, width in zip(channels, channels[1:], widths)
        )
        self.output = nn.Conv1d(10, 1, 129, padding=64)

    def forward(self, features):
        frames = F.pad(features, (CONTEXT - 1, 0)).unfold(2, CONTEXT, 1)
        frames = frames.permute(0, 2, 3, 1).reshape(-1, CONTEXT, FREQUENCIES)
        def predict(x):
            for layer in self.layers:
                x = layer(x)
            return self.output(x).squeeze(1)
        x = predict(frames) if self.training else torch.cat(
            [predict(chunk) for chunk in frames.split(64)], dim=0
        )
        return x.reshape(features.shape[0], features.shape[2], FREQUENCIES).transpose(1, 2)


class ParkRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.recurrent = nn.RNN(FREQUENCIES, 256, num_layers=3,
                                nonlinearity="relu", batch_first=True)
        self.output = nn.Linear(256, FREQUENCIES)

    def forward(self, features):
        encoded, _ = self.recurrent(features.transpose(1, 2))
        return self.output(encoded).transpose(1, 2)


def spectral_features(noisy):
    window = torch.hamming_window(N_FFT, device=noisy.device)
    spec = torch.stft(noisy, N_FFT, hop_length=HOP, window=window, return_complex=True)
    magnitude = spec.abs()
    mean = magnitude.mean(dim=(1, 2), keepdim=True)
    std = magnitude.std(dim=(1, 2), keepdim=True, unbiased=False).clamp_min(1e-8)
    return spec, (magnitude - mean) / std, mean, std


def loss(model, noisy, clean):
    noisy_spec, features, mean, std = spectral_features(noisy)
    clean_spec = torch.stft(clean, N_FFT, hop_length=HOP,
                            window=torch.hamming_window(N_FFT, device=clean.device),
                            return_complex=True)
    target = (clean_spec * noisy_spec.conj()).real / noisy_spec.abs().clamp_min(1e-8)
    return F.mse_loss(model(features), (target - mean) / std)


def enhance(model, noisy, device):
    waveform = torch.as_tensor(noisy, dtype=torch.float32, device=device)
    if waveform.ndim != 1 or waveform.numel() == 0:
        raise ValueError("Expected a non-empty mono recording")
    length = waveform.numel()
    waveform = F.pad(waveform, (0, max(0, N_FFT // 2 + 1 - length)))
    with torch.no_grad():
        spec, features, mean, std = spectral_features(waveform.unsqueeze(0))
        predicted = model(features) * std + mean
        estimated = predicted * spec / spec.abs().clamp_min(1e-8)
        audio = torch.istft(estimated, N_FFT, hop_length=HOP,
                            window=torch.hamming_window(N_FFT, device=device),
                            length=waveform.numel())
    return np.asarray(audio.squeeze(0).cpu().numpy()[:length], dtype=np.float32)
