"""Speech-enhancement architectures adapted from published models."""

import numpy as np
import torch
from scipy.signal import lfilter
from torch import nn
from torch.nn import functional as F

from analysis.neural_models import FREQUENCIES, HOP, N_FFT, spectrum
from analysis import park_models


class LiteratureCNN(nn.Module):
    """Waveform encoder-decoder based on Pandey and Wang (2019)."""

    def __init__(self):
        super().__init__()
        channels = [64, 64, 64, 128, 128, 128, 256, 256, 256]
        self.input = nn.Sequential(nn.Conv1d(1, 64, 11, padding=5), nn.PReLU())
        self.encoder = nn.ModuleList()
        for index, (a, b) in enumerate(zip(channels, channels[1:]), start=1):
            layers = [nn.Conv1d(a, b, 11, stride=2, padding=5), nn.PReLU()]
            if (index + 1) % 3 == 0:
                layers.append(nn.Dropout(0.2))
            self.encoder.append(nn.Sequential(*layers))
        self.decoder = nn.ModuleList()
        incoming = channels[-1]
        for output in reversed(channels[:-1]):
            self.decoder.append(nn.Sequential(
                nn.ConvTranspose1d(incoming, output, 11, stride=2, padding=5, output_padding=1),
                nn.PReLU(),
            ))
            incoming = output * 2
        self.output = nn.Sequential(nn.Conv1d(incoming, 1, 11, padding=5), nn.Tanh())

    def forward(self, audio):
        x = self.input(audio.unsqueeze(1))
        skips = [x]
        for layer in self.encoder:
            x = layer(x)
            skips.append(x)
        for layer, skip in zip(self.decoder, reversed(skips[:-1])):
            x = torch.cat((layer(x), skip), dim=1)
        return self.output(x).squeeze(1)


class LiteratureRNN(nn.Module):
    """Four-layer LSTM ratio-mask estimator based on Chen and Wang (2017)."""

    def __init__(self):
        super().__init__()
        self.recurrent = nn.LSTM(FREQUENCIES, 1024, num_layers=4, batch_first=True)
        self.output = nn.Linear(1024, FREQUENCIES)
        for name, parameter in self.recurrent.named_parameters():
            if "bias_ih" in name:
                with torch.no_grad():
                    parameter[1024:2048].fill_(1)

    def forward(self, magnitude):
        encoded, _ = self.recurrent(torch.log1p(magnitude).transpose(1, 2))
        return torch.sigmoid(self.output(encoded)).transpose(1, 2)


class LiteratureGAN(nn.Module):
    """Waveform skip-connected generator based on Pascual et al. (2017)."""

    def __init__(self):
        super().__init__()
        channels = [1, 16, 32, 32, 64, 64, 128, 128, 256, 256, 512, 1024]
        self.encoder = nn.ModuleList(
            nn.Sequential(nn.Conv1d(a, b, 31, stride=2, padding=15), nn.PReLU())
            for a, b in zip(channels, channels[1:])
        )
        self.decoder = nn.ModuleList()
        incoming = 2048
        for output in reversed(channels[1:-1]):
            self.decoder.append(nn.Sequential(
                nn.ConvTranspose1d(incoming, output, 31, stride=2, padding=15, output_padding=1),
                nn.PReLU(),
            ))
            incoming = output * 2
        self.output = nn.Sequential(
            nn.ConvTranspose1d(incoming, 1, 31, stride=2, padding=15, output_padding=1),
            nn.Tanh(),
        )

    def forward(self, audio, *, random_latent=False):
        x = audio.unsqueeze(1)
        skips = []
        for layer in self.encoder:
            x = layer(x)
            skips.append(x)
        latent = torch.randn_like(x) if random_latent else torch.zeros_like(x)
        x = torch.cat((x, latent), dim=1)
        for layer, skip in zip(self.decoder, reversed(skips[:-1])):
            x = torch.cat((layer(x), skip), dim=1)
        return self.output(x).squeeze(1)


class LiteratureDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        channels = [2, 16, 32, 32, 64, 64, 128, 128, 256, 256, 512, 1024]
        layers = []
        for a, b in zip(channels, channels[1:]):
            layers.extend((nn.Conv1d(a, b, 31, stride=2, padding=15), nn.LeakyReLU(0.3)))
        self.encoder = nn.Sequential(*layers)
        self.output = nn.Sequential(nn.Conv1d(1024, 1, 1), nn.Flatten(), nn.Linear(8, 1))

    def forward(self, noisy, audio):
        return self.output(self.encoder(torch.stack((noisy, audio), dim=1)))


MODELS = {"cnn": LiteratureCNN, "rnn": LiteratureRNN, "gan": LiteratureGAN,
          "park_cnn": park_models.ParkCNN, "park_rnn": park_models.ParkRNN}
CHUNK_SAMPLES = {"cnn": 2048, "rnn": 32000, "gan": 16384,
                 "park_cnn": 32000, "park_rnn": 32000}


def preemphasis(audio):
    return torch.cat((audio[..., :1], audio[..., 1:] - 0.95 * audio[..., :-1]), dim=-1)


def loss_for_model(name, model, noisy, clean, *, training=False):
    if name in {"park_cnn", "park_rnn"}:
        return park_models.loss(model, noisy, clean), None
    if name == "rnn":
        noisy_spec = spectrum(noisy, noisy.device)
        clean_spec = spectrum(clean, clean.device)
        noise_power = (noisy_spec - clean_spec).abs().square()
        clean_power = clean_spec.abs().square()
        target = torch.sqrt(clean_power / (clean_power + noise_power + 1e-8))
        mask = model(noisy_spec.abs())
        return F.mse_loss(mask, target), None
    if name == "gan":
        noisy, clean = preemphasis(noisy), preemphasis(clean)
        predicted = model(noisy, random_latent=training)
        return F.l1_loss(predicted, clean), (noisy, predicted, clean)
    predicted = model(noisy)
    window = torch.hamming_window(N_FFT, device=noisy.device)
    def features(x):
        spec = torch.stft(x, N_FFT, HOP, window=window, center=False, return_complex=True)
        return spec.real.abs() + spec.imag.abs()
    return F.l1_loss(features(predicted), features(clean)), None


def enhance(name, model, noisy, device):
    if name in {"park_cnn", "park_rnn"}:
        return park_models.enhance(model, noisy, device)
    audio = torch.as_tensor(noisy, dtype=torch.float32, device=device)
    if audio.ndim != 1 or audio.numel() == 0:
        raise ValueError("Expected a non-empty mono recording")
    with torch.no_grad():
        if name == "rnn":
            spec = spectrum(audio.unsqueeze(0), device)
            mask = model(spec.abs())
            result = torch.istft(spec * mask, N_FFT, hop_length=HOP,
                                 window=torch.hann_window(N_FFT, device=device),
                                 length=audio.numel())
            return result.squeeze(0).cpu().numpy()
        if name == "gan":
            audio = preemphasis(audio)
        chunk = CHUNK_SAMPLES[name]
        hop = 256 if name == "cnn" else chunk
        length = audio.numel()
        padded = F.pad(audio, (0, max(0, chunk - length)))
        starts = list(range(0, max(1, length - chunk + 1), hop))
        if starts[-1] + chunk < length:
            starts.append(length - chunk)
        output = torch.zeros_like(padded)
        counts = torch.zeros_like(padded)
        for start in starts:
            prediction = model(padded[start:start + chunk].unsqueeze(0)).squeeze(0)
            output[start:start + chunk] += prediction
            counts[start:start + chunk] += 1
        result = (output / counts).cpu().numpy()[:length]
        if name == "gan":
            result = lfilter([1.0], [1.0, -0.95], result).astype(np.float32)
        return result
