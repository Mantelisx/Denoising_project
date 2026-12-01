"""The networks. Each one takes a compressed magnitude spectrogram and returns a mask between 0 and 1.

CNN, UNet and the GAN generator: input and output shape (batch, 1, 257 frequencies, time frames).
RNN:                             the same shape, internally it works frame by frame.
RNN2D:                           the same shape, LSTMs run along time and along frequency.
Helper functions (STFT, loss, enhance, ...) are all in utils.py.
"""
import torch
from torch import nn


class CNN(nn.Module):
    """Four 3x3 convolutions that look further and further around each time-frequency point, then a 1-channel mask."""

    def __init__(self, channels=128):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=2, dilation=2), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=4, dilation=4), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=8, dilation=8), nn.ReLU(),
            nn.Conv2d(channels, 1, 3, padding=1), nn.Sigmoid(),
        )

    def forward(self, x):
        return self.layers(x)


def two_convs(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1), nn.ReLU(),
    )


class UNet(nn.Module):
    """Spectrogram as an image: go down twice (half size each time), come back up, reuse the early features (skips)."""

    def __init__(self, c=32):
        super().__init__()
        self.down1 = two_convs(1, c)
        self.down2 = two_convs(c, 2 * c)
        self.middle = two_convs(2 * c, 4 * c)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, stride=2)
        self.up_block2 = two_convs(4 * c, 2 * c)
        self.up1 = nn.ConvTranspose2d(2 * c, c, 2, stride=2)
        self.up_block1 = two_convs(2 * c, c)
        self.out = nn.Sequential(nn.Conv2d(c, 1, 1), nn.Sigmoid())

    def forward(self, x):
        freqs, frames = x.shape[-2:]
        x = nn.functional.pad(x, (0, -frames % 4, 0, -freqs % 4))  # size must divide by 4
        d1 = self.down1(x)
        d2 = self.down2(self.pool(d1))
        m = self.middle(self.pool(d2))
        u2 = self.up_block2(torch.cat([self.up2(m), d2], dim=1))
        u1 = self.up_block1(torch.cat([self.up1(u2), d1], dim=1))
        return self.out(u1)[..., :freqs, :frames]


class RNN(nn.Module):
    """Every time frame is a vector of 257 numbers: Linear -> 2-layer GRU -> Linear -> mask for that frame."""

    def __init__(self, n_bins=257, hidden=208):
        super().__init__()
        self.before = nn.Linear(n_bins, hidden)
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True)
        self.after = nn.Sequential(nn.Linear(hidden, n_bins), nn.Sigmoid())

    def forward(self, x):
        frames = x.squeeze(1).transpose(1, 2)           # (batch, time, 257)
        h = self.before(frames)
        with torch.autocast("cuda", enabled=False):     # the GRU is much faster in float32 than bf16
            h, _ = self.gru(h.float())
        return self.after(h).transpose(1, 2).unsqueeze(1)


class RNNv2(nn.Module):
    """Same as RNN, but the recurrent part is a 2-layer LSTM instead of a GRU."""

    def __init__(self, n_bins=257, hidden=180):
        super().__init__()
        self.before = nn.Linear(n_bins, hidden)
        self.lstm = nn.LSTM(hidden, hidden, num_layers=2, batch_first=True)
        self.after = nn.Sequential(nn.Linear(hidden, n_bins), nn.Sigmoid())

    def forward(self, x):
        frames = x.squeeze(1).transpose(1, 2)           # (batch, time, 257)
        h = self.before(frames)
        with torch.autocast("cuda", enabled=False):     # recurrent layers run in float32
            h, _ = self.lstm(h.float())
        return self.after(h).transpose(1, 2).unsqueeze(1)


class RNN2D(nn.Module):
    """LSTM on the 2D spectrogram (ReNet style). Groups of 4 neighbouring frequency bins form one patch (257 -> 65 rows,
    keeps memory small). One LSTM runs along time for every patch row, then a bidirectional LSTM runs along frequency
    for every time frame. Output: one mask value per time-frequency point."""

    PATCH = 4

    def __init__(self, hidden=96):
        super().__init__()
        self.embed = nn.Linear(self.PATCH, hidden)
        self.time_lstm = nn.LSTM(hidden, hidden, batch_first=True)
        self.freq_lstm = nn.LSTM(hidden, hidden, batch_first=True, bidirectional=True)
        self.after = nn.Sequential(nn.Linear(2 * hidden, self.PATCH), nn.Sigmoid())

    def forward(self, x):
        batch, _, freqs, frames = x.shape
        x = nn.functional.pad(x.squeeze(1), (0, 0, 0, -freqs % self.PATCH))       # (batch, padded freq, time)
        rows = x.shape[1] // self.PATCH
        h = self.embed(x.reshape(batch, rows, self.PATCH, frames).permute(0, 1, 3, 2))  # (batch, rows, time, hidden)
        hidden = h.shape[-1]
        with torch.autocast("cuda", enabled=False):                 # recurrent layers run in float32
            h, _ = self.time_lstm(h.float().reshape(batch * rows, frames, hidden))
            h = h.reshape(batch, rows, frames, hidden).permute(0, 2, 1, 3).reshape(batch * frames, rows, hidden)
            h, _ = self.freq_lstm(h)                                # (batch * time, rows, 2 * hidden)
        mask = self.after(h).reshape(batch, frames, rows * self.PATCH)             # (batch, time, padded freq)
        return mask.transpose(1, 2)[:, None, :freqs]


class Discriminator(nn.Module):
    """GAN critic: looks at (noisy, candidate) spectrograms stacked as 2 channels and gives one score."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(2, 16, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(16, 32, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
        )
        self.score = nn.Linear(128, 1)

    def forward(self, noisy, candidate):
        features = self.layers(torch.cat([noisy, candidate], dim=1))
        return self.score(features.mean(dim=(2, 3)))  # average over the whole spectrogram


def build_net(cfg):
    """Mask network for a run config. The GAN generator is the CNN."""
    if cfg["model"] in ("cnn", "gan"):
        return CNN(cfg["channels"]).to(memory_format=torch.channels_last)  # faster convolutions in bf16
    if cfg["model"] == "unet":
        return UNet(cfg["unet_channels"])
    if cfg["model"] == "rnn_2d":
        return RNN2D(cfg["rnn2d_hidden"])
    if cfg["model"] == "rnn_v2":
        return RNNv2(cfg["n_fft"] // 2 + 1, cfg["lstm_hidden"])
    return RNN(cfg["n_fft"] // 2 + 1, cfg["rnn_hidden"])
