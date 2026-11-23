"""Mask-estimation networks (CNN, RNN), GAN discriminator and the shared STFT pipeline."""
import torch
import torch.nn as nn

EPS = 1e-8
COMPRESS = 0.3


class STFT(nn.Module):
    """float32 STFT / iSTFT (hann window). Wave (B, L) <-> complex spectrum (B, F, T)."""

    def __init__(self, n_fft=512, hop=128):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

    def forward(self, wav):
        return torch.stft(wav.float(), self.n_fft, self.hop, window=self.window, return_complex=True)

    def inverse(self, spec, length):
        return torch.istft(spec, self.n_fft, self.hop, window=self.window, length=length)


def compress(spec):
    """|spec| ** 0.3 with a small epsilon so the gradient is finite at 0. Works on complex or real input."""
    power = spec.real ** 2 + spec.imag ** 2 if spec.is_complex() else spec ** 2
    return (power + EPS) ** (COMPRESS / 2)


class CNN(nn.Module):
    """Plain stack of 3x3 convolutions with growing dilation (bigger view of the spectrogram, same size output).

    Conv(1->C)+ReLU, then Conv(C->C, dilation d)+ReLU for d in dilations, then Conv(C->1)+Sigmoid.
    Input and output have shape (B, 1, F, T); the output is the mask.
    """

    def __init__(self, channels=128, dilations=(1, 2, 4, 8, 16, 32)):
        super().__init__()
        layers = [nn.Conv2d(1, channels, 3, padding=1), nn.ReLU()]
        for d in dilations:
            layers += [nn.Conv2d(channels, channels, 3, padding=d, dilation=d), nn.ReLU()]
        layers += [nn.Conv2d(channels, 1, 3, padding=1), nn.Sigmoid()]
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class UNet(nn.Module):
    """2D U-Net on the spectrogram image: 3 downsampling steps, bottleneck, 3 upsampling steps with skip connections.

    Channels: c, 2c, 4c, bottleneck 8c. Input is zero-padded to a multiple of 8 in frequency and time and the
    mask is cropped back, so any length works. Input/output (B, 1, F, T).
    """

    def __init__(self, c=16):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.ReLU())

        self.enc1, self.enc2, self.enc3 = block(1, c), block(c, 2 * c), block(2 * c, 4 * c)
        self.bottleneck = block(4 * c, 8 * c)
        self.up3, self.up2, self.up1 = (nn.ConvTranspose2d(8 * c, 4 * c, 2, stride=2),
                                        nn.ConvTranspose2d(4 * c, 2 * c, 2, stride=2),
                                        nn.ConvTranspose2d(2 * c, c, 2, stride=2))
        self.dec3, self.dec2, self.dec1 = block(8 * c, 4 * c), block(4 * c, 2 * c), block(2 * c, c)
        self.out = nn.Conv2d(c, 1, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        n_freq, n_time = x.shape[-2:]
        x = nn.functional.pad(x, (0, -n_time % 8, 0, -n_freq % 8))
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return torch.sigmoid(self.out(d1))[..., :n_freq, :n_time]


class RNN(nn.Module):
    """Per frame: Linear(F->H) -> 2-layer GRU(H) -> Linear(H->F) -> Sigmoid. Input/output (B, 1, F, T)."""

    def __init__(self, n_bins=257, hidden=256):
        super().__init__()
        self.inp = nn.Linear(n_bins, hidden)
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True)
        self.out = nn.Linear(hidden, n_bins)

    def forward(self, x):
        h = self.inp(x.squeeze(1).transpose(1, 2))  # (B, T, F) -> (B, T, H)
        with torch.autocast("cuda", enabled=False):  # cuDNN GRU is ~7x slower in bf16 than fp32
            h, _ = self.gru(h.float())
        return torch.sigmoid(self.out(h)).transpose(1, 2).unsqueeze(1)


class Discriminator(nn.Module):
    """4 x [Conv2d stride 2 + LeakyReLU] -> global average pool -> 1 score.
    Conditional: sees (noisy, candidate) compressed magnitudes stacked as 2 channels."""

    def __init__(self, widths=(16, 32, 64, 128)):
        super().__init__()
        layers, c = [], 2
        for w in widths:
            layers += [nn.Conv2d(c, w, 4, stride=2, padding=1), nn.LeakyReLU(0.2)]
            c = w
        self.features = nn.Sequential(*layers)
        self.score = nn.Linear(c, 1)

    def forward(self, noisy_c, cand_c):
        h = self.features(torch.cat([noisy_c, cand_c], 1))
        return self.score(h.mean((2, 3)))


def build_net(cfg):
    """Mask network (GAN generator = CNN) from a run config."""
    if cfg["model"] in ("cnn", "gan"):
        return CNN(cfg["channels"], cfg["dilations"]).to(memory_format=torch.channels_last)  # ~15% faster on bf16
    if cfg["model"] == "unet":
        return UNet(cfg["unet_channels"])
    return RNN(cfg["n_fft"] // 2 + 1, cfg["rnn_hidden"])


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def estimate_mask(net, Y):
    """Mask (B, F, T) in [0, 1] for the complex noisy spectrum Y. bf16 only for the network forward."""
    x = compress(Y).unsqueeze(1)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=Y.is_cuda):
        mask = net(x)
    return mask.float().squeeze(1)


def spectral_loss(net, stft, noisy, clean):
    """Base loss of all models: L1 between compressed magnitudes of (mask * noisy) and clean.
    Returns (loss, mask, noisy spectrum)."""
    noisy_spec = stft(noisy)
    mask = estimate_mask(net, noisy_spec)
    estimate = mask * noisy_spec
    loss = (compress(estimate) - compress(stft(clean))).abs().mean()
    return loss, mask, noisy_spec


@torch.no_grad()
def enhance(net, stft, noisy):
    """Noisy wave (B, L) -> (denoised wave of same length, mask). Noisy phase is reused."""
    Y = stft(noisy)
    mask = estimate_mask(net, Y)
    return stft.inverse(mask * Y, noisy.shape[-1]), mask
