import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .filters import to_stft


def spectrogram_grid(signals, sr, path, title, dynamic_range_db=80, ncols=2):
    """Save one figure with a spectrogram per signal on a shared dB scale.

    signals: dict name -> waveform. The first signal sets the 0 dB reference."""
    spectra = {name: 20 * np.log10(np.abs(to_stft(x, sr)) + 1e-10) for name, x in signals.items()}
    top = np.max(next(iter(spectra.values())))
    nrows = -(-len(signals) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 3.4 * nrows), squeeze=False, layout="constrained")
    for ax, (name, S_db) in zip(axes.ravel(), spectra.items()):
        duration = len(signals[name]) / sr
        image = ax.imshow(
            S_db - top,
            origin="lower",
            aspect="auto",
            extent=[0, duration, 0, sr / 2000],
            vmin=-dynamic_range_db,
            vmax=0,
            cmap="magma",
        )
        ax.set_title(name)
        ax.set_xlabel("Time, s")
        ax.set_ylabel("Frequency, kHz")
    for ax in axes.ravel()[len(signals):]:
        ax.axis("off")
    fig.colorbar(image, ax=axes.ravel().tolist(), label="Level relative to clean peak, dB")
    fig.suptitle(title)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
