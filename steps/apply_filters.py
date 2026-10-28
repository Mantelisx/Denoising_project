"""Apply classical filters to example files and save spectrograms and wavs.

Writes to result/apply_filters/<file>/ :
  clean.wav, noisy.wav, <filter>.wav   - listen and compare
  spectrograms.png                     - all signals on one dB scale
and result/apply_filters/metrics.csv (SNR / SI-SDR against the clean file).

Run from the steps folder:
  make generate OUTPUTS=apply_filters
  make generate OUTPUTS=apply_filters FILES="p232_001 p232_010"
"""
import argparse
import csv

from denoise_lib import audio, filters, plots

SR = 16000
DEFAULT_FILES = ["p232_001", "p232_010"]
CLEAN_DIR = audio.SOUND_DATA / "clean_sound"
NOISY_DIR = audio.SOUND_DATA / "noisy_sound"

# name -> function(noisy, clean, sr). Edit this dict to try other settings.
FILTERS = {
    "spectral_subtraction_mild": lambda y, s, sr: filters.spectral_subtraction(y, sr, p=2, a=1.0, b=0.05),
    "spectral_subtraction_strong": lambda y, s, sr: filters.spectral_subtraction(y, sr, p=2, a=4.0, b=0.01),
    "wiener_decision_directed": lambda y, s, sr: filters.wiener_decision_directed(y, sr),
    "wiener_oracle": lambda y, s, sr: filters.wiener_oracle(y, s, sr),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--files", nargs="+", default=DEFAULT_FILES, help="file names in the sound_data folders, with or without .wav")
    args = parser.parse_args()

    out_root = audio.output_dir(__file__)
    rows = []
    for name in args.files:
        stem = name[:-4] if name.lower().endswith(".wav") else name
        clean, _ = audio.read_wav(CLEAN_DIR / f"{stem}.wav", SR)
        noisy, _ = audio.read_wav(NOISY_DIR / f"{stem}.wav", SR)
        n = min(len(clean), len(noisy))
        clean, noisy = clean[:n], noisy[:n]

        out = out_root / stem
        out.mkdir(exist_ok=True)
        signals = {"clean": clean, "noisy": noisy}
        for label, apply in FILTERS.items():
            signals[label] = apply(noisy, clean, SR)

        for label, x in signals.items():
            audio.write_wav(out / f"{label}.wav", x, SR)
            if label == "clean":
                continue
            rows.append(
                {
                    "file": stem,
                    "signal": label,
                    "snr_db": round(audio.snr_db(clean, x), 2),
                    "si_sdr_db": round(audio.si_sdr_db(clean, x), 2),
                }
            )
        plots.spectrogram_grid(signals, SR, out / "spectrograms.png", f"{stem} (sample rate {SR} Hz)")
        print(f"{stem}: wrote {len(signals)} wavs and spectrograms.png to {out}")

    with open(out_root / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "signal", "snr_db", "si_sdr_db"])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"  {row['file']:10s} {row['signal']:28s} SNR {row['snr_db']:7.2f} dB  SI-SDR {row['si_sdr_db']:7.2f} dB")


if __name__ == "__main__":
    main()
