"""Resample Valentini (48 kHz) to 16 kHz mono once, pack into a memory-mappable cache, write splits.json.

The raw WAV folders are only read. Packed cache layout (cache_dir):
  <split>_noisy.i16, <split>_clean.i16   concatenated int16 audio
  <split>_index.json                     {"names": [...], "offsets": [...], "lengths": [...]}
Skipped automatically if the cache and splits.json already exist.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF

from utils import ROOT, SR, add_common_args

RAW_DIRS = {"train": "trainset_56spk", "test": "testset"}
N_VAL_FRACTION = 10  # hold out the last 1/10 of the sorted training speakers (same rule as the earlier experiments)


def read_16k(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = torch.from_numpy(x.mean(1))
    if sr != SR:
        x = AF.resample(x, sr, SR)
    return (x.clamp(-1, 1) * 32767).round().short().numpy()


def pair_names(data_dir, raw):
    clean, noisy = (sorted(p.name for p in (Path(data_dir) / f"{k}_{raw}_wav").glob("*.wav"))
                    for k in ("clean", "noisy"))
    if not clean or clean != noisy:
        raise SystemExit(f"Missing or unmatched clean/noisy files for {raw} in {data_dir}")
    return clean


def build_cache(data_dir, cache_dir, split):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    index_path = cache_dir / f"{split}_index.json"
    if index_path.exists():
        print(f"[{split}] 16 kHz cache exists, skipping")
        return
    raw = RAW_DIRS[split]
    names = pair_names(data_dir, raw)
    print(f"[{split}] resampling {len(names)} pairs to {SR} Hz ...")
    offsets, lengths, pos = [], [], 0
    with open(cache_dir / f"{split}_noisy.i16.tmp", "wb") as fn, open(cache_dir / f"{split}_clean.i16.tmp", "wb") as fc:
        for i, name in enumerate(names):
            noisy = read_16k(Path(data_dir) / f"noisy_{raw}_wav" / name)
            clean = read_16k(Path(data_dir) / f"clean_{raw}_wav" / name)
            n = min(len(noisy), len(clean))
            fn.write(noisy[:n].tobytes())
            fc.write(clean[:n].tobytes())
            offsets.append(pos)
            lengths.append(n)
            pos += n
            if (i + 1) % 2000 == 0:
                print(f"  {i + 1}/{len(names)}")
    for kind in ("noisy", "clean"):
        (cache_dir / f"{split}_{kind}.i16.tmp").replace(cache_dir / f"{split}_{kind}.i16")
    index_path.write_text(json.dumps({"names": names, "offsets": offsets, "lengths": lengths}))


def speaker(name):
    return re.match(r"(p\d+)_", name).group(1)


def make_splits(cache_dir):
    train_all = json.loads((Path(cache_dir) / "train_index.json").read_text())["names"]
    test = json.loads((Path(cache_dir) / "test_index.json").read_text())["names"]
    speakers = sorted({speaker(n) for n in train_all})
    val_spk = speakers[-max(1, len(speakers) // N_VAL_FRACTION):]
    train = [n for n in train_all if speaker(n) not in val_spk]
    val = [n for n in train_all if speaker(n) in val_spk]
    test_spk = sorted({speaker(n) for n in test})
    assert not set(test_spk) & set(speakers), "train/test speakers overlap"
    return dict(
        train=train, val=val, test=test,
        train_speakers=[s for s in speakers if s not in val_spk], val_speakers=val_spk, test_speakers=test_spk,
        # fixed files for spectrogram plots / WAV examples / PESQ subset
        plot_files=[test[i] for i in (0, len(test) // 3, 2 * len(test) // 3)],
        example_files=[test[i] for i in np.linspace(0, len(test) - 1, 5).astype(int)],
        val_pesq_files=[val[i] for i in np.linspace(0, len(val) - 1, 50).astype(int)],
    )


def describe(s):
    per = Counter(speaker(n) for n in s["train"])
    return "\n".join([
        f"TRAIN      : {len(s['train'])} pairs, {len(s['train_speakers'])} speakers (random crops)",
        f"VALIDATION : {len(s['val'])} pairs, speakers {s['val_speakers']} (full files, checkpoint selection)",
        f"TEST       : {len(s['test'])} pairs, speakers {s['test_speakers']} (final evaluation only)",
        f"train speakers: {s['train_speakers']}",
        f"min/max files per train speaker: {min(per.values())}/{max(per.values())}",
    ])


def main():
    args = add_common_args(argparse.ArgumentParser()).parse_args()
    for split in RAW_DIRS:
        build_cache(args.data_dir, args.cache_dir, split)
    path = ROOT / "splits.json"
    if path.exists():
        print("splits.json exists, skipping")
        splits = json.loads(path.read_text())
    else:
        splits = make_splits(args.cache_dir)
        path.write_text(json.dumps(splits, indent=1))
    print(describe(splits))


if __name__ == "__main__":
    main()
