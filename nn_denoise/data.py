"""Datasets over the packed 16 kHz cache (memory-mapped, safe for many DataLoader workers)."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class Cache:
    def __init__(self, cache_dir, split):
        cache_dir = Path(cache_dir)
        index_file = cache_dir / f"{split}_index.json"
        if not index_file.exists():
            raise SystemExit("16 kHz cache missing - run: python prepare_data.py")
        idx = json.loads(index_file.read_text())
        self.names, self.offsets, self.lengths = idx["names"], idx["offsets"], idx["lengths"]
        self.pos = {n: i for i, n in enumerate(self.names)}
        self.paths = {k: cache_dir / f"{split}_{k}.i16" for k in ("noisy", "clean")}
        self._mm = None

    def _open(self):
        if self._mm is None:
            self._mm = {k: np.memmap(p, dtype=np.int16, mode="r") for k, p in self.paths.items()}
        return self._mm

    def get(self, i, start=0, length=None):
        length = self.lengths[i] - start if length is None else length
        a = self.offsets[i] + start
        mm = self._open()
        return tuple(torch.from_numpy(mm[k][a:a + length].astype(np.float32) / 32768.0) for k in ("noisy", "clean"))

    def get_by_name(self, name):
        return self.get(self.pos[name])

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_mm"] = None
        return d


class CropDataset(Dataset):
    """Random aligned crops of noisy/clean; shorter files are zero-padded."""

    def __init__(self, cache, names, crop):
        self.cache, self.idx, self.crop = cache, [cache.pos[n] for n in names], crop

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        n = self.cache.lengths[i]
        start = int(torch.randint(0, n - self.crop + 1, (1,))) if n > self.crop else 0
        noisy, clean = self.cache.get(i, start, min(self.crop, n))
        pad = self.crop - len(noisy)
        if pad > 0:
            noisy, clean = torch.nn.functional.pad(noisy, (0, pad)), torch.nn.functional.pad(clean, (0, pad))
        return noisy, clean


class FullDataset(Dataset):
    """Full-length files (use batch size 1)."""

    def __init__(self, cache, names):
        self.cache, self.names = cache, list(names)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, k):
        noisy, clean = self.cache.get_by_name(self.names[k])
        return noisy, clean, self.names[k]


def train_loader(cache, names, crop_samples, batch_size, num_workers, seed):
    """A fresh loader per epoch, seeded by (run seed, epoch) so a resumed run sees the same crops."""
    g = torch.Generator().manual_seed(seed)
    return DataLoader(CropDataset(cache, names, crop_samples), batch_size=batch_size, shuffle=True, drop_last=True,
                      num_workers=num_workers, pin_memory=True, generator=g,
                      prefetch_factor=4 if num_workers > 0 else None)


def full_loader(cache, names, num_workers=2):
    return DataLoader(FullDataset(cache, names), batch_size=1, shuffle=False, num_workers=num_workers,
                      pin_memory=True)
