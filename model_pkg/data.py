import signal
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class TrainCrops(Dataset):
    def __init__(self, bank, settings, batch_size, start, end):
        self.files = [Path(bank) / "train_tho.npy", Path(bank) / "train_he.npy"]
        self.sizes = []
        for path in self.files:
            shape = np.load(path, mmap_mode="r").shape
            if len(shape) != 4 or shape[0] == 0 or min(shape[1:3]) < settings["crop"] or shape[3] != 3:
                raise ValueError(f"Dữ liệu {path.name} có kích thước không hợp lệ: {shape}.")
            self.sizes.append(shape[0])
        self.crop = settings["crop"]
        self.seed = settings["seed"]
        self.gain = settings["tho_gain"]
        self.offset = settings["tho_offset"]
        self.first = start * batch_size
        self.count = (end - start) * batch_size
        self.arrays = None

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if self.arrays is None:
            self.arrays = [np.load(p, mmap_mode="r") for p in self.files]
        position = index + self.first
        rng = np.random.default_rng(((self.seed * 1000003) ^ (position * 2654435761)) & 0xFFFFFFFFFFFFFFFF)
        tho = self.arrays[0][int(rng.integers(0, self.sizes[0]))]
        he = self.arrays[1][int(rng.integers(0, self.sizes[1]))]
        return self.prepare(tho, rng, True), self.prepare(he, rng, False)

    def prepare(self, image, rng, is_tho):
        h, w = image.shape[:2]
        y = int(rng.integers(0, h - self.crop + 1)) if h > self.crop else 0
        x = int(rng.integers(0, w - self.crop + 1)) if w > self.crop else 0
        patch = np.array(image[y : y + self.crop, x : x + self.crop])
        t = torch.from_numpy(patch).permute(2, 0, 1).float() / 255.0
        t = torch.rot90(t, int(rng.integers(0, 4)), (1, 2))
        if rng.random() < 0.5:
            t = torch.flip(t, (2,))
        if is_tho:
            gain = float(rng.uniform(*self.gain))
            offset = rng.uniform(-self.offset, self.offset, size=(3, 1, 1)).astype(np.float32)
            t = (t * gain + torch.from_numpy(offset)).clamp(0.0, 1.0)
        return t * 2.0 - 1.0


def ignore_interrupt(_worker):
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def make_loader(bank, settings, batch_size, start, end, device):
    workers = 0 if device.type == "cpu" else 2
    return DataLoader(
        TrainCrops(bank, settings, batch_size, start, end),
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=ignore_interrupt,
        generator=torch.Generator().manual_seed(settings["seed"]),
    )
