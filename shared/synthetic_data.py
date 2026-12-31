import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from shared.atomic_io import atomic_write_json, sha256_bytes, write_sha256_sidecar

CROPS = {"train": 48, "val": 8}
TEST_CROPS = 8


def _crop(rng: np.random.Generator, size: int, stain: str) -> np.ndarray:
    blocks = rng.integers(0, 60, size=(size // 16, size // 16, 1))
    texture = np.kron(blocks, np.ones((16, 16, 1), dtype=np.int64)) + rng.integers(0, 30, size=(size, size, 3))
    base = np.array([235, 190, 220] if stain == "he" else [215, 215, 210])
    image = base - texture
    image[: size // 4] = 240 + rng.integers(0, 8, size=(size // 4, size, 3))
    return np.clip(image, 0, 255).astype(np.uint8)


def make_bank(root: Path, folds: dict[str, Any], fold: int, size: int = 384, counts: dict[str, int] | None = None) -> Path:
    out = root / "10X_full"
    out.mkdir(parents=True, exist_ok=True)
    entry = next(f for f in folds["folds"] if f["fold"] == fold)
    rng = np.random.default_rng(2026 + fold)
    for split, count in (counts or CROPS).items():
        for stain in ("tho", "he"):
            patients = [p for p in entry[split] if folds["patients_10x"][str(p)][f"{stain}_unique_frames"] > 0]
            crops = np.stack([_crop(rng, size, stain) for _ in range(count)])
            records = [
                {
                    "patient_id": patients[i % len(patients)],
                    "image_md5": hashlib.md5(f"{split}-{stain}-{i}".encode()).hexdigest(),
                    "crop_sha256": sha256_bytes(crop.tobytes()),
                }
                for i, crop in enumerate(crops)
            ]
            np.save(out / f"{split}_{stain}.npy", crops)
            atomic_write_json(out / f"{split}_{stain}_records.json", records)
        atomic_write_json(out / f"{split}_meta.json", {"split": split, "crop": size, "synthetic": True})
    for path in sorted(out.iterdir()):
        if path.suffix in (".npy", ".json"):
            write_sha256_sidecar(path)
    return root


def make_test_bank(root: Path, folds: dict[str, Any], fold: int, size: int = 384, count: int = TEST_CROPS) -> Path:
    out = root / "10X_test"
    out.mkdir(parents=True, exist_ok=True)
    entry = next(f for f in folds["folds"] if f["fold"] == fold)
    rng = np.random.default_rng(4026 + fold)
    patient_ids: dict[str, list[int]] = {}
    for stain in ("tho", "he"):
        patients = [int(p) for p in entry["test"] if folds["patients_10x"][str(p)][f"{stain}_unique_frames"] > 0]
        crops = np.stack([_crop(rng, size, stain) for _ in range(count)])
        records = [
            {
                "patient_id": patients[i % len(patients)],
                "image_md5": hashlib.md5(f"test-{stain}-{i}".encode()).hexdigest(),
                "crop_sha256": sha256_bytes(crop.tobytes()),
                "y0": 0,
                "x0": 0,
                "was_2688": 0,
            }
            for i, crop in enumerate(crops)
        ]
        patient_ids[stain] = [r["patient_id"] for r in records]
        np.save(out / f"test_{stain}.npy", crops)
        atomic_write_json(out / f"test_{stain}_records.json", records)
        if stain == "he":
            np.save(out / "test_he_is_native.npy", np.ones(count, dtype=bool))
    atomic_write_json(out / "test_patient_ids.json", patient_ids)
    atomic_write_json(out / "test_meta.json", {"project": "Virtual H&E GI", "fold": int(fold), "crop": size, "synthetic": True})
    for path in sorted(out.iterdir()):
        if path.suffix in (".npy", ".json"):
            write_sha256_sidecar(path)
    return root
