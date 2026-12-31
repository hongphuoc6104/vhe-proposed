import argparse
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

import numpy as np
from PIL import Image

from shared.atomic_io import sha256_bytes, sha256_file, write_sha256_sidecar

FORMAT = "vhe-fold-pack-1"
TEST_FORMAT = "vhe-test-pack-1"
CROP = 384
ARRAYS = ("train_tho", "train_he", "val_tho", "val_he")
TEST_ARRAYS = ("test_tho", "test_he")
REQUIRED_SMALL = (
    "10X_full/train_tho_records.json",
    "10X_full/train_he_records.json",
    "10X_full/val_tho_records.json",
    "10X_full/val_he_records.json",
    "10X_full/train_meta.json",
    "10X_full/val_meta.json",
)
OPTIONAL_SMALL = (
    "10X_full/train_he_is_native.npy",
    "10X_full/val_he_is_native.npy",
)
TEST_REQUIRED_SMALL = (
    "10X_test/test_tho_records.json",
    "10X_test/test_he_records.json",
    "10X_test/test_meta.json",
    "10X_test/test_patient_ids.json",
    "10X_test/test_he_is_native.npy",
)
RECORD_KEYS = {"patient_id", "image_md5", "crop_sha256"}
MAX_SMALL_BYTES = 256 * 1024 * 1024
MAX_CROPS = 200000
MAX_WEBP_BYTES = 4 * CROP * CROP * 3
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def npy_header(n: int, crop: int = CROP) -> bytes:
    buf = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        buf, {"descr": "|u1", "fortran_order": False, "shape": (int(n), crop, crop, 3)}
    )
    return buf.getvalue()


def encode_crop(crop: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(crop)).save(
        buf, "WEBP", lossless=True, quality=80, method=4, exact=True
    )
    return buf.getvalue()


def decode_crop(data: bytes, crop: int = CROP) -> bytes:
    with Image.open(io.BytesIO(data), formats=("WEBP",)) as im:
        if im.size != (crop, crop) or im.mode != "RGB":
            raise ValueError(f"Crop has invalid size or mode: {im.size}, {im.mode}")
        raw = im.tobytes()
    if len(raw) != crop * crop * 3:
        raise ValueError("Decoded crop has unexpected byte length.")
    return raw


def _ordered_map(pool: ThreadPoolExecutor, fn: Callable, items: Iterable, window: int) -> Iterator:
    pending: deque = deque()
    for item in items:
        pending.append(pool.submit(fn, item))
        if len(pending) >= window:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()


def _workers(workers: int) -> int:
    return int(workers) if int(workers) > 0 else max(1, min(8, (os.cpu_count() or 2) - 1))


def _check_records_obj(recs: Any, n: int, label: str) -> list[dict[str, Any]]:
    if not isinstance(recs, list) or len(recs) != n:
        raise ValueError(f"{label}: record count does not match array length ({n}).")
    for i, rec in enumerate(recs):
        if not isinstance(rec, dict) or not RECORD_KEYS <= set(rec):
            raise ValueError(f"{label}[{i}]: missing required keys.")
        if "patient_hash" in rec:
            raise ValueError(f"{label}[{i}]: forbidden key 'patient_hash'.")
        if type(rec["patient_id"]) is not int or not 1 <= rec["patient_id"] <= 43:
            raise ValueError(f"{label}[{i}]: patient_id must be an integer in 1..43.")
        if not HEX64_RE.match(str(rec["crop_sha256"]).lower()):
            raise ValueError(f"{label}[{i}]: invalid crop_sha256.")
        for key, value in rec.items():
            if key not in RECORD_KEYS and not (value is None or isinstance(value, (bool, int, float))):
                raise ValueError(f"{label}[{i}]: key '{key}' is not numeric and cannot be packed.")
    return recs


def _check_records(path: Path, n: int) -> list[dict[str, Any]]:
    return _check_records_obj(json.loads(path.read_text(encoding="utf-8")), n, path.name)


def _check_test_patient_ids(data: Any) -> None:
    if not isinstance(data, dict) or set(data.keys()) != {"tho", "he"}:
        raise ValueError("test_patient_ids.json must contain exactly 'tho' and 'he' lists.")
    for dom in ("tho", "he"):
        vals = data[dom]
        if not isinstance(vals, list) or not all(type(v) is int and 1 <= v <= 43 for v in vals):
            raise ValueError(f"test_patient_ids.json['{dom}'] must contain only integers in 1..43.")


def write_pack(bank_dir: Path | str, fold: int, out_tar: Path | str, workers: int = 2) -> dict[str, Any]:
    bank = Path(bank_dir)
    out = Path(out_tar)
    out.parent.mkdir(parents=True, exist_ok=True)
    index: dict[str, Any] = {"format": FORMAT, "fold": int(fold), "crop": CROP, "arrays": {}, "files": {}}
    prefix = f"fold_{int(fold)}/"
    for rel in REQUIRED_SMALL:
        if not (bank / rel).is_file():
            raise FileNotFoundError(f"Missing required file: {rel}")
        index["files"][rel] = sha256_file(bank / rel)
    for rel in OPTIONAL_SMALL:
        if (bank / rel).is_file():
            index["files"][rel] = sha256_file(bank / rel)
    work = Path(tempfile.mkdtemp(prefix=".pack_", dir=str(out.parent)))
    try:
        with ThreadPoolExecutor(_workers(workers)) as pool:
            for name in ARRAYS:
                arr = np.load(str(bank / "10X_full" / f"{name}.npy"), mmap_mode="r")
                if arr.dtype != np.uint8 or arr.ndim != 4 or arr.shape[1:] != (CROP, CROP, 3) or len(arr) == 0:
                    raise ValueError(f"{name}.npy has invalid shape or dtype: {arr.shape}, {arr.dtype}")
                n = int(arr.shape[0])
                _check_records(bank / "10X_full" / f"{name}_records.json", n)
                digest = hashlib.sha256(npy_header(n))
                sizes: list[int] = []

                def job(i: int, arr: np.ndarray = arr) -> tuple[bytes, bytes]:
                    raw = np.ascontiguousarray(arr[i])
                    data = encode_crop(raw)
                    raw_bytes = raw.tobytes()
                    if decode_crop(data) != raw_bytes:
                        raise ValueError(f"Lossless encoding verification failed at crop {i}.")
                    return raw_bytes, data

                with open(work / f"{name}.webps", "wb") as f:
                    for raw_bytes, data in _ordered_map(pool, job, range(n), 4 * _workers(workers)):
                        digest.update(raw_bytes)
                        f.write(data)
                        sizes.append(len(data))
                index["arrays"][name] = {"n": n, "sizes": sizes, "npy_sha256": digest.hexdigest()}
        tmp = work / "pack.tar"
        with tarfile.open(str(tmp), "w", format=tarfile.USTAR_FORMAT) as tf:
            def add(arcname: str, fileobj: Any, size: int) -> None:
                info = tarfile.TarInfo(prefix + arcname)
                info.size = size
                info.mode = 0o644
                tf.addfile(info, fileobj)

            payload = json.dumps(index, separators=(",", ":")).encode("utf-8")
            add("pack.json", io.BytesIO(payload), len(payload))
            for rel in index["files"]:
                with open(bank / rel, "rb") as f:
                    add(rel, f, (bank / rel).stat().st_size)
            for name in ARRAYS:
                with open(work / f"{name}.webps", "rb") as f:
                    add(f"10X_full/{name}.webps", f, (work / f"{name}.webps").stat().st_size)
        os.replace(str(tmp), str(out))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return {"archive": str(out), "sha256": sha256_file(out), "bytes": out.stat().st_size}


def _open_index_generic(
    tf: tarfile.TarFile,
    fold: int,
    prefix: str,
    subdir: str,
    fmt: str,
    arrays: tuple[str, ...],
    required_small: tuple[str, ...],
    optional_small: tuple[str, ...] = (),
) -> tuple[dict[str, Any], dict[str, tarfile.TarInfo]]:
    allowed = {"pack.json", *required_small, *optional_small, *(f"{subdir}/{a}.webps" for a in arrays)}
    members: dict[str, tarfile.TarInfo] = {}
    for m in tf:
        if m.isdir() and m.name.rstrip("/") in (prefix.rstrip("/"), f"{prefix}{subdir}"):
            continue
        if not m.isreg():
            raise ValueError("Archive contains a symlink or special file and was rejected.")
        rel = m.name[len(prefix):] if m.name.startswith(prefix) else ""
        if rel not in allowed or rel in members:
            raise ValueError(f"Archive contains a disallowed member or wrong fold: {m.name!r}")
        if not rel.endswith(".webps") and m.size > MAX_SMALL_BYTES:
            raise ValueError(f"Metadata member exceeds size limit: {rel}")
        members[rel] = m
    missing = [r for r in allowed if r not in members and r not in optional_small]
    if missing:
        raise ValueError(f"Archive is missing required members: {', '.join(sorted(missing))}")
    index = json.loads(tf.extractfile(members["pack.json"]).read().decode("utf-8"))
    if index.get("format") != fmt or index.get("fold") != int(fold) or index.get("crop") != CROP:
        raise ValueError("pack.json has invalid format, fold, or crop size.")
    if set(index.get("arrays", {})) != set(arrays):
        raise ValueError("pack.json is missing expected arrays.")
    small = set(members) - {"pack.json"} - {f"{subdir}/{a}.webps" for a in arrays}
    if set(index.get("files", {})) != small:
        raise ValueError("pack.json file list does not match archive contents.")
    for name in arrays:
        info = index["arrays"][name]
        n, sizes = info["n"], info["sizes"]
        if type(n) is not int or not 0 < n <= MAX_CROPS or len(sizes) != n:
            raise ValueError(f"pack.json: invalid crop count for {name}.")
        if any(type(s) is not int or not 0 < s <= MAX_WEBP_BYTES for s in sizes):
            raise ValueError(f"pack.json: invalid crop byte size for {name}.")
        if sum(sizes) != members[f"{subdir}/{name}.webps"].size:
            raise ValueError(f"pack.json: total byte size mismatch for {name}.")
        if not HEX64_RE.match(str(info["npy_sha256"])):
            raise ValueError(f"pack.json: invalid SHA-256 digest for {name}.")
    return index, members


def _open_index(tf: tarfile.TarFile, fold: int) -> tuple[dict[str, Any], dict[str, tarfile.TarInfo]]:
    return _open_index_generic(
        tf, fold, f"fold_{int(fold)}/", "10X_full", FORMAT, ARRAYS, REQUIRED_SMALL, OPTIONAL_SMALL
    )


def _open_test_index(tf: tarfile.TarFile, fold: int) -> tuple[dict[str, Any], dict[str, tarfile.TarInfo]]:
    return _open_index_generic(
        tf, fold, f"fold_{int(fold)}_test/", "10X_test", TEST_FORMAT, TEST_ARRAYS, TEST_REQUIRED_SMALL
    )


def unpacked_bytes(tar_path: Path | str, fold: int) -> int:
    with tarfile.open(str(tar_path), "r:") as tf:
        index, _ = _open_index(tf, fold)
    return sum(index["arrays"][a]["n"] * CROP * CROP * 3 for a in ARRAYS) + MAX_SMALL_BYTES


def unpacked_test_bytes(tar_path: Path | str, fold: int) -> int:
    with tarfile.open(str(tar_path), "r:") as tf:
        index, _ = _open_test_index(tf, fold)
    return sum(index["arrays"][a]["n"] * CROP * CROP * 3 for a in TEST_ARRAYS) + MAX_SMALL_BYTES


def read_pack(
    tar_path: Path | str,
    fold: int,
    out_dir: Path | str,
    workers: int = 0,
    progress: Callable[[str], None] | None = None,
) -> dict[str, str]:
    out = Path(out_dir)
    (out / "10X_full").mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    n_workers = _workers(workers)
    try:
        tf = tarfile.open(str(tar_path), "r:")
    except tarfile.TarError as exc:
        raise ValueError(f"Failed to open data archive: {exc}") from exc
    with tf, ThreadPoolExecutor(n_workers) as pool:
        index, members = _open_index(tf, fold)
        for rel, expected in index["files"].items():
            data = tf.extractfile(members[rel]).read()
            if sha256_bytes(data) != expected:
                raise ValueError(f"SHA-256 mismatch inside archive: {rel}")
            (out / rel).write_bytes(data)
            hashes[rel] = expected
        for name in ARRAYS:
            info = index["arrays"][name]
            src = tf.extractfile(members[f"10X_full/{name}.webps"])
            header = npy_header(info["n"])
            digest = hashlib.sha256(header)
            rel = f"10X_full/{name}.npy"
            with open(out / rel, "wb") as f:
                f.write(header)
                blobs = (src.read(size) for size in info["sizes"])
                for i, raw in enumerate(_ordered_map(pool, decode_crop, blobs, 4 * n_workers), 1):
                    digest.update(raw)
                    f.write(raw)
                    if progress is not None and (i % 2000 == 0 or i == info["n"]):
                        progress(f"  unpack {name}: {i}/{info['n']}")
                f.flush()
                os.fsync(f.fileno())
            if digest.hexdigest() != info["npy_sha256"]:
                raise ValueError(f"SHA-256 mismatch after unpacking: {rel}")
            hashes[rel] = digest.hexdigest()
    for rel, digest_hex in hashes.items():
        write_sha256_sidecar(out / rel, digest=digest_hex)
    return hashes


def read_test_pack(
    tar_path: Path | str,
    fold: int,
    out_dir: Path | str,
    workers: int = 0,
    progress: Callable[[str], None] | None = None,
) -> dict[str, str]:
    out = Path(out_dir)
    (out / "10X_test").mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    records_by_array: dict[str, list[dict[str, Any]]] = {}
    n_workers = _workers(workers)
    try:
        tf = tarfile.open(str(tar_path), "r:")
    except tarfile.TarError as exc:
        raise ValueError(f"Failed to open test archive: {exc}") from exc
    with tf, ThreadPoolExecutor(n_workers) as pool:
        index, members = _open_test_index(tf, fold)
        for rel, expected in index["files"].items():
            data = tf.extractfile(members[rel]).read()
            if sha256_bytes(data) != expected:
                raise ValueError(f"SHA-256 mismatch inside test archive: {rel}")
            if rel.endswith("_records.json"):
                name = Path(rel).name.removesuffix("_records.json")
                records_by_array[name] = _check_records_obj(
                    json.loads(data.decode("utf-8")), index["arrays"][name]["n"], rel
                )
            elif rel == "10X_test/test_patient_ids.json":
                _check_test_patient_ids(json.loads(data.decode("utf-8")))
            (out / rel).write_bytes(data)
            hashes[rel] = expected
        for name in TEST_ARRAYS:
            info = index["arrays"][name]
            recs = records_by_array[name]
            src = tf.extractfile(members[f"10X_test/{name}.webps"])
            header = npy_header(info["n"])
            digest = hashlib.sha256(header)
            rel = f"10X_test/{name}.npy"
            with open(out / rel, "wb") as f:
                f.write(header)
                blobs = (src.read(size) for size in info["sizes"])
                for i, raw in enumerate(_ordered_map(pool, decode_crop, blobs, 4 * n_workers)):
                    if sha256_bytes(raw) != recs[i]["crop_sha256"].lower():
                        raise ValueError(f"crop_sha256 mismatch in {rel}[{i}].")
                    digest.update(raw)
                    f.write(raw)
                    if progress is not None and ((i + 1) % 2000 == 0 or (i + 1) == info["n"]):
                        progress(f"  unpack {name}: {i + 1}/{info['n']}")
                f.flush()
                os.fsync(f.fileno())
            if digest.hexdigest() != info["npy_sha256"]:
                raise ValueError(f"SHA-256 mismatch after unpacking: {rel}")
            hashes[rel] = digest.hexdigest()
    for rel, digest_hex in hashes.items():
        write_sha256_sidecar(out / rel, digest=digest_hex)
    return hashes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pack train/val data for one fold using lossless WebP.")
    ap.add_argument("--bank-dir", required=True)
    ap.add_argument("--fold", type=int, required=True, choices=[0, 1, 2, 3, 4])
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args(argv)
    res = write_pack(args.bank_dir, args.fold, args.out, workers=args.workers)
    print(f"{res['sha256']}  {Path(res['archive']).name}  {res['bytes']} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
