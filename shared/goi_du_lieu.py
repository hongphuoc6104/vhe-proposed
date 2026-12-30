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
CROP = 384
ARRAYS = ("train_tho", "train_he", "val_tho", "val_he")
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
            raise ValueError(f"Mảnh ảnh sai kích thước hoặc kiểu màu: {im.size}, {im.mode}")
        raw = im.tobytes()
    if len(raw) != crop * crop * 3:
        raise ValueError("Mảnh ảnh giải nén sai số byte.")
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


def _check_records(path: Path, n: int) -> None:
    recs = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(recs, list) or len(recs) != n:
        raise ValueError(f"{path.name}: số bản ghi khác số mảnh ({n}).")
    for i, rec in enumerate(recs):
        if not isinstance(rec, dict) or not RECORD_KEYS <= set(rec):
            raise ValueError(f"{path.name}[{i}]: thiếu khóa bắt buộc.")
        if type(rec["patient_id"]) is not int or not 1 <= rec["patient_id"] <= 43:
            raise ValueError(f"{path.name}[{i}]: patient_id phải là số nguyên 1..43.")
        for key, value in rec.items():
            if key not in RECORD_KEYS and not (value is None or isinstance(value, (bool, int, float))):
                raise ValueError(f"{path.name}[{i}]: khóa '{key}' không phải số nên không được đưa vào gói.")


def write_pack(bank_dir: Path | str, fold: int, out_tar: Path | str, workers: int = 2) -> dict[str, Any]:
    bank = Path(bank_dir)
    out = Path(out_tar)
    out.parent.mkdir(parents=True, exist_ok=True)
    index: dict[str, Any] = {"format": FORMAT, "fold": int(fold), "crop": CROP, "arrays": {}, "files": {}}
    prefix = f"fold_{int(fold)}/"
    for rel in REQUIRED_SMALL:
        if not (bank / rel).is_file():
            raise FileNotFoundError(f"Thiếu tệp bắt buộc: {rel}")
        index["files"][rel] = sha256_file(bank / rel)
    for rel in OPTIONAL_SMALL:
        if (bank / rel).is_file():
            index["files"][rel] = sha256_file(bank / rel)
    work = Path(tempfile.mkdtemp(prefix=".dong_goi_", dir=str(out.parent)))
    try:
        with ThreadPoolExecutor(_workers(workers)) as pool:
            for name in ARRAYS:
                arr = np.load(str(bank / "10X_full" / f"{name}.npy"), mmap_mode="r")
                if arr.dtype != np.uint8 or arr.ndim != 4 or arr.shape[1:] != (CROP, CROP, 3) or len(arr) == 0:
                    raise ValueError(f"{name}.npy sai kích thước hoặc kiểu: {arr.shape}, {arr.dtype}")
                n = int(arr.shape[0])
                _check_records(bank / "10X_full" / f"{name}_records.json", n)
                digest = hashlib.sha256(npy_header(n))
                sizes: list[int] = []

                def job(i: int, arr: np.ndarray = arr) -> tuple[bytes, bytes]:
                    raw = np.ascontiguousarray(arr[i])
                    data = encode_crop(raw)
                    raw_bytes = raw.tobytes()
                    if decode_crop(data) != raw_bytes:
                        raise ValueError(f"Nén không bảo toàn điểm ảnh tại mảnh {i}.")
                    return raw_bytes, data

                with open(work / f"{name}.webps", "wb") as f:
                    for raw_bytes, data in _ordered_map(pool, job, range(n), 4 * _workers(workers)):
                        digest.update(raw_bytes)
                        f.write(data)
                        sizes.append(len(data))
                index["arrays"][name] = {"n": n, "sizes": sizes, "npy_sha256": digest.hexdigest()}
        tmp = work / "goi.tar"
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


def _open_index(tf: tarfile.TarFile, fold: int) -> tuple[dict[str, Any], dict[str, tarfile.TarInfo]]:
    prefix = f"fold_{int(fold)}/"
    allowed = {"pack.json", *REQUIRED_SMALL, *OPTIONAL_SMALL, *(f"10X_full/{a}.webps" for a in ARRAYS)}
    members: dict[str, tarfile.TarInfo] = {}
    for m in tf:
        if m.isdir() and m.name.rstrip("/") in (prefix.rstrip("/"), prefix + "10X_full"):
            continue
        if not m.isreg():
            raise ValueError("Gói dữ liệu chứa liên kết hoặc tệp đặc biệt, bị từ chối.")
        rel = m.name[len(prefix):] if m.name.startswith(prefix) else ""
        if rel not in allowed or rel in members:
            raise ValueError(f"Gói dữ liệu chứa thành phần không được phép hoặc sai fold: {m.name!r}")
        if not rel.endswith(".webps") and m.size > MAX_SMALL_BYTES:
            raise ValueError(f"Thành phần quá lớn trong gói dữ liệu: {rel}")
        members[rel] = m
    missing = [r for r in allowed if r not in members and r not in OPTIONAL_SMALL]
    if missing:
        raise ValueError(f"Gói dữ liệu thiếu: {', '.join(sorted(missing))}")
    index = json.loads(tf.extractfile(members["pack.json"]).read().decode("utf-8"))
    if index.get("format") != FORMAT or index.get("fold") != int(fold) or index.get("crop") != CROP:
        raise ValueError("pack.json sai định dạng, sai fold hoặc sai kích thước mảnh.")
    if set(index.get("arrays", {})) != set(ARRAYS):
        raise ValueError("pack.json thiếu mảng dữ liệu.")
    small = set(members) - {"pack.json"} - {f"10X_full/{a}.webps" for a in ARRAYS}
    if set(index.get("files", {})) != small:
        raise ValueError("Danh sách tệp trong pack.json khác nội dung gói.")
    for name in ARRAYS:
        info = index["arrays"][name]
        n, sizes = info["n"], info["sizes"]
        if type(n) is not int or not 0 < n <= MAX_CROPS or len(sizes) != n:
            raise ValueError(f"pack.json: số mảnh không hợp lệ ở {name}.")
        if any(type(s) is not int or not 0 < s <= MAX_WEBP_BYTES for s in sizes):
            raise ValueError(f"pack.json: kích thước mảnh không hợp lệ ở {name}.")
        if sum(sizes) != members[f"10X_full/{name}.webps"].size:
            raise ValueError(f"pack.json: tổng kích thước không khớp ở {name}.")
        if not HEX64_RE.match(str(info["npy_sha256"])):
            raise ValueError(f"pack.json: mã SHA-256 không hợp lệ ở {name}.")
    return index, members


def unpacked_bytes(tar_path: Path | str, fold: int) -> int:
    with tarfile.open(str(tar_path), "r:") as tf:
        index, _ = _open_index(tf, fold)
    return sum(index["arrays"][a]["n"] * CROP * CROP * 3 for a in ARRAYS) + MAX_SMALL_BYTES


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
        raise ValueError(f"Không mở được gói dữ liệu: {exc}") from exc
    with tf, ThreadPoolExecutor(n_workers) as pool:
        index, members = _open_index(tf, fold)
        for rel, expected in index["files"].items():
            data = tf.extractfile(members[rel]).read()
            if sha256_bytes(data) != expected:
                raise ValueError(f"Sai SHA-256 trong gói: {rel}")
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
                        progress(f"  giải nén {name}: {i}/{info['n']}")
                f.flush()
                os.fsync(f.fileno())
            if digest.hexdigest() != info["npy_sha256"]:
                raise ValueError(f"Sai SHA-256 sau khi giải nén: {rel}")
            hashes[rel] = digest.hexdigest()
    for rel, digest_hex in hashes.items():
        write_sha256_sidecar(out / rel, digest=digest_hex)
    return hashes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Đóng gói dữ liệu train/val của một fold (nén không mất dữ liệu).")
    ap.add_argument("--bank-dir", required=True)
    ap.add_argument("--fold", type=int, required=True, choices=[0, 1, 2, 3, 4])
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args(argv)
    res = write_pack(args.bank_dir, args.fold, args.out, workers=args.workers)
    print(f"{res['sha256']}  {Path(res['archive']).name}  {res['bytes']} byte")
    return 0


if __name__ == "__main__":
    sys.exit(main())
