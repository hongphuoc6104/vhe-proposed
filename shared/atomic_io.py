import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _fsync_dir(dir_path: Path) -> None:
    try:
        fd = os.open(str(dir_path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def atomic_write_bytes(path: Path | str, data: bytes) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp_path), str(target))
        tmp_path = None
        _fsync_dir(target.parent)
        return target
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def atomic_write_text(path: Path | str, text: str, encoding: str = "utf-8") -> Path:
    return atomic_write_bytes(path, text.encode(encoding))


def atomic_write_json(path: Path | str, payload: Any, indent: int = 2) -> Path:
    text = json.dumps(payload, indent=indent, ensure_ascii=False) + "\n"
    return atomic_write_text(path, text, encoding="utf-8")


def atomic_torch_save(path: Path | str, obj: Any) -> Path:
    import torch

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp_path), str(target))
        tmp_path = None
        _fsync_dir(target.parent)
        return target
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def write_sha256_sidecar(path: Path | str, digest: str | None = None) -> Path:
    target = Path(path)
    if digest is None:
        digest = sha256_file(target)
    if not isinstance(digest, str) or not HEX64_RE.match(digest):
        raise ValueError(f"Mã SHA-256 không hợp lệ cho {target.name}: {digest!r}")
    sidecar = target.parent / f"{target.name}.sha256"
    atomic_write_text(sidecar, f"{digest.lower()}  {target.name}\n")
    return sidecar


def parse_sha256_sidecar(sidecar_path: Path | str) -> str | None:
    sp = Path(sidecar_path)
    if not sp.is_file():
        return None
    text = sp.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return None
    first_line = text.splitlines()[0].strip()
    token = first_line.split()[0].strip()
    if HEX64_RE.match(token):
        return token.lower()
    return None


def verify_sha256_sidecar(
    path: Path | str,
    sidecar_path: Path | str | None = None,
) -> tuple[bool, str]:
    target = Path(path)
    if not target.is_file():
        return False, f"Thiếu tệp dữ liệu: {target.name}"
    sidecar = Path(sidecar_path) if sidecar_path is not None else target.parent / f"{target.name}.sha256"
    if not sidecar.is_file():
        return False, f"Thiếu tệp kiểm tra SHA-256: {sidecar.name}"
    expected = parse_sha256_sidecar(sidecar)
    if expected is None:
        return False, f"Tệp SHA-256 không hợp lệ: {sidecar.name}"
    actual = sha256_file(target).lower()
    if actual != expected:
        return (
            False,
            f"Sai lệch SHA-256 của {target.name}: mong đợi {expected}, thực tế {actual}",
        )
    return True, f"SHA-256 hợp lệ: {target.name}"
