import argparse
import fcntl
import hashlib
import http.cookiejar
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from contextlib import contextmanager
from html.parser import HTMLParser
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urljoin, urlparse

from shared.atomic_io import atomic_write_json, sha256_file
from shared.config_io import fold_sha256, fold_url, has_url, load_config, resolve_dir
from shared.data_pack import read_pack, read_test_pack, unpacked_bytes, unpacked_test_bytes
from shared.env_check import keep_awake
from shared.find_data import SUMS, Found, Source, find_archives, missing_message
from shared.leak_check import check_fold_bank, check_folds_public, check_test_bank

DRIVE_HOSTS = ("drive.google.com", "docs.google.com", "drive.usercontent.google.com")
DRIVE_DOWNLOAD = "https://drive.usercontent.google.com/download"
DRIVE_PATH_RE = re.compile(r"/d/([A-Za-z0-9_-]{20,})")
CHUNK = 4 * 1024 * 1024
UNPACK_RATIO = 5
GIB = 1024 ** 3


class DownloadError(RuntimeError):
    pass


class MissingDataError(DownloadError):
    pass


class _FormParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.action: str | None = None
        self.fields: dict[str, str] = {}
        self.inside = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        if tag == "form" and a.get("id") == "download-form":
            self.inside = True
            self.action = a.get("action")
        elif tag == "input" and self.inside and a.get("name"):
            self.fields[a["name"]] = a.get("value") or ""

    def handle_endtag(self, tag: str) -> None:
        if tag == "form":
            self.inside = False


def direct_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.hostname not in DRIVE_HOSTS:
        return url
    match = DRIVE_PATH_RE.search(parsed.path)
    query = parse_qs(parsed.query)
    file_id = match.group(1) if match else query.get("id", [""])[0]
    if not file_id or "/folders/" in parsed.path:
        raise DownloadError("Google Drive URL must point to a single file, not a folder.")
    params = {"id": file_id, "export": "download", "confirm": "t"}
    if query.get("resourcekey"):
        params["resourcekey"] = query["resourcekey"][0]
    return f"{DRIVE_DOWNLOAD}?{urlencode(params)}"


def _open(opener: Any, url: str, start: int, timeout: int) -> Any:
    headers = {"User-Agent": "Mozilla/5.0", "Accept-Encoding": "identity"}
    if start:
        headers["Range"] = f"bytes={start}-"
    return opener.open(urllib.request.Request(url, headers=headers), timeout=timeout)


def _is_html(resp: Any) -> bool:
    return resp.headers.get("Content-Type", "").lower().startswith("text/html")


def _open_data(opener: Any, url: str, start: int, timeout: int) -> Any:
    resp = _open(opener, url, start, timeout)
    if not _is_html(resp):
        return resp
    with resp:
        page = resp.read(1024 * 1024).decode("utf-8", errors="replace")
        base = resp.geturl()
    form = _FormParser()
    form.feed(page)
    if form.action:
        target = urljoin(base, form.action)
        if urlparse(target).hostname in (urlparse(base).hostname, *DRIVE_HOSTS):
            resp = _open(opener, f"{target}?{urlencode(form.fields)}", start, timeout)
            if not _is_html(resp):
                return resp
            resp.close()
    raise DownloadError(
        "Server returned HTML instead of a data archive. Check sharing permissions or daily download quota, "
        "or download manually and remove fold_urls from config.json."
    )


def _require_disk(folder: Path, need: float) -> None:
    free = shutil.disk_usage(folder).free
    if free < need:
        raise DownloadError(
            f"Insufficient free disk: {free / GIB:.0f} GB available, ~{need / GIB:.0f} GB required."
        )


def download(url: str, part: Path, timeout: int = 60, retries: int = 8) -> None:
    opener = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
    )
    url = direct_url(url)
    failures = 0
    while True:
        start = part.stat().st_size if part.exists() else 0
        try:
            with _open_data(opener, url, start, timeout) as resp:
                match = re.match(r"bytes (\d+)-", resp.headers.get("Content-Range", ""))
                if resp.status != 206 or not match or int(match.group(1)) != start:
                    start = 0
                length = int(resp.headers.get("Content-Length") or 0)
                total = start + length
                if length:
                    _require_disk(part.parent, length + UNPACK_RATIO * total)
                _copy(resp, part, start, total)
            if length and part.stat().st_size < total:
                raise ConnectionError("connection closed early")
            return
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and start:
                return
            if exc.code not in (408, 429, 500, 502, 503, 504):
                raise DownloadError(f"Server returned HTTP {exc.code}. Check the URL in config.json.") from exc
            error: Exception = exc
        except (OSError, HTTPException) as exc:
            error = exc
        size = part.stat().st_size if part.exists() else 0
        failures = 1 if size > start else failures + 1
        if failures >= retries:
            raise DownloadError(f"Download failed: {error}. Re-run to resume.")
        time.sleep(min(2 ** failures, 60) if retries > 2 else 0)


def _copy(resp: Any, part: Path, start: int, total: int) -> None:
    done, shown = start, time.monotonic()
    with open(part, "ab" if start else "wb") as f:
        while chunk := resp.read(CHUNK):
            f.write(chunk)
            done += len(chunk)
            if time.monotonic() - shown > 15:
                shown = time.monotonic()
                print(f"  downloaded {done / GIB:.2f}/{total / GIB:.2f} GB", flush=True)


@contextmanager
def exclusive_lock(path: Path, message: str) -> Any:
    with open(path, "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(message, flush=True)
            fcntl.flock(f, fcntl.LOCK_EX)
        yield


def _manifest_ready(fold_dir: Path, name: str) -> bool:
    try:
        ready = json.loads((fold_dir / name).read_text(encoding="utf-8"))
        return bool(ready["sizes"]) and all(
            (fold_dir / rel).stat().st_size == size for rel, size in ready["sizes"].items()
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def fold_ready(fold_dir: Path, fold: int) -> bool:
    return _manifest_ready(fold_dir, f"fold_{fold}_ready.json")


def test_fold_ready(fold_dir: Path, fold: int) -> bool:
    return _manifest_ready(fold_dir, f"fold_{fold}_test_ready.json")


def _download_archive(cfg: dict[str, Any], fold: int, part: Path) -> Path:
    expected = fold_sha256(cfg, fold)
    print(f"Downloading fold {fold}...", flush=True)
    download(fold_url(cfg, fold), part)
    if sha256_file(part) != expected:
        part.unlink()
        raise DownloadError(f"Fold {fold} archive failed SHA-256 verification and was removed.")
    return part


def _copy_from_zip(source: Source, part: Path) -> str:
    _require_disk(part.parent, (1 + UNPACK_RATIO) * source.size)
    digest = hashlib.sha256()
    with zipfile.ZipFile(source.path) as zf, zf.open(source.member) as src, open(part, "wb") as out:
        while chunk := src.read(CHUNK):
            digest.update(chunk)
            out.write(chunk)
    return digest.hexdigest()


def _verified_archive(fold: int, found: Found, part: Path, kind: str = "trainval") -> Path:
    problems = []
    for source in (s for s in found.sources if s.fold == fold and s.kind == kind):
        digests = found.digests(source)
        if not digests:
            problems.append(f"{source.path.name}: missing {SUMS} for fold {fold} ({kind}).")
            continue
        if len(digests) > 1:
            problems.append(f"{source.path.name}: multiple conflicting {SUMS} entries for fold {fold} ({kind}).")
            continue
        print(f"Verifying SHA-256 for fold {fold} ({kind}) in {source.path.name}...", flush=True)
        try:
            actual = _copy_from_zip(source, part) if source.member else sha256_file(source.path)
        except (OSError, zipfile.BadZipFile, EOFError, NotImplementedError) as exc:
            problems.append(f"{source.path.name}: cannot read archive ({type(exc).__name__}).")
            continue
        if actual == next(iter(digests)):
            return part if source.member else source.path
        problems.append(f"{source.path.name}: SHA-256 mismatch for fold {fold} ({kind}).")
    part.unlink(missing_ok=True)
    if problems:
        raise DownloadError("\n".join(problems + found.notes))
    raise MissingDataError(missing_message([fold], found.notes, kind=kind))


def check_leaks(fold: int, fold_dir: Path, repo_root: Path) -> None:
    print(f"Checking fold {fold} integrity and patient leakage...", flush=True)
    ok, errors, folds = check_folds_public(repo_root / "folds_public.json")
    if ok:
        ok, errors, _ = check_fold_bank(fold_dir, folds, fold)
    if not ok:
        raise DownloadError(f"Fold {fold} trainval validation failed: " + " ".join(errors[:5]))


def check_test_leaks(fold: int, test_staging: Path, full_dir: Path | None, repo_root: Path) -> None:
    print(f"Checking fold {fold} test integrity and cross-split leakage...", flush=True)
    ok, errors, folds = check_folds_public(repo_root / "folds_public.json")
    if ok:
        ok, errors, _ = check_test_bank(test_staging, folds, fold, full_bank_dir=full_dir)
    if not ok:
        raise DownloadError(f"Fold {fold} test validation failed: " + " ".join(errors[:5]))


def _install_subdir(staging: Path, fold_dir: Path, subdir: str, ready_name: str) -> None:
    fold_dir.mkdir(parents=True, exist_ok=True)
    dest = fold_dir / subdir
    backup = fold_dir / f".{subdir}.old"
    shutil.rmtree(backup, ignore_errors=True)
    if dest.exists():
        os.replace(dest, backup)
    try:
        os.replace(staging / subdir, dest)
        os.replace(staging / ready_name, fold_dir / ready_name)
    except Exception:
        if backup.exists() and not dest.exists():
            os.replace(backup, dest)
        raise
    finally:
        shutil.rmtree(backup, ignore_errors=True)


def _import_archive(archive: Path, fold: int, data_dir: Path, repo_root: Path) -> None:
    _require_disk(data_dir, unpacked_bytes(archive, fold))
    staging = data_dir / f".fold_{fold}_tmp"
    fold_dir = data_dir / f"fold_{fold}"
    shutil.rmtree(staging, ignore_errors=True)
    try:
        files = read_pack(archive, fold, staging, progress=lambda m: print(m, flush=True))
        check_leaks(fold, staging, repo_root)
        sizes = {rel: (staging / rel).stat().st_size for rel in files}
        ready_name = f"fold_{fold}_ready.json"
        atomic_write_json(staging / ready_name, {"fold": fold, "files": files, "sizes": sizes})
        _install_subdir(staging, fold_dir, "10X_full", ready_name)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _import_test_archive(archive: Path, fold: int, data_dir: Path, repo_root: Path) -> None:
    _require_disk(data_dir, unpacked_test_bytes(archive, fold))
    staging = data_dir / f".fold_{fold}_test_tmp"
    fold_dir = data_dir / f"fold_{fold}"
    shutil.rmtree(staging, ignore_errors=True)
    try:
        files = read_test_pack(archive, fold, staging, progress=lambda m: print(m, flush=True))
        full_dir = fold_dir if fold_ready(fold_dir, fold) else None
        check_test_leaks(fold, staging, full_dir, repo_root)
        sizes = {rel: (staging / rel).stat().st_size for rel in files}
        ready_name = f"fold_{fold}_test_ready.json"
        atomic_write_json(staging / ready_name, {"fold": fold, "files": files, "sizes": sizes})
        _install_subdir(staging, fold_dir, "10X_test", ready_name)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def prepare_fold(
    fold: int, cfg: dict[str, Any], data_dir: Path, repo_root: Path, found: Found | None = None
) -> Path:
    fold_dir = data_dir / f"fold_{fold}"
    if fold_ready(fold_dir, fold):
        return fold_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(data_dir / f".fold_{fold}.lock", f"Another process is preparing fold {fold}; waiting..."):
        if fold_ready(fold_dir, fold):
            return fold_dir
        part = data_dir / f".fold_{fold}.tar.part"
        if has_url(cfg, fold):
            archive = _download_archive(cfg, fold, part)
        else:
            archive = _verified_archive(fold, found or find_archives(data_dir), part, kind="trainval")
        try:
            _import_archive(archive, fold, data_dir, repo_root)
        finally:
            part.unlink(missing_ok=True)
    return fold_dir


def prepare_test_fold(
    fold: int, cfg: dict[str, Any], data_dir: Path, repo_root: Path, found: Found | None = None
) -> Path:
    fold_dir = data_dir / f"fold_{fold}"
    if test_fold_ready(fold_dir, fold):
        return fold_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(data_dir / f".fold_{fold}.lock", f"Another process is preparing fold {fold}; waiting..."):
        if test_fold_ready(fold_dir, fold):
            return fold_dir
        part = data_dir / f".fold_{fold}_test.tar.part"
        archive = _verified_archive(fold, found or find_archives(data_dir), part, kind="test")
        try:
            _import_test_archive(archive, fold, data_dir, repo_root)
        finally:
            part.unlink(missing_ok=True)
    return fold_dir


def prepare_folds(
    folds: list[int],
    cfg: dict[str, Any],
    data_dir: Path,
    repo_root: Path,
    extra: Path | None,
    skip_test: bool = False,
) -> None:
    pending_tv = [k for k in folds if not fold_ready(data_dir / f"fold_{k}", k)]
    local_tv = [k for k in pending_tv if not has_url(cfg, k)]
    pending_te = [] if skip_test else [k for k in folds if not test_fold_ready(data_dir / f"fold_{k}", k)]
    found = find_archives(data_dir, extra) if (local_tv or pending_te) else Found()
    sizes: dict[tuple[str, int], int] = {}
    for s in found.sources:
        if (s.kind == "trainval" and s.fold in local_tv) or (s.kind == "test" and s.fold in pending_te):
            sizes[(s.kind, s.fold)] = s.size
    if sizes:
        data_dir.mkdir(parents=True, exist_ok=True)
        _require_disk(data_dir, UNPACK_RATIO * sum(sizes.values()))
    missing, problems = [], []
    for fold in folds:
        fold_dir = data_dir / f"fold_{fold}"
        try:
            prepare_fold(fold, cfg, data_dir, repo_root, found)
        except MissingDataError:
            missing.append(fold)
            continue
        except (DownloadError, ValueError) as exc:
            problems.append(f"Fold {fold}: {exc}")
            continue
        has_test = False
        if not skip_test:
            if test_fold_ready(fold_dir, fold):
                has_test = True
            elif any(s.fold == fold and s.kind == "test" for s in found.sources):
                try:
                    prepare_test_fold(fold, cfg, data_dir, repo_root, found)
                    has_test = True
                except (DownloadError, ValueError) as exc:
                    problems.append(f"Fold {fold} (test): {exc}")
                    continue
        label = "trainval + test" if has_test else "trainval"
        print(f"READY: fold {fold} ({label})", flush=True)
    if missing:
        problems.append(missing_message(missing, found.notes))
    if problems:
        raise DownloadError("\n".join(problems))


def main(argv: list[str] | None = None, repo_root: Path | None = None) -> int:
    ap = argparse.ArgumentParser(description="Find, verify, and unpack downloaded fold data archives.")
    ap.add_argument("--fold", type=int, choices=range(5), help="prepare a single fold instead of all 5")
    ap.add_argument("--source", type=Path, help="directory, zip, or tar containing downloaded data")
    ap.add_argument("--config")
    ap.add_argument("--data-dir")
    ap.add_argument("--skip-test", action="store_true", help="skip unpacking fold_<k>_test.tar archives")
    args = ap.parse_args(argv)
    root = Path(repo_root or Path(__file__).resolve().parent.parent)
    awake = keep_awake()
    try:
        cfg = load_config(args.config, root)
        data_dir = resolve_dir("data_dir", args.data_dir, cfg, root)
        extra = args.source.expanduser().resolve() if args.source else None
        target_folds = list(range(5)) if args.fold is None else [args.fold]
        prepare_folds(target_folds, cfg, data_dir, root, extra, skip_test=bool(args.skip_test))
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Stopped. Re-run the command to resume.", file=sys.stderr)
        return 130
    finally:
        if awake is not None:
            awake.terminate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
