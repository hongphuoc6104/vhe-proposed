import os
import re
import zipfile
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

FOLDER = "Virtual_HE_GI"
SUMS = "SHA256SUMS.txt"
COPY = r"(?:[ _-]*\(?\d+\)?)?"
TAR_RE = re.compile(rf"^fold_([0-4])_(trainval|test){COPY}\.tar$")
SUMS_RE = re.compile(rf"^SHA256SUMS{COPY}\.txt$")
LINE_RE = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(?:.*/)?fold_([0-4])_(trainval|test)\.tar\s*$")
UNFINISHED_RE = re.compile(
    rf"^(?:.*{FOLDER}.*|fold_[0-4]_(?:trainval|test).*|Unconfirmed .*)\.(?:crdownload|part|partial|download)$"
)
CLOUD_DEPTH = 5
MAX_FOLDERS = 4000
MAX_SUMS_BYTES = 1024 * 1024


@dataclass(frozen=True)
class Source:
    fold: int
    path: Path
    member: str | None
    size: int
    kind: str = "trainval"

    @property
    def container(self) -> Path:
        return self.path if self.member else self.path.parent


@dataclass
class Found:
    sources: list[Source] = field(default_factory=list)
    lists: dict[Path, dict[tuple[str, int], set[str]]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def digests(self, source: Source) -> set[str]:
        key = (source.kind, source.fold)
        beside = self.lists.get(source.container, {}).get(key)
        if beside:
            return beside
        return {d for table in self.lists.values() for d in table.get(key, ())}

    def add_list(self, container: Path, data: bytes) -> None:
        table = self.lists.setdefault(container, {})
        for line in data.decode("utf-8", errors="replace").splitlines():
            if match := LINE_RE.match(line):
                table.setdefault((match.group(3), int(match.group(2))), set()).add(match.group(1).lower())


def _scan_zip(path: Path, found: Found) -> None:
    try:
        with zipfile.ZipFile(path) as zf:
            for info in zf.infolist():
                name = info.filename.rsplit("/", 1)[-1]
                if match := TAR_RE.match(name):
                    found.sources.append(Source(int(match.group(1)), path, info.filename, info.file_size, match.group(2)))
                elif SUMS_RE.match(name) and info.file_size <= MAX_SUMS_BYTES:
                    found.add_list(path, zf.read(info))
    except (zipfile.BadZipFile, OSError, RuntimeError, NotImplementedError, EOFError):
        found.notes.append(f"Cannot read {path.name}: zip archive is corrupt or incomplete.")


def _scan_file(path: Path, any_zip: bool, found: Found) -> None:
    name = path.name
    try:
        if match := TAR_RE.match(name):
            found.sources.append(Source(int(match.group(1)), path, None, path.stat().st_size, match.group(2)))
        elif SUMS_RE.match(name) and path.stat().st_size <= MAX_SUMS_BYTES:
            found.add_list(path.parent, path.read_bytes())
        elif path.suffix.lower() == ".zip" and (any_zip or name.startswith(FOLDER)):
            _scan_zip(path, found)
    except OSError:
        found.notes.append(f"Cannot read {name}. Ensure cloud-only files are downloaded locally.")


def _scan_folder(root: Path, depth: int, any_zip: bool, only_named: bool, found: Found, seen: set[str]) -> None:
    queue = deque([(root, 0)])
    visited = 0
    while queue and visited < MAX_FOLDERS:
        folder, level = queue.popleft()
        real = os.path.realpath(folder)
        if real in seen:
            continue
        seen.add(real)
        visited += 1
        try:
            entries = sorted(folder.iterdir())
        except OSError:
            if level == 0 and folder.exists():
                found.notes.append(f"Permission denied reading {folder.name}. Grant Terminal access or pass --source.")
            continue
        for path in entries:
            if UNFINISHED_RE.match(path.name):
                found.notes.append(f"Skipped {path.name}: download still in progress.")
            elif path.is_dir():
                if level < depth and (not only_named or level > 0 or path.name.startswith(FOLDER)):
                    queue.append((path, level + 1))
            else:
                _scan_file(path, any_zip, found)


def find_archives(data_dir: Path, extra: Path | None = None) -> Found:
    found, seen = Found(), set()
    if extra is not None:
        if extra.is_dir():
            _scan_folder(extra, 2, True, False, found, seen)
        elif extra.is_file():
            _scan_file(extra, True, found)
            _scan_folder(extra.parent, 0, False, False, found, seen)
        else:
            raise FileNotFoundError(f"Path not found: {extra}")
    _scan_folder(data_dir, 1, True, True, found, seen)
    _scan_folder(Path.home() / "Downloads", 2, False, True, found, seen)
    for drive in sorted((Path.home() / "Library" / "CloudStorage").glob("GoogleDrive-*")):
        _scan_folder(drive, CLOUD_DEPTH, False, False, found, seen)
    return found


def missing_message(folds: list[int], notes: list[str], kind: str = "trainval") -> str:
    names = ", ".join(f"fold_{k}_{kind}.tar" for k in folds)
    lines = [
        f"MISSING {kind.upper()} DATA for fold {', '.join(map(str, folds))} (expected {names}).",
        f"  1. Open Google Drive and download folder {FOLDER}, including {SUMS}.",
        "  2. Split zip archives do not need to be extracted manually.",
        "  3. Re-run the command once downloads finish, or pass: python prepare_data.py --source <PATH>",
    ]
    return "\n".join(lines + [f"  Note: {note}" for note in dict.fromkeys(notes)])
