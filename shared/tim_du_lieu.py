import os
import re
import zipfile
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

FOLDER = "Virtual_HE_GI"
SUMS = "SHA256SUMS.txt"
COPY = r"(?:[ _-]*\(?\d+\)?)?"
TAR_RE = re.compile(rf"^fold_([0-4])_trainval{COPY}\.tar$")
SUMS_RE = re.compile(rf"^SHA256SUMS{COPY}\.txt$")
LINE_RE = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(?:.*/)?fold_([0-4])_trainval\.tar\s*$")
UNFINISHED_RE = re.compile(
    rf"^(?:.*{FOLDER}.*|fold_[0-4]_trainval.*|Unconfirmed .*)\.(?:crdownload|part|partial|download)$"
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

    @property
    def container(self) -> Path:
        return self.path if self.member else self.path.parent


@dataclass
class Found:
    sources: list[Source] = field(default_factory=list)
    lists: dict[Path, dict[int, set[str]]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def digests(self, source: Source) -> set[str]:
        beside = self.lists.get(source.container, {}).get(source.fold)
        if beside:
            return beside
        return {d for table in self.lists.values() for d in table.get(source.fold, ())}

    def add_list(self, container: Path, data: bytes) -> None:
        table = self.lists.setdefault(container, {})
        for line in data.decode("utf-8", errors="replace").splitlines():
            if match := LINE_RE.match(line):
                table.setdefault(int(match.group(2)), set()).add(match.group(1).lower())


def _scan_zip(path: Path, found: Found) -> None:
    try:
        with zipfile.ZipFile(path) as zf:
            for info in zf.infolist():
                name = info.filename.rsplit("/", 1)[-1]
                if match := TAR_RE.match(name):
                    found.sources.append(Source(int(match.group(1)), path, info.filename, info.file_size))
                elif SUMS_RE.match(name) and info.file_size <= MAX_SUMS_BYTES:
                    found.add_list(path, zf.read(info))
    except (zipfile.BadZipFile, OSError, RuntimeError, NotImplementedError, EOFError):
        found.notes.append(f"Không đọc được {path.name}: tệp zip hỏng hoặc chưa tải xong, hãy tải lại tệp này.")


def _scan_file(path: Path, any_zip: bool, found: Found) -> None:
    name = path.name
    try:
        if match := TAR_RE.match(name):
            found.sources.append(Source(int(match.group(1)), path, None, path.stat().st_size))
        elif SUMS_RE.match(name) and path.stat().st_size <= MAX_SUMS_BYTES:
            found.add_list(path.parent, path.read_bytes())
        elif path.suffix.lower() == ".zip" and (any_zip or name.startswith(FOLDER)):
            _scan_zip(path, found)
    except OSError:
        found.notes.append(f"Không đọc được {name}. Nếu tệp chỉ nằm trên đám mây, hãy chọn tải về máy trong Finder.")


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
                found.notes.append(f"Không có quyền đọc thư mục {folder.name}. Hãy cho phép Terminal đọc, hoặc dùng --tu.")
            continue
        for path in entries:
            if UNFINISHED_RE.match(path.name):
                found.notes.append(f"Bỏ qua {path.name}: tệp đang tải dở, hãy đợi tải xong rồi chạy lại.")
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
            raise FileNotFoundError(f"Không có tệp hoặc thư mục: {extra}")
    _scan_folder(data_dir, 1, True, True, found, seen)
    _scan_folder(Path.home() / "Downloads", 2, False, True, found, seen)
    for drive in sorted((Path.home() / "Library" / "CloudStorage").glob("GoogleDrive-*")):
        _scan_folder(drive, CLOUD_DEPTH, False, False, found, seen)
    return found


def missing_message(folds: list[int], notes: list[str]) -> str:
    names = ", ".join(f"fold_{k}_trainval.tar" for k in folds)
    lines = [
        f"THIẾU DỮ LIỆU của fold {', '.join(map(str, folds))} (cần tệp {names}).",
        f"  1. Mở Google Drive bằng đúng tài khoản Google đã nhận chia sẻ, vào Được chia sẻ với tôi, mở thư mục {FOLDER}.",
        f"  2. Tải cả thư mục về, gồm cả {SUMS}. Google có thể tách thành nhiều tệp zip: tải hết, không cần giải nén.",
        "  3. Đợi tải xong rồi chạy lại đúng lệnh vừa chạy.",
        "  Nếu tệp không nằm trong Downloads: python tai_du_lieu.py --tu ĐƯỜNG_DẪN_THƯ_MỤC",
    ]
    return "\n".join(lines + [f"  Lưu ý: {note}" for note in dict.fromkeys(notes)])
