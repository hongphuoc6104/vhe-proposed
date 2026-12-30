import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
SHARED_DIR = "../vhe-data"
DEFAULT_DIRS = {
    "data_dir": SHARED_DIR,
    "runs_dir": "./runs",
    "weights_dir": "./weights",
    "results_dir": "./results",
}


def find_config(config_path: Path | str | None, repo_root: Path) -> Path | None:
    if config_path:
        path = Path(config_path)
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy tệp cấu hình '{path}'.")
        return path
    for path in (repo_root / "config.json", repo_root / SHARED_DIR / "config.json"):
        if path.is_file():
            return path
    return None


def load_config(config_path: Path | str | None, repo_root: Path) -> dict[str, Any]:
    path = find_config(config_path, repo_root)
    if path is None:
        return {}
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Tệp cấu hình '{path.name}' không phải JSON hợp lệ: {exc}") from exc
    if not isinstance(cfg, dict):
        raise ValueError(f"Tệp cấu hình '{path.name}' phải là đối tượng JSON.")
    return cfg


def resolve_dir(name: str, override: Path | str | None, cfg: dict[str, Any], repo_root: Path) -> Path:
    raw = Path(override or cfg.get(name) or DEFAULT_DIRS[name]).expanduser()
    return (raw if raw.is_absolute() else Path(repo_root) / raw).resolve()


def has_url(cfg: dict[str, Any], fold: int) -> bool:
    table = cfg.get("fold_urls")
    value = table.get(str(fold)) if isinstance(table, dict) else None
    return isinstance(value, str) and bool(value.strip()) and "REPLACE_WITH_" not in value


def _entry(cfg: dict[str, Any], key: str, fold: int) -> str:
    table = cfg.get(key)
    value = table.get(str(fold)) if isinstance(table, dict) else None
    if not isinstance(value, str) or not value.strip() or "REPLACE_WITH_" in value:
        raise ValueError(f"Chưa có '{key}' cho fold {fold} trong config.json.")
    return value.strip()


def fold_sha256(cfg: dict[str, Any], fold: int) -> str:
    value = _entry(cfg, "fold_sha256", fold).lower()
    if not HEX64_RE.match(value):
        raise ValueError(f"Mã SHA-256 của fold {fold} trong config.json phải có 64 ký tự hex.")
    return value


def fold_url(cfg: dict[str, Any], fold: int) -> str:
    url = _entry(cfg, "fold_urls", fold)
    parsed = urlparse(url)
    local = parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost")
    if not parsed.hostname or (parsed.scheme != "https" and not local):
        raise ValueError(f"Địa chỉ tải của fold {fold} phải bắt đầu bằng https://.")
    return url
