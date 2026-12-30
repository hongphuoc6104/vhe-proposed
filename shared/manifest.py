import hashlib
import json
from pathlib import Path
from typing import Any

from shared.atomic_io import atomic_write_json, sha256_file

CODE_DIRS = ("model_pkg", "shared")
IMMUTABLE_TOP_KEYS = ("fold", "seed", "model_family", "data_sha256")


class SettingsChangedError(ValueError):
    pass


def _digest(entries: dict[str, str]) -> str:
    text = "".join(f"{name}\0{value}\n" for name, value in sorted(entries.items()))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_code_hash(repo_root: Path | str) -> str:
    root = Path(repo_root)
    files = [p for d in CODE_DIRS for p in (root / d).rglob("*.py")]
    return _digest({p.relative_to(root).as_posix(): sha256_file(p) for p in files})


def compute_data_hash(fold_dir: Path | str, fold: int) -> str:
    ready = json.loads((Path(fold_dir) / f"fold_{fold}_ready.json").read_text(encoding="utf-8"))
    return _digest(ready["files"])


def _strict_equal(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if isinstance(a, bool) or isinstance(b, bool):
                return False
            return a == b
        return False
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_strict_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(_strict_equal(x, y) for x, y in zip(a, b))
    return a == b


def _diff_values(expected: Any, candidate: Any, prefix: str, out: list[str]) -> None:
    if isinstance(expected, dict) and isinstance(candidate, dict):
        all_keys = sorted(set(expected.keys()) | set(candidate.keys()))
        for key in all_keys:
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in expected:
                out.append(f"Phát hiện khóa lạ '{path}'={candidate[key]!r} không có trong giao thức đóng băng.")
            elif key not in candidate:
                out.append(f"Thiếu khóa bắt buộc '{path}' (mong đợi {expected[key]!r}).")
            else:
                _diff_values(expected[key], candidate[key], path, out)
        return
    if not _strict_equal(expected, candidate):
        out.append(
            f"Thiết lập '{prefix}' khác giá trị đóng băng: mong đợi {expected!r}, nhận {candidate!r}."
        )


def validate_protocol_lock(expected_protocol: dict[str, Any], candidate_settings: dict[str, Any]) -> list[str]:
    if not isinstance(expected_protocol, dict) or not isinstance(candidate_settings, dict):
        return ["Cấu hình giao thức phải là đối tượng JSON."]
    mismatches: list[str] = []
    _diff_values(expected_protocol, candidate_settings, "", mismatches)
    return mismatches


def write_or_verify_run_manifest(
    run_dir: Path | str, manifest: dict[str, Any], finished: bool = False
) -> tuple[dict[str, Any], bool]:
    path = Path(run_dir) / "run_manifest.json"
    session = {"code_sha256": manifest["code_sha256"], "environment": manifest.get("environment")}
    if not path.exists():
        created = {**manifest, "sessions": [session]}
        atomic_write_json(path, created)
        return created, True
    existing = json.loads(path.read_text(encoding="utf-8"))
    errors = [
        f"'{key}' đã đổi so với lần chạy trước."
        for key in IMMUTABLE_TOP_KEYS
        if not _strict_equal(existing.get(key), manifest[key])
    ]
    errors += validate_protocol_lock(existing.get("protocol_settings", {}), manifest["protocol_settings"])
    if errors:
        raise SettingsChangedError(
            "Không chạy tiếp vì dữ liệu hoặc thiết lập khác với lần chạy trước của fold này: " + " ".join(errors)
        )
    if finished:
        return existing, False
    if existing["code_sha256"] != manifest["code_sha256"]:
        raise SettingsChangedError(
            f"Không chạy tiếp vì mã nguồn đã đổi khi fold {manifest['fold']} đang train dở. Hãy khôi phục mã cũ rồi chạy lại, "
            f"hoặc chuyển thư mục fold_{manifest['fold']} trong runs đi nơi khác để train lại fold này từ đầu."
        )
    if existing["sessions"][-1] != session:
        existing["sessions"].append(session)
        atomic_write_json(path, existing)
    return existing, False
