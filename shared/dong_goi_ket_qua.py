import argparse
import importlib
import io
import json
import os
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

from shared.atomic_io import sha256_file, write_sha256_sidecar
from shared.config_io import load_config, resolve_dir
from shared.kiem_ro_ri_goi import is_forbidden_test_relpath

EXCLUDED_DIR_PARTS = {"data", "weights", "10x_test", ".git", "__pycache__", ".pytest_cache"}
EXCLUDED_FILENAMES = {"config.json", ".env"}
EXCLUDED_NAME_TOKENS = ("token", "credential", "secret")


def is_excluded_arcname(arcname: str) -> bool:
    norm = arcname.replace("\\", "/").lstrip("./")
    if is_forbidden_test_relpath(norm):
        return True
    parts = [p.lower() for p in norm.split("/") if p]
    for part in parts[:-1]:
        if part in EXCLUDED_DIR_PARTS:
            return True
    fname = parts[-1] if parts else ""
    if fname in EXCLUDED_FILENAMES or fname.endswith(".env"):
        return True
    if any(tok in fname for tok in EXCLUDED_NAME_TOKENS):
        return True
    return False


def _add_bytes_to_tar(tf: tarfile.TarFile, arcname: str, data: bytes) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(data)
    info.mtime = int(time.time())
    info.mode = 0o644
    tf.addfile(info, io.BytesIO(data))


def missing_results(run_dir: Path) -> list[str]:
    done = run_dir / "TRAIN_DONE.json"
    if not done.is_file():
        return ["TRAIN_DONE.json (fold chưa train xong)"]
    names = json.loads(done.read_text(encoding="utf-8")).get("milestone_files")
    if not names:
        return ["danh sách trọng số trong TRAIN_DONE.json"]
    return [name for name in ["run_manifest.json", *names] if not (run_dir / name).is_file()]


def bundle_fold_results(
    fold: int,
    adapter: Any,
    repo_root: Path,
    runs_dir: Path,
    results_dir: Path,
    include_latest: bool = False,
    allow_partial: bool = False,
) -> dict[str, Any]:
    spec = adapter.get_model_spec()
    pkg_name = str(spec["package_name"])
    model_family = str(spec["model_family"])
    run_dir = (runs_dir / f"fold_{fold}").resolve()
    logs_dir = (repo_root / "logs").resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục kết quả huấn luyện: {run_dir}")

    missing = missing_results(run_dir)
    if missing and not allow_partial:
        raise RuntimeError(
            f"Fold {fold} chưa đủ kết quả, thiếu: {', '.join(missing)}. Hãy train xong fold này rồi đóng gói lại. "
            "Nếu nhóm yêu cầu gửi phần đang dở, thêm --chua-xong."
        )

    candidates: list[tuple[Path, str]] = []
    warnings: list[str] = []

    raw_artifacts = list(adapter.list_return_artifacts(run_dir, include_latest=include_latest))
    for extra in (run_dir / "run_manifest.json", run_dir / "TRAIN_DONE.json"):
        if extra.is_file():
            raw_artifacts.append(extra)

    log_file = logs_dir / f"kiem_tra.json"
    if log_file.is_file():
        raw_artifacts.append(log_file)

    seen_arcnames: set[str] = set()
    for p in raw_artifacts:
        cand = Path(p)
        if cand.is_symlink() or not cand.is_file():
            continue
        cand_resolved = cand.resolve()
        arcname: str | None = None
        try:
            rel_run = cand_resolved.relative_to(run_dir).as_posix()
            arcname = f"fold_{fold}/{rel_run}"
        except ValueError:
            try:
                rel_log = cand_resolved.relative_to(logs_dir).as_posix()
                arcname = f"logs/{rel_log}"
            except ValueError:
                warnings.append(f"Bỏ qua tệp nằm ngoài thư mục chạy/log: {cand.name}")
                continue
        if is_excluded_arcname(arcname):
            warnings.append(f"Đã loại bỏ tệp bị cấm khỏi gói kết quả: {arcname}")
            continue
        if arcname in seen_arcnames:
            continue
        seen_arcnames.add(arcname)
        candidates.append((cand_resolved, arcname))

    candidates.sort(key=lambda item: item[1])
    if not candidates:
        raise ValueError(f"Không có tệp hợp lệ nào để đóng gói trong {run_dir}.")

    file_records: list[dict[str, Any]] = []
    sha_lines: list[str] = []
    for fpath, arcname in candidates:
        digest = sha256_file(fpath)
        size_bytes = int(fpath.stat().st_size)
        file_records.append(
            {
                "path": arcname,
                "size_bytes": size_bytes,
                "sha256": digest,
            }
        )
        sha_lines.append(f"{digest}  {arcname}")

    sha_text = ("\n".join(sha_lines) + "\n").encode("utf-8")
    manifest_payload = {
        "package_name": pkg_name,
        "model_family": model_family,
        "fold": int(fold),
        "include_latest": bool(include_latest),
        "missing": missing,
        "file_count": len(file_records),
        "files": file_records,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    manifest_bytes = (json.dumps(manifest_payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")

    results_dir.mkdir(parents=True, exist_ok=True)
    archive_name = f"{pkg_name}_fold{fold}_{'chua_xong' if missing else 'ket_qua'}.tar.gz"
    archive_path = results_dir / archive_name

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(results_dir),
            prefix=f".{archive_name}.",
            suffix=".tmp",
            delete=False,
        ) as raw_f:
            tmp_path = Path(raw_f.name)
            with tarfile.open(fileobj=raw_f, mode="w:gz") as tf:
                for fpath, arcname in candidates:
                    tf.add(str(fpath), arcname=arcname, recursive=False)
                _add_bytes_to_tar(tf, "SHA256SUMS.txt", sha_text)
                _add_bytes_to_tar(tf, "bundle_manifest.json", manifest_bytes)
            raw_f.flush()
            os.fsync(raw_f.fileno())
        os.replace(str(tmp_path), str(archive_path))
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    archive_sha = sha256_file(archive_path)
    sidecar_path = write_sha256_sidecar(archive_path, digest=archive_sha)
    size_bytes = int(archive_path.stat().st_size)

    return {
        "ok": True,
        "archive_path": str(archive_path),
        "sidecar_path": str(sidecar_path),
        "archive_sha256": archive_sha,
        "file_count": len(file_records),
        "size_bytes": size_bytes,
        "warnings": warnings,
        "missing": missing,
    }


def main(
    argv: list[str] | None = None,
    adapter: Any = None,
    repo_root: Path | None = None,
) -> int:
    ap = argparse.ArgumentParser(description="Đóng gói kết quả huấn luyện một fold để gửi trả.")
    ap.add_argument("--fold", type=int, required=True, choices=[0, 1, 2, 3, 4])
    ap.add_argument("--config")
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--include-latest", action="store_true")
    ap.add_argument("--chua-xong", action="store_true", help="đóng gói cả khi fold chưa train xong")
    args = ap.parse_args(argv)

    root = Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parent.parent
    if adapter is None:
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        adapter = importlib.import_module("model_pkg.adapter")

    try:
        cfg = load_config(args.config, root)
        runs_dir = resolve_dir("runs_dir", args.runs_dir, cfg, root)
        results_dir = resolve_dir("results_dir", args.results_dir, cfg, root)
        res = bundle_fold_results(
            fold=args.fold,
            adapter=adapter,
            repo_root=root,
            runs_dir=runs_dir,
            results_dir=results_dir,
            include_latest=bool(args.include_latest),
            allow_partial=args.chua_xong,
        )
        for w in res["warnings"]:
            print(f"CẢNH BÁO: {w}")
        size_mb = float(res["size_bytes"]) / (1024.0 * 1024.0)
        if res["missing"]:
            print(f"ĐÃ ĐÓNG GÓI PHẦN DỞ DANG CỦA FOLD {args.fold}, CÒN THIẾU: {', '.join(res['missing'])}")
        else:
            print("ĐÃ ĐÓNG GÓI KẾT QUẢ THÀNH CÔNG")
        print(f"  Tệp nén : {res['archive_path']}")
        print(f"  Sidecar : {res['sidecar_path']}")
        print(f"  Số tệp  : {res['file_count']} (+ SHA256SUMS.txt, bundle_manifest.json)")
        print(f"  Kích thước: {res['size_bytes']} byte ({size_mb:.2f} MiB)")
        print(f"  SHA-256 : {res['archive_sha256']}")
        return 0
    except Exception as exc:
        print(f"LỖI ĐÓNG GÓI: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
