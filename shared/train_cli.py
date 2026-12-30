import argparse
import fcntl
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any

from shared.atomic_io import atomic_write_json
from shared.config_io import load_config, resolve_dir
from shared.env_check import check_environment, keep_awake
from shared.manifest import compute_code_hash, compute_data_hash, write_or_verify_run_manifest
from shared.tai_du_lieu import prepare_fold

ACCEPT_VERSIONS = "--chap-nhan-phien-ban"


def load_adapter() -> Any:
    return importlib.import_module("model_pkg.adapter")


def environment_or_error(root: Path, spec: dict[str, Any], disk_path: Path, accept_versions: bool) -> dict[str, Any]:
    env = check_environment(root, spec, disk_path)
    errors = list(env["hardware_errors"])
    if env["version_errors"] and accept_versions:
        for message in env["version_errors"]:
            print(f"CẢNH BÁO: {message}")
    elif env["version_errors"]:
        errors += env["version_errors"]
        errors.append(f"Nếu bắt buộc phải dùng phiên bản khác, thêm {ACCEPT_VERSIONS}; phiên bản thật sẽ được ghi lại.")
    if errors:
        raise RuntimeError("\n".join(errors))
    return env


def is_done(run_dir: Path, manifest: dict[str, Any]) -> bool:
    path = run_dir / "TRAIN_DONE.json"
    if not path.is_file():
        return False
    done = json.loads(path.read_text(encoding="utf-8"))
    return done["data_sha256"] == manifest["data_sha256"] and all(
        (run_dir / name).is_file() for name in done["milestone_files"]
    )


def train_fold(fold: int, adapter: Any, root: Path, cfg: dict[str, Any], dirs: dict[str, Path], accept_versions: bool) -> None:
    spec = adapter.get_model_spec()
    protocol = adapter.get_protocol_config(fold=fold)
    if (protocol["fold"], protocol["seed"], protocol["crop"]) != (fold, 2026 + fold, 384):
        raise RuntimeError("Thiết lập của mô hình không khớp giao thức đã khóa.")
    env = environment_or_error(root, spec, dirs["runs_dir"], accept_versions)
    data_dir = prepare_fold(fold, cfg, dirs["data_dir"], root)
    run_dir = dirs["runs_dir"] / f"fold_{fold}"
    run_dir.mkdir(parents=True, exist_ok=True)

    with open(run_dir / ".lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Fold {fold} đang được train ở một cửa sổ khác.") from exc
        manifest = {
            "package_name": spec["package_name"],
            "model_family": spec["model_family"],
            "fold": fold,
            "seed": protocol["seed"],
            "precision": spec["precision"],
            "protocol_settings": protocol,
            "data_sha256": compute_data_hash(data_dir, fold),
            "code_sha256": compute_code_hash(root),
            "environment": {
                "packages": env["packages"],
                **{k: env["machine"][k] for k in ("system", "macos", "chip", "device", "gpu_name", "python")},
            },
        }
        write_or_verify_run_manifest(run_dir, manifest)
        if is_done(run_dir, manifest):
            print(f"ĐẠT: fold {fold} đã train xong từ trước.")
            return
        pre = adapter.preflight_check(repo_root=root, weights_dir=dirs["weights_dir"], device="auto")
        for message in pre["messages"]:
            print(message)
        if not pre["ok"]:
            raise RuntimeError("Kiểm tra mô hình không đạt, chưa train.")
        result = adapter.run_training(
            fold=fold, data_dir=data_dir, run_dir=run_dir, weights_dir=dirs["weights_dir"], device_str="auto"
        )
        if not result["completed"]:
            raise RuntimeError(f"Fold {fold} dừng sớm ở bước {result['final_step']}.")
        keys = ("final_step", "total_steps", "sec_per_step", "peak_vram_gb", "milestone_files", "last_losses")
        atomic_write_json(
            run_dir / "TRAIN_DONE.json",
            {
                **{k: manifest[k] for k in ("package_name", "model_family", "fold", "seed", "data_sha256", "code_sha256")},
                **{k: result[k] for k in keys},
                "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
        )
    print(f"HOÀN TẤT: fold {fold}, {result['final_step']}/{result['total_steps']} bước.")


def main(argv: list[str] | None = None, adapter: Any = None, repo_root: Path | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train một fold; chạy lại cùng lệnh để tiếp tục.", allow_abbrev=False)
    ap.add_argument("--fold", type=int, required=True, choices=range(5))
    ap.add_argument("--config")
    for name in ("data", "runs", "weights"):
        ap.add_argument(f"--{name}-dir")
    ap.add_argument(ACCEPT_VERSIONS, action="store_true", dest="accept_versions")
    args, unknown = ap.parse_known_args(argv)
    if unknown:
        print(f"LỖI: không nhận tùy chọn {unknown[0]}. Thiết lập train đã khóa.", file=sys.stderr)
        return 2
    root = Path(repo_root or Path(__file__).resolve().parent.parent)
    awake = keep_awake()
    try:
        cfg = load_config(args.config, root)
        dirs = {n: resolve_dir(n, getattr(args, n), cfg, root) for n in ("data_dir", "runs_dir", "weights_dir")}
        train_fold(args.fold, adapter or load_adapter(), root, cfg, dirs, args.accept_versions)
    except KeyboardInterrupt:
        print("ĐÃ DỪNG theo yêu cầu. Chạy lại cùng lệnh để tiếp tục.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, ArithmeticError) as exc:
        print(f"LỖI fold {args.fold}: {exc}", file=sys.stderr)
        return 1
    finally:
        if awake is not None:
            awake.terminate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
