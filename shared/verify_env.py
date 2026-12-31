import argparse
import gc
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from shared.atomic_io import atomic_write_json
from shared.config_io import load_config, resolve_dir
from shared.device import empty_cache, pick_device
from shared.device_ops import UNUSED_OPERATIONS, check_operations, layer_difference, relative_difference
from shared.env_check import check_environment, keep_awake
from shared.leak_check import check_fold_bank, check_folds_public
from shared.prepare_data import prepare_fold
from shared.synthetic_data import make_bank
from shared.train_cli import ACCEPT_VERSIONS, load_adapter, require_environment

FOUR_MODELS_GB = 170
PARITY_NOTICE = 1e-2
PARITY_LIMIT = 5e-2
LAYER_LIMIT = 1e-1
RESUME_LIMIT = 0.5
MAX_NONDET_BASELINE = 2.5
POOL_KEYS = ("fake_A_pool", "fake_B_pool", "fake_gc_B_pool", "pools")


def _is_pool_image_key(key: str) -> bool:
    parts = key.split("/")
    return "images" in parts and any(part in POOL_KEYS for part in parts)


def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, dict):
        items = value.items()
    elif isinstance(value, (list, tuple)):
        items = enumerate(value)
    else:
        return {prefix: value}
    return {k: v for key, item in items for k, v in flatten(item, f"{prefix}/{key}").items()}


def load_flat(run_dir: Path) -> dict[str, Any]:
    paths = sorted(run_dir.rglob("latest.pt"), key=lambda p: p.stat().st_mtime)
    if not paths:
        raise RuntimeError("Model did not write latest.pt checkpoint.")
    return flatten(torch.load(paths[-1], map_location="cpu", weights_only=False))


def resume_ratio(middle: dict[str, Any], straight: dict[str, Any], resumed: dict[str, Any]) -> float:
    if straight.keys() != resumed.keys():
        raise RuntimeError("Resumed checkpoint keys do not match uninterrupted run.")
    difference = change = 0.0
    for key, a in straight.items():
        b = resumed[key]
        if isinstance(a, torch.Tensor) and a.is_floating_point():
            if not (isinstance(b, torch.Tensor) and b.is_floating_point() and a.shape == b.shape):
                raise RuntimeError(f"Resume state mismatch for tensor: {key}")
            if not (bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all())):
                raise RuntimeError(f"Non-finite value (NaN/Inf) in checkpoint: {key}")
            if _is_pool_image_key(key):
                continue
            difference += float((a.double() - b.double()).square().sum())
            old = middle.get(key)
            if isinstance(old, torch.Tensor) and old.is_floating_point() and old.shape == a.shape:
                change += float((a.double() - old.double()).square().sum())
        elif isinstance(a, (torch.Tensor, np.ndarray)):
            if not isinstance(b, (torch.Tensor, np.ndarray)) or not np.array_equal(np.asarray(a), np.asarray(b)):
                raise RuntimeError(f"Resume state mismatch for array: {key}")
        elif isinstance(a, int):
            if type(b) is not type(a) or a != b:
                raise RuntimeError(f"Resume state mismatch for integer: {key}")
    return math.sqrt(difference / max(change, 1e-30))


def compare_resume(
    middle: dict[str, Any], straight: dict[str, Any], resumed: dict[str, Any], limit: float = RESUME_LIMIT
) -> float:
    ratio = resume_ratio(middle, straight, resumed)
    if not ratio <= limit:
        raise RuntimeError(f"Resume diverged from straight run: ratio {ratio:.2f}, limit {limit:g}.")
    return ratio


def check_parity(adapter: Any, device: torch.device, weights_dir: Path) -> dict[str, float] | None:
    if device.type == "cpu" or not hasattr(adapter, "parity_tensors"):
        return None
    expected = adapter.parity_tensors(torch.device("cpu"), weights_dir)
    actual = adapter.parity_tensors(device, weights_dir)
    if expected.keys() != actual.keys():
        raise RuntimeError(f"Model output keys on {device.type} do not match CPU.")
    gaps, wrong = {}, []
    for name, want in expected.items():
        got, want = actual[name].float().cpu(), want.float().cpu()
        checks = [(name, relative_difference(got, want), PARITY_LIMIT)]
        if want.dim() == 1:
            checks.append((f"{name} (worst layer)", layer_difference(got, want), LAYER_LIMIT))
        for label, gap, limit in checks:
            gaps[label] = gap
            if not gap <= limit:
                wrong.append(f"{label} diff {gap:.1e}, limit {limit:.0e}")
    if wrong:
        raise RuntimeError(f"Model mismatch on {device.type} vs CPU: " + "; ".join(wrong[:8]))
    name = max(gaps, key=gaps.get)
    print(f"  parity ok (max diff {gaps[name]:.1e} at {name})")
    if gaps[name] > PARITY_NOTICE:
        print("  NOTE: difference is within limits but higher than usual; share logs/verify_env.json.")
    return gaps


def trial_training(adapter: Any, fold: int, data_dir: Path, work: Path, weights_dir: Path, device_str: str, steps: int) -> dict[str, Any]:
    def run(name: str, stop: int) -> dict[str, Any]:
        result = adapter.run_training(
            fold=fold, data_dir=data_dir, run_dir=work / name, weights_dir=weights_dir,
            device_str=device_str, stop_after_steps=stop,
        )
        bad = [k for k, v in result["last_losses"].items() if not math.isfinite(v)]
        if result["final_step"] != stop or bad:
            raise RuntimeError(f"Trial run failed: step {result['final_step']}/{stop}, non-finite losses: {bad}")
        gc.collect()
        return result

    straight = run("straight", 2 * steps)
    run("resume", steps)
    middle = load_flat(work / "resume")
    run("resume", 2 * steps)
    straight_flat = load_flat(work / "straight")
    resumed_flat = load_flat(work / "resume")
    ratio = resume_ratio(middle, straight_flat, resumed_flat)
    baseline: float | None = None
    if not ratio <= RESUME_LIMIT:
        if device_str == "cpu":
            raise RuntimeError(f"Resume diverged from straight run: ratio {ratio:.2f}, limit {RESUME_LIMIT:g}.")
        run("straight2", 2 * steps)
        baseline = resume_ratio(middle, straight_flat, load_flat(work / "straight2"))
        limit = max(RESUME_LIMIT, 2.0 * baseline)
        if not (math.isfinite(baseline) and baseline <= MAX_NONDET_BASELINE and ratio <= limit):
            raise RuntimeError(
                f"Resume diverged from straight run: ratio {ratio:.2f}, baseline {baseline:.2f}, limit {limit:.2f}."
            )
    summary: dict[str, Any] = {
        "steps": 2 * steps,
        "sec_per_step": straight["sec_per_step"],
        "total_steps": straight["total_steps"],
        "peak_gpu_gb": straight["peak_vram_gb"],
        "resume_difference": ratio,
        "losses": straight["last_losses"],
    }
    if baseline is not None:
        summary["nondeterminism_baseline"] = baseline
    return summary


def hours_per_fold(adapter: Any, trial: dict[str, Any], **kwargs: Any) -> float:
    if hasattr(adapter, "benchmark_phases"):
        phases = adapter.benchmark_phases(**kwargs)
        trial["phases"] = phases
        trial["peak_gpu_gb"] = max([trial["peak_gpu_gb"], *(p["peak_gb"] for p in phases)])
        return sum(p["steps"] * p["sec_per_step"] for p in phases) / 3600
    return trial["total_steps"] * trial["sec_per_step"] / 3600


def run_checks(args: argparse.Namespace, adapter: Any, root: Path, report: dict[str, Any], work: Path) -> None:
    spec = adapter.get_model_spec()
    cfg = load_config(args.config, root)
    weights_dir = resolve_dir("weights_dir", None, cfg, root)
    report.update(package=spec["package_name"], fold=args.fold, synthetic=args.synthetic, precision=spec["precision"])

    print("[1/5] Environment", flush=True)
    if args.allow_cpu:
        spec = {**spec, "min_vram_gb_default": 0}
        device, device_str = torch.device("cpu"), "cpu"
    else:
        report["environment"] = check_environment(root, spec, root)
        require_environment(report["environment"], args.accept_versions)
        machine = report["environment"]["machine"]
        device, device_str = pick_device(), "auto"
        print(
            f"  {machine['chip']}, macOS {machine['macos']}, RAM {machine['ram_gb']} GB "
            f"(free {machine['available_ram_gb']} GB), GPU {machine['gpu_memory_gb']} GB, "
            f"disk {machine['free_disk_gb']} GB, torch {machine['torch']}"
        )
        if machine["gpu_memory_gb"] < FOUR_MODELS_GB:
            print(f"  WARNING: running all 4 models concurrently requires ~{FOUR_MODELS_GB} GB GPU memory.")

    print(f"[2/5] Operations on {device.type} (float32)", flush=True)
    report["operations"], errors = check_operations(device)
    if errors:
        report["operation_errors"] = errors
        raise RuntimeError("Operation check failed:\n" + "\n".join(errors))

    report["unused_operations"], known = check_operations(device, UNUSED_OPERATIONS)
    for message in known:
        print(f"  info (unused by training): {message}")

    print("[3/5] Model parity vs CPU", flush=True)
    pre = adapter.preflight_check(repo_root=root, weights_dir=weights_dir, device=device_str, allow_cpu_test=args.allow_cpu)
    for message in pre["messages"]:
        print(f"  {message}")
    if not pre["ok"]:
        raise RuntimeError("Model preflight check failed.")
    report["model_difference_from_cpu"] = check_parity(adapter, device, weights_dir)
    empty_cache(device)

    print("[4/5] Data", flush=True)
    ok, errors, folds = check_folds_public(root / "folds_public.json")
    if not ok:
        raise RuntimeError(" ".join(errors))
    if args.synthetic:
        data_dir = make_bank(work / "data", folds, args.fold)
    else:
        data_dir = prepare_fold(args.fold, cfg, resolve_dir("data_dir", None, cfg, root), root)
    ok, errors, summary = check_fold_bank(data_dir, folds, args.fold, allow_partial_patients=args.synthetic)
    report["data"] = summary
    if not ok:
        raise RuntimeError("Data check failed: " + " ".join(errors[:5]))

    print(f"[5/5] Trial training ({2 * args.steps} steps, save/resume check)", flush=True)
    trial = trial_training(adapter, args.fold, data_dir, work, weights_dir, device_str, args.steps)
    report["trial"] = trial
    hours = hours_per_fold(
        adapter, trial, fold=args.fold, data_dir=data_dir, work_dir=work / "bench", weights_dir=weights_dir, device_str=device_str
    )
    report["hours_per_fold"], report["hours_five_folds"] = round(hours, 2), round(5 * hours, 2)
    print(
        f"  {trial['sec_per_step']:.2f} s/step | peak {trial['peak_gpu_gb']:.1f} GB | "
        f"resume diff {trial['resume_difference']:.1e} | est {hours:.1f} h/fold ({5 * hours:.1f} h for 5 folds)"
    )


def clean_text(text: str, root: Path) -> str:
    return text.replace(str(root.parent), "...").replace(str(Path.home()), "~")


def main(argv: list[str] | None = None, adapter: Any = None, repo_root: Path | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify hardware, data integrity, and training resume.", allow_abbrev=False)
    ap.add_argument("--synthetic", action="store_true", help="use synthetic crops instead of real data")
    ap.add_argument("--fold", type=int, default=0, choices=range(5))
    ap.add_argument("--config")
    ap.add_argument("--steps", type=int, default=6, help="half the number of trial steps")
    ap.add_argument(ACCEPT_VERSIONS, action="store_true", dest="accept_versions")
    ap.add_argument("--allow-cpu", action="store_true", help="allow CPU execution for tests only")
    args = ap.parse_args(argv)
    root = Path(repo_root or Path(__file__).resolve().parent.parent)
    work = root / "runs" / "_verify_env"
    report: dict[str, Any] = {"ok": False, "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    awake = keep_awake()
    try:
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        run_checks(args, adapter or load_adapter(), root, report, work)
        report["ok"] = True
    except KeyboardInterrupt:
        report["error"] = "interrupted by user"
    except Exception as exc:
        report["error"] = clean_text(f"{type(exc).__name__}: {exc}", root)
        print(f"FAIL: {exc}", file=sys.stderr)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        atomic_write_json(root / "logs" / "verify_env.json", report)
        if awake is not None:
            awake.terminate()
    print("RESULT: " + ("PASS" if report["ok"] else "FAIL"))
    print("Report: logs/verify_env.json")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
