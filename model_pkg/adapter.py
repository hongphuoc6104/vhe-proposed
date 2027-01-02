from pathlib import Path

import torch

from model_pkg.device_check import G_PARAMS, benchmark_part, one_step_tensors
from model_pkg.encoder import WEIGHT_NORM, load_encoder
from model_pkg.fold_runner import FoldRunner
from model_pkg.networks import ResnetGenerator
from model_pkg.protocol import (
    FROZEN,
    MODEL_FAMILY,
    PACKAGE_NAME,
    milestone_names,
    protocol_config,
    settings_for_run,
    total_steps,
)
from shared.device import mps_fallback_enabled, pick_device


def get_model_spec():
    return {
        "package_name": PACKAGE_NAME,
        "model_family": MODEL_FAMILY,
        "supports_grad_ckpt": False,
        "grad_ckpt_proven_equal": False,
        "min_vram_gb_default": 85.0,
        "min_vram_gb_grad_ckpt": None,
        "min_ram_gb": 16.0,
        "min_disk_gb": 10.0,
        "expected_hours_per_fold_a100": 3.5,
        "requires_kaiko": True,
        "precision": FROZEN["precision"],
        "total_steps": total_steps(FROZEN),
        "checkpoint_milestones": milestone_names(FROZEN),
    }


def get_protocol_config(fold, grad_ckpt=0):
    return protocol_config(fold, grad_ckpt)


def resolve_device(device_str):
    if device_str in (None, "", "auto"):
        return pick_device(allow_cpu=False)
    wanted = torch.device(device_str)
    if wanted.type != "cpu" and pick_device(allow_cpu=False).type != wanted.type:
        raise RuntimeError(f"Device {wanted.type} is unavailable on this machine.")
    return wanted


def parity_tensors(device, weights_dir):
    return one_step_tensors(device, load_encoder(weights_dir))


def benchmark_phases(fold, data_dir, work_dir=None, weights_dir=None, device_str="auto"):
    settings = protocol_config(fold)
    device = resolve_device(device_str)
    encoder = load_encoder(weights_dir)
    bank = Path(data_dir) / "10X_full"
    return [benchmark_part(settings, part, device, encoder, bank) for part in settings["parts"]]


def preflight_check(
    repo_root=None,
    weights_dir=None,
    device="auto",
    grad_ckpt=0,
    allow_cpu_test=False,
    skip_kaiko_download=False,
):
    messages = []
    try:
        protocol_config(0, grad_ckpt)
        dev = resolve_device(device)
        if dev.type == "cpu" and not allow_cpu_test:
            raise RuntimeError("CPU training is not allowed.")
        if dev.type == "mps" and mps_fallback_enabled():
            raise RuntimeError(
                "PYTORCH_ENABLE_MPS_FALLBACK is set. Run: unset PYTORCH_ENABLE_MPS_FALLBACK"
            )
        count = sum(p.numel() for p in ResnetGenerator().parameters())
        if count != G_PARAMS:
            raise RuntimeError(f"Generator has {count} parameters, expected {G_PARAMS}.")
        encoder = load_encoder(weights_dir, download=not skip_kaiko_download)
        messages.append(f"Kaiko weights verified (L2 norm {WEIGHT_NORM}).")
    except Exception as exc:
        return {"ok": False, "messages": [*messages, f"ERROR: {exc}"]}
    return {"ok": True, "messages": messages, "device": dev.type}


def run_training(
    fold,
    data_dir,
    run_dir,
    weights_dir=None,
    grad_ckpt=0,
    device_str="auto",
    stop_after_steps=0,
    test_overrides=None,
):
    device = resolve_device(device_str)
    settings = settings_for_run(fold, grad_ckpt, device.type, test_overrides)
    runner = FoldRunner(settings, Path(data_dir) / "10X_full", run_dir, device, load_encoder(weights_dir))
    return runner.run(int(stop_after_steps))


def list_return_artifacts(run_dir, include_latest=False):
    names = [*milestone_names(FROZEN), "log.jsonl", "non_finite.json"]
    for part in FROZEN["parts"]:
        if "lambda_match" in part:
            names.append(f"{part['name']}/critic_{part['export_steps'][-1]:06d}.pt")
    if include_latest:
        names.append("latest.pt")
    return [Path(run_dir) / n for n in names if (Path(run_dir) / n).is_file()]
