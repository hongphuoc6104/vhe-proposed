import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

from shared.device import has_mps, mps_fallback_enabled

GIB = 1024 ** 3


def _sysctl(name: str) -> str:
    res = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, check=False)
    return res.stdout.strip()


def ram_gb() -> float:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / GIB


def free_disk_gb(path: Path | str) -> float:
    p = Path(path).resolve()
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free / GIB


def available_ram_gb() -> float:
    if sys.platform != "darwin":
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES") / GIB
    text = subprocess.run(["vm_stat"], capture_output=True, text=True, check=False).stdout
    pages = re.findall(r"Pages (?:free|inactive|speculative|purgeable):\s+(\d+)", text)
    return sum(map(int, pages)) * os.sysconf("SC_PAGE_SIZE") / GIB


def machine_info(disk_path: Path | str) -> dict[str, Any]:
    info: dict[str, Any] = {
        "system": platform.system(),
        "arch": platform.machine(),
        "macos": platform.mac_ver()[0] or None,
        "chip": _sysctl("machdep.cpu.brand_string") if sys.platform == "darwin" else platform.machine(),
        "cpu_count": os.cpu_count(),
        "ram_gb": round(ram_gb(), 1),
        "available_ram_gb": round(available_ram_gb(), 1),
        "free_disk_gb": round(free_disk_gb(disk_path), 1),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "device": "cpu",
        "gpu_name": None,
        "gpu_memory_gb": 0.0,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(device="cuda", gpu_name=props.name, gpu_memory_gb=round(props.total_memory / GIB, 1))
    elif has_mps():
        limit = torch.mps.recommended_max_memory() / GIB
        info.update(device="mps", gpu_name=info["chip"], gpu_memory_gb=round(limit, 1))
    return info


def package_versions(env_spec: dict[str, Any]) -> dict[str, str | None]:
    found: dict[str, str | None] = {}
    for name in env_spec["packages"]:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = None
    return found


def version_errors(env_spec: dict[str, Any], python: str, found: dict[str, str | None]) -> list[str]:
    errors = []
    if ".".join(python.split(".")[:2]) != env_spec["python"]:
        errors.append(f"Python đang dùng là {python}, cần {env_spec['python']}.x. Hãy tạo lại môi trường ảo bằng python{env_spec['python']}.")
    wrong = [
        f"{name} cần {want}, đang có {found.get(name) or 'chưa cài'}"
        for name, want in env_spec["packages"].items()
        if (found.get(name) or "").split("+")[0] != want
    ]
    if wrong:
        errors.append("Sai phiên bản thư viện: " + "; ".join(wrong) + ". Hãy chạy: python -m pip install -r requirements.lock")
    return errors


def _version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in text.split(".")[:2])


def hardware_errors(info: dict[str, Any], spec: dict[str, Any], min_macos: str) -> list[str]:
    errors = []
    if info["system"] == "Darwin":
        if info["arch"] != "arm64":
            errors.append("Python đang chạy qua Rosetta (x86_64). Hãy cài Python bản arm64 rồi tạo lại môi trường ảo.")
        if info["macos"] and _version_tuple(info["macos"]) < _version_tuple(min_macos):
            errors.append(f"macOS {info['macos']} quá cũ, cần macOS {min_macos} trở lên.")
    if info["device"] == "cpu":
        errors.append("Không tìm thấy GPU (Apple MPS hoặc CUDA). Không train bằng CPU.")
    elif info["gpu_memory_gb"] < float(spec.get("min_vram_gb_default") or 0):
        errors.append(
            f"Bộ nhớ GPU dùng được là {info['gpu_memory_gb']} GB, mô hình cần {spec['min_vram_gb_default']} GB. "
            "Không giảm batch size; cần máy nhiều bộ nhớ hơn."
        )
    if info["free_disk_gb"] < float(spec.get("min_disk_gb") or 0):
        errors.append(f"Đĩa chỉ còn {info['free_disk_gb']} GB trống, cần ít nhất {spec['min_disk_gb']} GB cho kết quả.")
    if mps_fallback_enabled():
        errors.append("Biến PYTORCH_ENABLE_MPS_FALLBACK đang bật. Hãy chạy: unset PYTORCH_ENABLE_MPS_FALLBACK")
    return errors


def check_environment(repo_root: Path, spec: dict[str, Any], disk_path: Path) -> dict[str, Any]:
    env_spec = json.loads((repo_root / "env_spec.json").read_text(encoding="utf-8"))
    info = machine_info(disk_path)
    found = package_versions(env_spec)
    return {
        "machine": info,
        "packages": found,
        "version_errors": version_errors(env_spec, info["python"], found),
        "hardware_errors": hardware_errors(info, spec, env_spec["min_macos"]),
    }


def keep_awake() -> subprocess.Popen | None:
    if sys.platform != "darwin":
        return None
    return subprocess.Popen(["caffeinate", "-i", "-m", "-s", "-w", str(os.getpid())])
