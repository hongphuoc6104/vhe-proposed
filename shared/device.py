import contextlib
import os
import random
import resource
import sys

import numpy as np
import torch


def _kind(device):
    return torch.device(device).type


def has_mps():
    backend = getattr(torch.backends, "mps", None)
    return bool(backend is not None and backend.is_built() and backend.is_available())


def pick_device(allow_cpu=False):
    if torch.cuda.is_available():
        return torch.device("cuda")
    if has_mps():
        return torch.device("mps")
    if allow_cpu:
        return torch.device("cpu")
    raise RuntimeError(
        "Không tìm thấy GPU (CUDA hoặc Apple MPS). Trên máy Mac: dùng Python bản arm64, không chạy qua Rosetta."
    )


def seed_all(seed, device):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    kind = _kind(device)
    if kind == "cuda":
        torch.cuda.manual_seed_all(seed)
    elif kind == "mps":
        torch.mps.manual_seed(seed)


def rng_state(device):
    kind = _kind(device)
    state = {
        "device_type": kind,
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "accelerator": None,
    }
    if kind == "cuda":
        state["accelerator"] = torch.cuda.get_rng_state(device)
    elif kind == "mps":
        state["accelerator"] = torch.mps.get_rng_state()
    return state


def _as_tuple(value):
    if isinstance(value, (list, tuple)):
        return tuple(_as_tuple(v) for v in value)
    return value


def set_rng_state(state, device):
    kind = _kind(device)
    if state["device_type"] != kind:
        raise RuntimeError(
            "Checkpoint được lưu trên thiết bị %s nhưng đang chạy trên %s: không tiếp tục giữa chừng trên loại thiết bị khác."
            % (state["device_type"], kind)
        )
    random.setstate(_as_tuple(state["python"]))
    np.random.set_state(tuple(state["numpy"]))
    torch.set_rng_state(state["torch"].cpu())
    if kind == "cuda":
        torch.cuda.set_rng_state(state["accelerator"].cpu(), device)
    elif kind == "mps":
        torch.mps.set_rng_state(state["accelerator"].cpu())


_mps_peak = {"bytes": 0}


def _mps_sample():
    now = max(torch.mps.current_allocated_memory(), torch.mps.driver_allocated_memory())
    _mps_peak["bytes"] = max(_mps_peak["bytes"], int(now))
    return _mps_peak["bytes"]


def peak_memory_gb(device):
    kind = _kind(device)
    if kind == "cuda":
        return torch.cuda.max_memory_reserved(device) / 1024 ** 3
    if kind == "mps":
        return _mps_sample() / 1024 ** 3
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 1024 ** 3 if sys.platform == "darwin" else rss / 1024 ** 2


def reset_peak_memory(device):
    kind = _kind(device)
    if kind == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    elif kind == "mps":
        _mps_peak["bytes"] = 0


def synchronize(device):
    kind = _kind(device)
    if kind == "cuda":
        torch.cuda.synchronize(device)
    elif kind == "mps":
        torch.mps.synchronize()
        _mps_sample()


def empty_cache(device):
    kind = _kind(device)
    if kind == "cuda":
        torch.cuda.empty_cache()
    elif kind == "mps":
        _mps_sample()
        torch.mps.empty_cache()


def autocast(device, dtype, enabled):
    if not enabled:
        return contextlib.nullcontext()
    return torch.autocast(device_type=_kind(device), dtype=dtype, enabled=True)


def mps_fallback_enabled():
    return os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") not in ("", "0")
