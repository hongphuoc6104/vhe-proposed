import json
import os

import torch

from model_pkg.protocol import difference
from shared.atomic_io import atomic_torch_save, atomic_write_json, atomic_write_text

LATEST = "latest.pt"
PREVIOUS = "latest_truoc.pt"


def all_finite(value):
    if isinstance(value, torch.Tensor):
        return not value.is_floating_point() or bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(all_finite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(all_finite(v) for v in value)
    return True


def stop_non_finite(run_dir, part, step, detail):
    atomic_write_json(run_dir / "non_finite.json", {"part": part, "step": step, "detail": detail})
    raise FloatingPointError(
        f"DỪNG: xuất hiện NaN/Inf ở {part}, bước {step}: {detail}. "
        f"Checkpoint tốt gần nhất vẫn còn trong {run_dir.name}/{LATEST}. "
        "Không đổi thiết lập; hãy gửi lại log.jsonl và non_finite.json cho nhóm."
    )


def save_latest(run_dir, state):
    latest = run_dir / LATEST
    if latest.is_file():
        os.replace(latest, run_dir / PREVIOUS)
    atomic_torch_save(latest, state)


def load_latest(run_dir, settings):
    errors = []
    for path in (run_dir / LATEST, run_dir / PREVIOUS):
        if not path.is_file():
            continue
        try:
            state = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as exc:
            errors.append(f"{path.name}: {exc}")
            print(f"CẢNH BÁO: không đọc được {path.name}, thử bản trước đó.", flush=True)
            continue
        changed = difference(settings, state["settings"])
        if changed:
            raise ValueError("Từ chối chạy tiếp: thiết lập khác checkpoint: " + "; ".join(changed))
        return state
    if errors:
        raise RuntimeError("Mọi checkpoint đều hỏng, không tự train lại từ đầu: " + " | ".join(errors))
    if any(run_dir.glob("*/gen_*.pt")):
        raise RuntimeError("Có tệp gen_*.pt nhưng thiếu latest.pt: thư mục chạy không đầy đủ, không ghi đè.")
    return None


def save_generator(path, trainer):
    part = trainer.part
    payload = {
        "it": trainer.step_count,
        "stage": part["name"],
        "stage_step": trainer.step_count,
        "G_ema": {k: v.detach().cpu() for k, v in trainer.ema.state_dict().items()},
        "args": {"seed": trainer.settings["seed"], "fold": trainer.settings["fold"], **part},
    }
    atomic_torch_save(path, payload)


def load_generator(path):
    if not path.is_file():
        raise RuntimeError(f"Thiếu mạng sinh của phần trước: {path.parent.name}/{path.name}.")
    return torch.load(path, map_location="cpu", weights_only=False)["G_ema"]


def trim_log(path, last_step):
    if not path.is_file():
        return
    kept = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            if json.loads(line)["step"] <= last_step:
                kept.append(line + "\n")
        except (ValueError, KeyError, TypeError):
            continue
    atomic_write_text(path, "".join(kept))
