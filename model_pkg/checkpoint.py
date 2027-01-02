import json
import os

import torch

from model_pkg.protocol import difference
from shared.atomic_io import atomic_torch_save, atomic_write_json, atomic_write_text

LATEST = "latest.pt"
PREVIOUS = "latest_prev.pt"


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
        f"STOP: non-finite values (NaN/Inf) in {part} at step {step}: {detail}. "
        f"Last valid checkpoint preserved in {run_dir.name}/{LATEST}. "
        "Do not change settings; keep log.jsonl and non_finite.json for review."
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
            print(f"WARNING: failed to read {path.name}, trying previous checkpoint.", flush=True)
            continue
        changed = difference(settings, state["settings"])
        if changed:
            raise ValueError("Resume refused: settings differ from checkpoint: " + "; ".join(changed))
        return state
    if errors:
        raise RuntimeError("All checkpoints are corrupted; refusing to restart from scratch: " + " | ".join(errors))
    if any(run_dir.glob("*/gen_*.pt")):
        raise RuntimeError("Found gen_*.pt without latest.pt; run directory is incomplete, refusing to overwrite.")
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


def save_critic(path, trainer):
    part = trainer.part
    payload = {
        "critic": {k: v.detach().cpu() for k, v in trainer.critic.state_dict().items()},
        "step": int(trainer.step_count),
        "stage": part["name"],
        "args": {"seed": trainer.settings["seed"], "fold": trainer.settings["fold"], **part},
    }
    atomic_torch_save(path, payload)


def load_generator(path):
    if not path.is_file():
        raise RuntimeError(f"Missing generator from previous stage: {path.parent.name}/{path.name}.")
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
