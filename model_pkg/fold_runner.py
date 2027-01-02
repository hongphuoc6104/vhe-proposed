import json
import math
import signal
import time
from pathlib import Path

import torch

from model_pkg.checkpoint import (
    all_finite,
    load_generator,
    load_latest,
    save_critic,
    save_generator,
    save_latest,
    stop_non_finite,
    trim_log,
)
from model_pkg.data import make_loader
from model_pkg.part_trainer import PartTrainer
from model_pkg.protocol import critic_names, milestone_names, total_steps
from shared.device import empty_cache, peak_memory_gb, reset_peak_memory, seed_all, synchronize

SAVE_EVERY_STEPS = 250
SAVE_EVERY_SECONDS = 1200
WARMUP_STEPS = 2


class StopRequest:
    def __init__(self):
        self.signum = None
        self.previous = {}

    def __enter__(self):
        for s in (signal.SIGINT, signal.SIGTERM):
            try:
                self.previous[s] = signal.signal(s, self.receive)
            except ValueError:
                pass
        return self

    def __exit__(self, *_exc):
        for s, handler in self.previous.items():
            signal.signal(s, handler)

    def receive(self, signum, _frame):
        if self.signum is not None:
            raise KeyboardInterrupt
        self.signum = signum
        print("Stop requested: saving checkpoint after current step...", flush=True)

    def leave(self):
        print("Saved. Rerun the same command to resume.", flush=True)
        if self.signum == signal.SIGTERM:
            raise SystemExit(143)
        raise KeyboardInterrupt


class StepTimer:
    def __init__(self, device):
        self.device = device
        self.steps = 0
        self.started = None

    def tick(self):
        self.steps += 1
        if self.steps == WARMUP_STEPS:
            synchronize(self.device)
            self.started = time.monotonic()

    def seconds_per_step(self):
        if self.steps <= WARMUP_STEPS:
            return 0.0
        synchronize(self.device)
        return (time.monotonic() - self.started) / (self.steps - WARMUP_STEPS)


class FoldRunner:
    def __init__(self, settings, bank, run_dir, device, encoder):
        self.settings = settings
        self.parts = settings["parts"]
        self.bank = bank
        self.run_dir = Path(run_dir)
        self.device = device
        self.encoder = encoder
        self.losses = {}
        self.seconds = 0.0
        self.run_dir.mkdir(parents=True, exist_ok=True)

    def run(self, stop_after_steps=0):
        reset_peak_memory(self.device)
        saved = load_latest(self.run_dir, self.settings)
        total = total_steps(self.settings)
        limit = min(total, stop_after_steps) if stop_after_steps > 0 else total
        offset = 0
        done = 0
        if saved is not None:
            done = sum(p["steps"] for p in self.parts[: saved["part"]]) + saved["trainer"]["step"]
            self.losses = saved["losses"]
            print(f"Resuming from step {done}/{total}.", flush=True)
        trim_log(self.run_dir / "log.jsonl", done)
        with StopRequest() as stop:
            for index, part in enumerate(self.parts):
                end = min(part["steps"], limit - offset)
                if done < offset + end:
                    state = saved["trainer"] if saved is not None and saved["part"] == index else None
                    self.run_part(index, offset, end, state, stop)
                    done = offset + end
                offset += part["steps"]
        return self.result(done, total)

    def make_trainer(self, index):
        seed_all(self.settings["seed"], self.device)
        start = None
        if index > 0:
            part = self.parts[index]
            source_name = part["start_from"] if "start_from" in part else self.parts[index - 1]["name"]
            before = next((p for p in self.parts if p["name"] == source_name), None)
            if before is None:
                raise ValueError(f"Unknown start_from stage: {source_name}.")
            start = load_generator(self.run_dir / before["name"] / f"gen_{before['steps']:06d}.pt")
        return PartTrainer(self.settings, self.parts[index], self.device, self.encoder, start)

    def run_part(self, index, offset, end, state, stop):
        part = self.parts[index]
        trainer = self.make_trainer(index)
        if state is not None:
            trainer.restore(state)
        print(f"{part['name']}: step {trainer.step_count} to {end}/{part['steps']}.", flush=True)
        loader = make_loader(
            self.bank, self.settings, part["batch_size"], trainer.step_count, end, self.device
        )
        timer = StepTimer(self.device)
        last_save = time.monotonic()
        with open(self.run_dir / "log.jsonl", "a", buffering=1, encoding="utf-8") as log:
            for tho, he in loader:
                losses = trainer.step(tho.to(self.device), he.to(self.device))
                timer.tick()
                n = trainer.step_count
                if not all(math.isfinite(v) for v in losses.values()):
                    stop_non_finite(self.run_dir, part["name"], n, str(losses))
                self.losses = losses
                if n % 50 == 0 or n == end:
                    self.write_log(log, part["name"], offset + n, timer, n % 500 == 0 or n == end)
                export = n in part["export_steps"]
                due = n % SAVE_EVERY_STEPS == 0 or time.monotonic() - last_save >= SAVE_EVERY_SECONDS
                if export or due or n == end or stop.signum is not None:
                    self.save(index, trainer, export)
                    last_save = time.monotonic()
                if stop.signum is not None:
                    stop.leave()
        del trainer
        empty_cache(self.device)

    def write_log(self, log, name, step, timer, show):
        self.seconds = timer.seconds_per_step()
        row = {
            "step": step,
            "part": name,
            "sec_per_step": self.seconds,
            "peak_memory_gb": peak_memory_gb(self.device),
            **self.losses,
        }
        log.write(json.dumps(row) + "\n")
        if show:
            print(json.dumps(row), flush=True)

    def save(self, index, trainer, export):
        part = self.parts[index]
        name = part["name"]
        state = trainer.state()
        if not all_finite({k: v for k, v in state.items() if k != "rng"}):
            stop_non_finite(self.run_dir, name, trainer.step_count, "weights or optimizer state")
        if export:
            save_generator(self.run_dir / name / f"gen_{trainer.step_count:06d}.pt", trainer)
            if trainer.critic is not None and trainer.step_count == part["export_steps"][-1]:
                save_critic(self.run_dir / name / f"critic_{trainer.step_count:06d}.pt", trainer)
        save_latest(
            self.run_dir, {"settings": self.settings, "part": index, "losses": self.losses, "trainer": state}
        )

    def result(self, done, total):
        names = [n for n in milestone_names(self.settings) if (self.run_dir / n).is_file()]
        if done == total and len(names) != len(milestone_names(self.settings)):
            raise RuntimeError("Reached total steps but exported generator files are missing.")
        if done == total and not all((self.run_dir / n).is_file() for n in critic_names(self.settings)):
            raise RuntimeError("Reached total steps but the exported critic file is missing.")
        return {
            "completed": done == total,
            "final_step": done,
            "total_steps": total,
            "sec_per_step": self.seconds,
            "peak_vram_gb": 0.0 if self.device.type == "cpu" else peak_memory_gb(self.device),
            "peak_ram_mb": peak_memory_gb(torch.device("cpu")) * 1024.0,
            "milestone_files": names,
            "last_losses": self.losses,
        }
