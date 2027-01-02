import time

import torch

from model_pkg.data import make_loader
from model_pkg.networks import ResnetGenerator
from model_pkg.part_trainer import PartTrainer
from model_pkg.protocol import protocol_config
from shared.device import empty_cache, peak_memory_gb, reset_peak_memory, seed_all, synchronize

G_PARAMS = 11383427
IMAGE = 232
BENCHMARK_WARMUP = 2
BENCHMARK_STEPS = 3


def synthetic_batch(batch=1):
    generator = torch.Generator().manual_seed(7)
    return [torch.rand((batch, 3, IMAGE, IMAGE), generator=generator) * 2 - 1 for _ in range(2)]


def generator_state(settings):
    seed_all(settings["seed"], "cpu")
    return ResnetGenerator(settings["ngf"], settings["n_blocks"]).state_dict()


def one_step_tensors(device, encoder):
    device = torch.device(device)
    settings = protocol_config(0)
    start = generator_state(settings)
    out = {}
    for part in (settings["parts"][0], settings["parts"][2], settings["parts"][3]):
        seed_all(settings["seed"], device)
        trainer = PartTrainer(settings, part, device, encoder, start)
        is_match = "lambda_match" in part
        if is_match:
            trainer.step_count = part["match_full"]
        tho, he = synthetic_batch(2 if is_match else 1)
        losses = trainer.step(tho.to(device), he.to(device))
        name = part["name"]
        for key, value in losses.items():
            out[f"loss_{name}_{key}"] = torch.tensor(value)
        nets = [("G", trainer.G), ("F", trainer.F)]
        if is_match:
            nets.append(("C", trainer.critic))
        for key, net in nets:
            out[f"gradient_norms_{name}_{key}"] = torch.stack([p.grad.norm().cpu() for p in net.parameters()])
        with torch.no_grad():
            out[f"output_{name}"] = trainer.ema(tho.to(device)).cpu()
        del trainer
        empty_cache(device)
    return out


def benchmark_part(settings, part, device, encoder, bank):
    seed_all(settings["seed"], device)
    reset_peak_memory(device)
    trainer = PartTrainer(settings, part, device, encoder, generator_state(settings))
    trainer.step_count = part.get("match_full", 0)
    loader = make_loader(bank, settings, part["batch_size"], 0, BENCHMARK_WARMUP + BENCHMARK_STEPS, device)
    for i, (tho, he) in enumerate(loader):
        if i == BENCHMARK_WARMUP:
            synchronize(device)
            started = time.monotonic()
        trainer.step(tho.to(device), he.to(device))
        synchronize(device)
    seconds = (time.monotonic() - started) / BENCHMARK_STEPS
    peak = peak_memory_gb(device)
    del trainer
    empty_cache(device)
    return {"name": part["name"], "steps": part["steps"], "sec_per_step": seconds, "peak_gb": peak}
