from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from shared.device import autocast

FLOAT32_LIMIT = 1e-3
BF16_LIMIT = 1e-1


def _image() -> torch.Tensor:
    return torch.randn(2, 8, 32, 32, generator=torch.Generator().manual_seed(1))


def _weight(*shape: int) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(2)) * 0.1


def _attention(x: torch.Tensor) -> torch.Tensor:
    tokens = F.layer_norm(x.flatten(2).transpose(1, 2), (8,))
    return F.gelu(F.scaled_dot_product_attention(tokens, tokens, tokens))


def _contrast(x: torch.Tensor) -> torch.Tensor:
    f = F.normalize(x.flatten(2).transpose(1, 2), dim=-1)
    logits = torch.bmm(f, f.transpose(1, 2)).flatten(0, 1) / 0.07
    return F.cross_entropy(logits, torch.arange(logits.shape[1], device=x.device).repeat(x.shape[0]))


OPERATIONS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "conv2d": lambda x: F.conv2d(x, _weight(8, 8, 3, 3).to(x.device), padding=1),
    "conv2d theo nhóm": lambda x: F.conv2d(x, _weight(8, 1, 3, 3).to(x.device), stride=2, groups=8),
    "conv_transpose2d": lambda x: F.conv_transpose2d(x, _weight(8, 8, 3, 3).to(x.device), stride=2, padding=1, output_padding=1),
    "reflection pad": lambda x: F.pad(x, (3, 3, 3, 3), mode="reflect"),
    "replication pad": lambda x: F.pad(x, (1, 2, 1, 2), mode="replicate"),
    "instance_norm": lambda x: F.instance_norm(x),
    "batch_norm": lambda x: F.batch_norm(x, None, None, training=True),
    "bilinear": lambda x: F.interpolate(x, size=(48, 48), mode="bilinear", align_corners=False),
    "bicubic": lambda x: F.interpolate(x, size=(48, 48), mode="bicubic", align_corners=False),
    "avg_pool2d": lambda x: F.avg_pool2d(x, 3, 2, 1, count_include_pad=False),
    "rot90, flip, roll": lambda x: torch.rot90(x, 1, (2, 3)).flip(3).roll(3, 2) * x,
    "softplus, tanh": lambda x: F.softplus(x) + torch.tanh(x),
    "attention": _attention,
    "cross_entropy": _contrast,
}


def _run(fn: Callable, device: torch.device, bf16: bool) -> list[torch.Tensor]:
    x = _image().to(device).requires_grad_(True)
    with autocast(device, torch.bfloat16, bf16):
        y = fn(x)
    y.float().square().mean().backward()
    return [y.detach().float().cpu(), x.grad.float().cpu()]


def relative_difference(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def worst_difference(actual: list[torch.Tensor], expected: list[torch.Tensor]) -> float:
    return float(np.max([relative_difference(a, b) for a, b in zip(actual, expected, strict=True)]))


def check_operations(device: torch.device) -> tuple[dict[str, float], list[str]]:
    differences: dict[str, float] = {}
    errors: list[str] = []
    for name, fn in OPERATIONS.items():
        expected = _run(fn, torch.device("cpu"), False)
        for bf16, limit in ((False, FLOAT32_LIMIT), (True, BF16_LIMIT)):
            label = f"{name} ({'bf16' if bf16 else 'float32'})"
            try:
                actual = _run(fn, device, bf16)
            except (NotImplementedError, RuntimeError, TypeError) as exc:
                errors.append(f"{label}: thiết bị không chạy được: {str(exc).splitlines()[0]}")
                continue
            worst = worst_difference(actual, expected)
            differences[label] = worst
            if not worst <= limit:
                errors.append(f"{label}: lệch CPU {worst:.1e}, cho phép {limit:.0e}")
    return differences, errors
