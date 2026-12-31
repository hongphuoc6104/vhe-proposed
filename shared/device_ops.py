from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

FLOAT32_LIMIT = 1e-3
LAYER_FLOOR = 1e-2


def _random(seed: int, *shape: int) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def _attention(x: torch.Tensor) -> torch.Tensor:
    tokens = F.layer_norm(x.flatten(2).transpose(1, 2), (8,))
    return F.gelu(F.scaled_dot_product_attention(tokens, tokens, tokens))


def _contrast(x: torch.Tensor) -> torch.Tensor:
    f = F.normalize(x.flatten(2).transpose(1, 2), dim=-1)
    logits = torch.bmm(f, f.transpose(1, 2)).flatten(0, 1) / 0.07
    return F.cross_entropy(logits, torch.arange(logits.shape[1], device=x.device).repeat(x.shape[0]))


def _cropped(x: torch.Tensor) -> torch.Tensor:
    return x[:, :, 1:, 1:][:, :, :-1, :-1]


Operation = tuple[Callable[..., torch.Tensor], tuple[int, ...]]
OPERATIONS: dict[str, Operation] = {
    "conv2d": (lambda x, w: F.conv2d(x, w, padding=1), (8, 8, 3, 3)),
    "conv2d_contiguous_slice": (lambda x, w: F.conv2d(_cropped(x).contiguous(), w), (8, 8, 3, 3)),
    "conv2d_grouped": (lambda x, w: F.conv2d(x, w, stride=2, groups=8), (8, 1, 3, 3)),
    "conv_transpose2d": (lambda x, w: F.conv_transpose2d(x, w, stride=2, padding=1, output_padding=1), (8, 8, 3, 3)),
    "linear": (lambda x, w: F.linear(x, w), (16, 32)),
    "linear_then_bias": (lambda x, w: F.linear(x, w) + w[:, 0], (16, 32)),
    "reflection_pad": (lambda x: F.pad(x, (3, 3, 3, 3), mode="reflect"), ()),
    "replication_pad": (lambda x: F.pad(x, (1, 2, 1, 2), mode="replicate"), ()),
    "instance_norm": (lambda x: F.instance_norm(x), ()),
    "batch_norm": (lambda x: F.batch_norm(x, None, None, training=True), ()),
    "bilinear": (lambda x: F.interpolate(x, size=(48, 48), mode="bilinear", align_corners=False), ()),
    "bicubic": (lambda x: F.interpolate(x, size=(48, 48), mode="bicubic", align_corners=False), ()),
    "avg_pool2d": (lambda x: F.avg_pool2d(x, 3, 2, 1, count_include_pad=False), ()),
    "max_pool2d": (lambda x: F.max_pool2d(x, 3, stride=1), ()),
    "rot90_flip_roll": (lambda x: torch.rot90(x, 1, (2, 3)).flip(3).roll(3, 2) * x, ()),
    "leaky_relu": (lambda x: F.leaky_relu(x, 0.2), ()),
    "softplus_tanh": (lambda x: F.softplus(x) + torch.tanh(x), ()),
    "attention": (_attention, ()),
    "cross_entropy": (_contrast, ()),
}
UNUSED_OPERATIONS: dict[str, Operation] = {
    "linear_fused_bias": (lambda x, w: F.linear(x, w, w[:, 0].contiguous()), (16, 32)),
    "conv2d_noncontiguous_slice": (lambda x, w: F.conv2d(_cropped(x), w), (8, 8, 3, 3)),
}


def _run(operation: Operation, device: torch.device) -> list[torch.Tensor]:
    fn, weight_shape = operation
    inputs = [_random(1, 2, 8, 32, 32)] + ([_random(2, *weight_shape) * 0.1] if weight_shape else [])
    leaves = [t.to(device).requires_grad_(True) for t in inputs]
    y = fn(*leaves)
    (y * _random(3, *y.shape).to(device)).mean().backward()
    return [y.detach().cpu(), *(t.grad.cpu() for t in leaves)]


def relative_difference(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def layer_difference(a: torch.Tensor, b: torch.Tensor) -> float:
    floor = max(LAYER_FLOOR * float(b.abs().max()), 1e-12)
    return float(((a - b).abs() / b.abs().clamp_min(floor)).max())


def worst_difference(actual: list[torch.Tensor], expected: list[torch.Tensor]) -> float:
    return float(np.max([relative_difference(a, b) for a, b in zip(actual, expected, strict=True)]))


def check_operations(
    device: torch.device, operations: dict[str, Operation] = OPERATIONS
) -> tuple[dict[str, float], list[str]]:
    differences: dict[str, float] = {}
    errors: list[str] = []
    for name, operation in operations.items():
        expected = _run(operation, torch.device("cpu"))
        try:
            actual = _run(operation, device)
        except (NotImplementedError, RuntimeError, TypeError) as exc:
            errors.append(f"{name}: failed on device: {str(exc).splitlines()[0]}")
            continue
        worst = worst_difference(actual, expected)
        differences[name] = worst
        if not worst <= FLOAT32_LIMIT:
            errors.append(f"{name}: CPU diff {worst:.1e}, limit {FLOAT32_LIMIT:.0e}")
    return differences, errors
