import torch
import torch.nn as nn
import torch.nn.functional as F


class SafeLinear(nn.Linear):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight)
        return y if self.bias is None else y + self.bias


def use_safe_linear(module: nn.Module) -> nn.Module:
    for layer in module.modules():
        if type(layer) is nn.Linear:
            layer.__class__ = SafeLinear
    return module
