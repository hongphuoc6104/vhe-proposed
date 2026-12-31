from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F

from shared.linear import SafeLinear


def init_weights(module, gain=0.02):
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.normal_(getattr(m, "weight_orig", m.weight), 0.0, gain)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.normal_(m.weight, 1.0, gain)
            nn.init.zeros_(m.bias)


class BlurPool(nn.Module):
    def __init__(self, channels):
        super().__init__()
        k = torch.tensor([1.0, 2.0, 1.0])
        self.channels = channels
        self.register_buffer("filt", (k[:, None] * k[None, :] / 16.0)[None, None].repeat(channels, 1, 1, 1))
        self.pad = nn.ReflectionPad2d(1)

    def forward(self, x):
        return F.conv2d(self.pad(x), self.filt.to(dtype=x.dtype), stride=2, groups=self.channels)


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.body = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(ch, ch, 3, bias=False), nn.BatchNorm2d(ch), nn.ReLU(True),
            nn.ReflectionPad2d(1), nn.Conv2d(ch, ch, 3, bias=False), nn.BatchNorm2d(ch),
        )

    def forward(self, x):
        return x + self.body(x)


class UpBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(cin, cout, 3, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True)
        )

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False))


def down_layers(cin, cout):
    return [
        BlurPool(cin),
        nn.Conv2d(cin, cout, 3, padding=1, padding_mode="reflect", bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(True),
    ]


class ResnetGenerator(nn.Module):
    def __init__(self, ngf=64, n_blocks=9):
        super().__init__()
        head = [nn.ReflectionPad2d(3), nn.Conv2d(3, ngf, 7, bias=False), nn.BatchNorm2d(ngf), nn.ReLU(True)]
        encoder = head + down_layers(ngf, ngf * 2) + down_layers(ngf * 2, ngf * 4)
        start = len(encoder)
        self.nce_layers = tuple(start + k for k in (0, 2, 5, 8))
        self.nce_channels = (ngf * 4,) * len(self.nce_layers)
        self.model = nn.Sequential(
            *encoder,
            *(ResBlock(ngf * 4) for _ in range(n_blocks)),
            UpBlock(ngf * 4, ngf * 2),
            UpBlock(ngf * 2, ngf),
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, 3, 7),
            nn.Tanh(),
        )
        init_weights(self)

    def forward(self, x):
        return self.model(x)

    def forward_with_feats(self, x):
        feats = []
        for i, layer in enumerate(self.model):
            if i in self.nce_layers:
                feats.append(x)
            x = layer(x)
        return x, feats

    def encode(self, x):
        feats = []
        for i, layer in enumerate(self.model):
            if i in self.nce_layers:
                feats.append(x)
            if i == self.nce_layers[-1]:
                return feats
            x = layer(x)


class PatchSampleMLP(nn.Module):
    def __init__(self, in_channels, nc=256):
        super().__init__()
        self.mlps = nn.ModuleList(
            nn.Sequential(SafeLinear(c, nc), nn.ReLU(True), SafeLinear(nc, nc)) for c in in_channels
        )
        init_weights(self)

    def forward(self, feats, num_patches, patch_ids=None):
        if patch_ids is None:
            patch_ids = [
                torch.randperm(f.shape[2] * f.shape[3])[:num_patches].to(f.device) for f in feats
            ]
        out = []
        for mlp, f, ids in zip(self.mlps, feats, patch_ids, strict=True):
            flat = f.permute(0, 2, 3, 1).flatten(1, 2)
            out.append(F.normalize(mlp(flat[:, ids, :].flatten(0, 1)).float(), dim=1, eps=1e-6))
        return out, patch_ids


def batch_norms(module):
    return [m for m in module.modules() if isinstance(m, nn.BatchNorm2d)]


@contextmanager
def running_stats_untouched(module):
    norms = batch_norms(module)
    for m in norms:
        m.track_running_stats = False
    try:
        yield
    finally:
        for m in norms:
            m.track_running_stats = True


@torch.no_grad()
def update_ema(ema, model, decay):
    for avg, new in zip(ema.parameters(), model.parameters(), strict=True):
        avg.lerp_(new.detach(), 1.0 - decay)
    for avg, new in zip(ema.buffers(), model.buffers(), strict=True):
        if avg.is_floating_point():
            avg.lerp_(new, 1.0 - decay)
        else:
            avg.copy_(new)
