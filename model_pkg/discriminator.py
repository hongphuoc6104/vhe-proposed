import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

from model_pkg.networks import init_weights


class PatchDiscriminator(nn.Module):
    def __init__(self, ndf):
        super().__init__()
        layers = []
        for cin, cout, stride in ((3, ndf, 2), (ndf, ndf * 2, 2), (ndf * 2, ndf * 4, 2), (ndf * 4, ndf * 8, 1)):
            layers += [spectral_norm(nn.Conv2d(cin, cout, 4, stride, 1)), nn.LeakyReLU(0.2, True)]
        self.model = nn.Sequential(*layers, spectral_norm(nn.Conv2d(ndf * 8, 1, 4, 1, 1)))
        init_weights(self)

    def forward(self, x):
        return self.model(x)


class MultiScalePatchDiscriminator(nn.Module):
    def __init__(self, ndf, scales):
        super().__init__()
        self.scales = nn.ModuleList(PatchDiscriminator(ndf) for _ in range(scales))
        self.downsample = nn.AvgPool2d(3, stride=2, padding=1, count_include_pad=False)

    def forward(self, x):
        outs = []
        for i, disc in enumerate(self.scales):
            if i > 0:
                x = self.downsample(x)
            outs.append(disc(x))
        return outs


class FixedChannelMix(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        w = nn.init.orthogonal_(torch.empty(cout, cin))
        self.register_buffer("weight", w[..., None, None] * math.sqrt(max(1.0, cin / cout)))

    def forward(self, x):
        return F.conv2d(x, self.weight.to(dtype=x.dtype))


class FeatureHead(nn.Module):
    def __init__(self, cin, ch, stride):
        super().__init__()
        mixed = min(cin, max(ch * 2, 128))
        self.mix = FixedChannelMix(cin, mixed)
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(mixed, ch, 1)),
            nn.LeakyReLU(0.2, True),
            spectral_norm(nn.Conv2d(ch, ch, 3, stride, 1)),
            nn.LeakyReLU(0.2, True),
            spectral_norm(nn.Conv2d(ch, ch, 3, 1, 1)),
            nn.LeakyReLU(0.2, True),
            spectral_norm(nn.Conv2d(ch, 1, 3, 1, 1)),
        )
        init_weights(self.net)

    def forward(self, x):
        return self.net(self.mix(x)).float()


def random_int(low, high):
    return int(torch.randint(low, high + 1, (1,)).item())


class FeatureDiscriminator(nn.Module):
    def __init__(self, encoder, ch, input_size, shift):
        super().__init__()
        self.encoder = encoder
        self.input_size = input_size
        self.shift = shift
        depth = len(encoder.blocks)
        self.taps = [round((i + 1) * depth / 4) - 1 for i in range(4)]
        self.heads = nn.ModuleList(
            FeatureHead(encoder.embed_dim, ch, stride) for stride in (1, 1, 2, 2)
        )

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def random_shift(self, x):
        dy, dx = random_int(-self.shift, self.shift), random_int(-self.shift, self.shift)
        if dy == 0 and dx == 0:
            return x
        h, w = x.shape[-2:]
        s = self.shift
        padded = F.pad(x, (s, s, s, s), mode="reflect")
        return padded[..., s + dy : s + dy + h, s + dx : s + dx + w].contiguous()

    def normalized_view(self, x):
        size = (self.input_size, self.input_size)
        x = self.random_shift((x.clamp(-1.0, 1.0) + 1.0) * 0.5)
        if x.shape[-2:] != size:
            x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        return (x - 0.5) / 0.5

    def native_crop(self, x):
        y0 = random_int(0, x.shape[-2] - self.input_size)
        x0 = random_int(0, x.shape[-1] - self.input_size)
        return x[..., y0 : y0 + self.input_size, x0 : x0 + self.input_size].contiguous()

    def judge(self, view):
        with torch.set_grad_enabled(view.requires_grad):
            feats = self.encoder.forward_intermediates(view, indices=self.taps, intermediates_only=True)
        return [head(f) for head, f in zip(self.heads, feats, strict=True)]

    def forward(self, x):
        whole = self.judge(self.normalized_view(x))
        return whole + self.judge(self.normalized_view(self.native_crop(x)))


class Discriminator(nn.Module):
    def __init__(self, settings, encoder):
        super().__init__()
        self.patch = MultiScalePatchDiscriminator(settings["ndf"], settings["patch_d_scales"])
        self.feature = FeatureDiscriminator(
            encoder, settings["encoder_head_channels"], settings["encoder_input"], settings["encoder_shift"]
        )

    def trainable(self):
        return [*self.patch.parameters(), *self.feature.heads.parameters()]

    def set_trainable(self, flag):
        self.train(flag)
        for p in self.trainable():
            p.requires_grad_(flag)

    def state_without_encoder(self):
        return {k: v for k, v in self.state_dict().items() if not k.startswith("feature.encoder.")}

    def load_without_encoder(self, state):
        missing, unexpected = self.load_state_dict(state, strict=False)
        missing = [k for k in missing if not k.startswith("feature.encoder.")]
        if missing or unexpected:
            raise RuntimeError(f"Discriminator checkpoint mismatch: missing {missing}, unexpected {unexpected}.")

    def forward(self, x):
        return self.patch(x) + self.feature(x)
