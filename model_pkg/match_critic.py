import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

from model_pkg.losses import gaussian_blur, glass_and_tissue, luminance
from model_pkg.networks import init_weights

CRITIC_SEED_OFFSET = 918273
SOURCE_EPS = 2.0 / 255.0
SOURCE_NOISE_STD = 2.0 / 255.0
PERTURB_NOISE_STD = 4.0 / 255.0
RGB_DIFF_THRESH = 4.0 / 255.0
H_DIFF_THRESH = 0.05
MIN_WEIGHT_SUM = 1e-3
MIN_H_VISIBILITY = 0.2
EDIT_KINDS = ("splice", "roll", "erase_h", "add_h", "wrong_source")

_RUIFROK = np.array(
    [[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]],
    dtype=np.float64,
)
HE_TO_OD = torch.from_numpy(_RUIFROK.astype(np.float32))
OD_TO_HE = torch.from_numpy(np.linalg.inv(_RUIFROK).astype(np.float32))


def make_encoder(cin):
    return nn.Sequential(
        spectral_norm(nn.Conv2d(cin, 32, 4, 2, 1)),
        nn.LeakyReLU(0.2),
        spectral_norm(nn.Conv2d(32, 64, 4, 2, 1)),
        nn.LeakyReLU(0.2),
        spectral_norm(nn.Conv2d(64, 128, 4, 2, 1)),
        nn.LeakyReLU(0.2),
        spectral_norm(nn.Conv2d(128, 128, 3, 1, 1)),
    )


class MatchCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.source_encoder = make_encoder(2)
        self.output_encoder = make_encoder(3)
        self.head = nn.Sequential(
            spectral_norm(nn.Conv2d(512, 128, 1)),
            nn.LeakyReLU(0.2),
            spectral_norm(nn.Conv2d(128, 128, 3, 1, 1)),
            nn.LeakyReLU(0.2),
            spectral_norm(nn.Conv2d(128, 128, 3, 1, 1)),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 1, 3, 1, 1),
        )

    def forward(self, source, output):
        a = self.source_encoder(source.float())
        b = self.output_encoder(output.float())
        return self.head(torch.cat([a, b, (a - b).abs(), a * b], 1)).float()


def new_critic_generator(seed):
    return torch.Generator(device="cpu").manual_seed(int(seed) + CRITIC_SEED_OFFSET)


def build_critic(seed, device):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(int(seed) + CRITIC_SEED_OFFSET)
        critic = MatchCritic()
        init_weights(critic)
    return critic.to(device)


def random_signs(batch, generator, device):
    bits = torch.randint(0, 2, (batch,), generator=generator, dtype=torch.float32)
    return (bits * 2.0 - 1.0).to(device)


def source_from_intensity(intensity, sign=None):
    img = intensity.float().clamp(0.0, 1.0)
    d1 = gaussian_blur(img, 1.2) - gaussian_blur(img, 5.0)
    d2 = gaussian_blur(img, 3.0) - gaussian_blur(img, 10.0)
    n1 = d1 / torch.sqrt(gaussian_blur(d1 * d1, 10.0) + SOURCE_EPS * SOURCE_EPS)
    n2 = d2 / torch.sqrt(gaussian_blur(d2 * d2, 10.0) + SOURCE_EPS * SOURCE_EPS)
    out = torch.cat([n1, n2], dim=1)
    if sign is not None:
        out = out * sign.to(device=out.device, dtype=torch.float32).view(-1, 1, 1, 1)
    return out.float()


def source_from_tho(tho, sign=None):
    x = ((tho.float().clamp(-1.0, 1.0) + 1.0) * 0.5).clamp(0.0, 1.0)
    return source_from_intensity(luminance(x), sign)


def rgb_to_conc(y):
    y01 = ((y.float() + 1.0) * 0.5).clamp(1.0 / 255.0, 1.0)
    od = -torch.log(y01)
    return torch.matmul(od.permute(0, 2, 3, 1), OD_TO_HE.to(y.device))


def clamped_conc(y):
    c = rgb_to_conc(y)
    return torch.stack([c[..., 0].clamp_min(0.0), c[..., 1].clamp_min(0.0), c[..., 2]], dim=-1)


def conc_to_rgb(c):
    od = torch.matmul(c, HE_TO_OD.to(c.device))
    y01 = torch.exp(-od).clamp(0.0, 1.0)
    return (y01.permute(0, 3, 1, 2) * 2.0 - 1.0).contiguous()


def render_from_conc(c_h, c_e, generator, device):
    b = c_h.shape[0]
    h_on = (torch.rand((b, 1, 1, 1), generator=generator) >= 0.5).float()
    a_h = (h_on * torch.rand((b, 1, 1, 1), generator=generator)).to(device)
    a_e = (0.5 + torch.rand((b, 1, 1, 1), generator=generator)).to(device)
    sigma = float(0.3 + 1.2 * torch.rand((), generator=generator).item())
    intensity = torch.exp(-(a_h * c_h.unsqueeze(1) + a_e * c_e.unsqueeze(1)))
    intensity = gaussian_blur(intensity, sigma)
    noise = (torch.randn(intensity.shape, generator=generator, dtype=torch.float32) * SOURCE_NOISE_STD).to(device)
    return (intensity + noise).clamp(0.0, 1.0), a_h.flatten()


def render_pseudo_source(y, generator, sign=None):
    c = clamped_conc(y)
    intensity, _ = render_from_conc(c[..., 0], c[..., 1], generator, y.device)
    return source_from_intensity(intensity, sign)


def perturb(output, generator):
    out = (output.float() + 1.0) * 0.5
    noise = (torch.randn(out.shape, generator=generator, dtype=torch.float32) * PERTURB_NOISE_STD).to(out.device)
    sigma = float(0.3 + 0.7 * torch.rand((), generator=generator).item())
    out = gaussian_blur((out + noise).clamp(0.0, 1.0), sigma)
    return out * 2.0 - 1.0


def tissue_grid(image):
    return F.avg_pool2d(glass_and_tissue(image)[1], 8, stride=8)


def sample_ellipse_mask(h, w, tissue_hw, generator, device):
    scale = min(h, w) / 384.0
    d_min = max(4.0, 24.0 * scale)
    d_max = max(d_min + 1.0, 128.0 * scale)
    rx = float(0.5 * (d_min + (d_max - d_min) * torch.rand((), generator=generator).item()))
    ry = float(0.5 * (d_min + (d_max - d_min) * torch.rand((), generator=generator).item()))
    angle = float(math.pi * torch.rand((), generator=generator).item())
    pts = torch.nonzero(tissue_hw.detach().cpu() > 0.5, as_tuple=False)
    if pts.numel() > 0:
        pick = int(torch.randint(0, pts.shape[0], (1,), generator=generator).item())
        cy = float(pts[pick, 0].item())
        cx = float(pts[pick, 1].item())
    else:
        cy = float(torch.rand((), generator=generator).item() * max(1, h - 1))
        cx = float(torch.rand((), generator=generator).item() * max(1, w - 1))
    fw = max(3.0, 0.25 * min(rx, ry))
    yy = torch.arange(h, dtype=torch.float32).view(h, 1) - cy
    xx = torch.arange(w, dtype=torch.float32).view(1, w) - cx
    cos_t = math.cos(angle)
    sin_t = math.sin(angle)
    u = xx * cos_t + yy * sin_t
    v = -xx * sin_t + yy * cos_t
    dist = torch.sqrt((u / rx) ** 2 + (v / ry) ** 2 + 1e-12)
    sdf = (1.0 - dist) * min(rx, ry)
    m = ((sdf + fw * 0.5) / fw).clamp(0.0, 1.0)
    m = m * m * (3.0 - 2.0 * m)
    return m.unsqueeze(0).to(device)


def choose_anchor_kinds(batch, generator):
    if batch == 1:
        return ["clean" if int(torch.randint(0, 2, (1,), generator=generator).item()) == 0 else "sham"]
    n_safe = (batch + 1) // 2
    kinds = ["clean" if i % 2 == 0 else "sham" for i in range(n_safe)]
    for _ in range(batch - n_safe):
        kinds.append(EDIT_KINDS[int(torch.randint(0, len(EDIT_KINDS), (1,), generator=generator).item())])
    order = torch.randperm(batch, generator=generator).tolist()
    return [kinds[idx] for idx in order]


def apply_masked_anchor(kind, idx, other, y_rt, c_all, mask, generator):
    base = y_rt[idx]
    cov = F.avg_pool2d(mask.unsqueeze(0), 8, stride=8)[0]
    if kind == "sham":
        jh = float(0.95 + 0.10 * torch.rand((), generator=generator).item())
        je = float(0.95 + 0.10 * torch.rand((), generator=generator).item())
        c_alt = c_all[idx : idx + 1].clone()
        c_alt[..., 0] = c_alt[..., 0] * jh
        c_alt[..., 1] = c_alt[..., 1] * je
        out = mask * conc_to_rgb(c_alt)[0] + (1.0 - mask) * base
        return out, torch.zeros_like(cov), torch.ones_like(cov)
    if kind == "splice":
        out = mask * y_rt[other] + (1.0 - mask) * base
        diff = (out - base).abs().mean(0, keepdim=True) * 0.5
        changed = F.avg_pool2d(diff.unsqueeze(0), 8, stride=8)[0] > RGB_DIFF_THRESH
    elif kind == "roll":
        dist = float(torch.randint(12, 33, (1,), generator=generator).item())
        ang = float(2.0 * math.pi * torch.rand((), generator=generator).item())
        dy = int(round(dist * math.sin(ang)))
        dx = int(round(dist * math.cos(ang)))
        out = mask * torch.roll(base, shifts=(dy, dx), dims=(-2, -1)) + (1.0 - mask) * base
        diff = (out - base).abs().mean(0, keepdim=True) * 0.5
        changed = F.avg_pool2d(diff.unsqueeze(0), 8, stride=8)[0] > RGB_DIFF_THRESH
    elif kind == "erase_h":
        c_alt = c_all[idx : idx + 1].clone()
        c_alt[..., 0] = c_alt[..., 0] * 0.1
        out = mask * conc_to_rgb(c_alt)[0] + (1.0 - mask) * base
        dh = mask * (c_all[idx, ..., 0] - c_alt[0, ..., 0]).abs().unsqueeze(0)
        changed = F.avg_pool2d(dh.unsqueeze(0).contiguous(), 8, stride=8)[0] > H_DIFF_THRESH
    elif kind == "add_h":
        c_alt = c_all[idx : idx + 1].clone()
        c_alt[..., 0] = torch.maximum(c_alt[..., 0], c_all[other : other + 1, ..., 0])
        out = mask * conc_to_rgb(c_alt)[0] + (1.0 - mask) * base
        dh = mask * (c_alt[0, ..., 0] - c_all[idx, ..., 0]).abs().unsqueeze(0)
        changed = F.avg_pool2d(dh.unsqueeze(0).contiguous(), 8, stride=8)[0] > H_DIFF_THRESH
    else:
        raise ValueError(f"Unknown anchor kind: {kind!r}.")
    positive = (cov >= 0.25) & changed
    target = positive.float()
    valid = ((cov == 0.0) | positive).float()
    return out, target, valid


def make_anchors(y, generator, kinds=None, sign=None, return_details=False):
    y = y.float()
    b, _, h, w = y.shape
    device = y.device
    c_all = clamped_conc(y)
    y_rt = conc_to_rgb(c_all)
    intensity, h_visibility = render_from_conc(c_all[..., 0], c_all[..., 1], generator, device)
    if sign is None:
        sign = random_signs(b, generator, device)
    sources = source_from_intensity(intensity, sign)
    tissue = glass_and_tissue(y)[1]
    weight = F.avg_pool2d(tissue, 8, stride=8)
    if kinds is None:
        kinds = choose_anchor_kinds(b, generator)
    src_list, out_list, tgt_list, val_list, mask_list = [], [], [], [], []
    zero_mask = torch.zeros((1, h, w), device=device, dtype=torch.float32)
    gh, gw = h // 8, w // 8
    for i, kind in enumerate(kinds):
        if b >= 2:
            shift = int(torch.randint(1, b, (1,), generator=generator).item())
            other = (i + shift) % b
        else:
            if kind in ("splice", "add_h", "wrong_source"):
                raise ValueError(f"Anchor kind {kind!r} requires batch size >= 2.")
            other = i
        if kind == "clean":
            src_list.append(sources[i])
            out_list.append(y_rt[i])
            tgt_list.append(torch.zeros((1, gh, gw), device=device, dtype=torch.float32))
            val_list.append(torch.ones((1, gh, gw), device=device, dtype=torch.float32))
            mask_list.append(zero_mask)
        elif kind == "wrong_source":
            src_list.append(sources[other])
            out_list.append(y_rt[i])
            tgt_list.append(torch.ones((1, gh, gw), device=device, dtype=torch.float32))
            val_list.append(torch.ones((1, gh, gw), device=device, dtype=torch.float32))
            mask_list.append(torch.ones((1, h, w), device=device, dtype=torch.float32))
        else:
            mask = sample_ellipse_mask(h, w, tissue[i, 0], generator, device)
            out_i, tgt_i, val_i = apply_masked_anchor(kind, i, other, y_rt, c_all, mask, generator)
            if kind in ("erase_h", "add_h") and float(h_visibility[i]) < MIN_H_VISIBILITY:
                val_i = val_i * (1.0 - tgt_i)
            src_list.append(sources[i])
            out_list.append(out_i)
            tgt_list.append(tgt_i)
            val_list.append(val_i)
            mask_list.append(mask)
    batch_src = torch.stack(src_list, dim=0)
    batch_out = torch.stack(out_list, dim=0)
    batch_tgt = torch.stack(tgt_list, dim=0)
    batch_val = torch.stack(val_list, dim=0)
    if return_details:
        return batch_src, batch_out, batch_tgt, batch_val, weight, {
            "kinds": list(kinds),
            "masks": torch.stack(mask_list, dim=0),
            "y_rt": y_rt,
            "sources": sources,
            "h_visibility": h_visibility,
        }
    return batch_src, batch_out, batch_tgt, batch_val, weight


def anchor_loss(logits, target, valid, weight):
    logits = logits.float()
    target = target.float()
    bce = target * F.softplus(-logits) + (1.0 - target) * F.softplus(logits)
    whole = (target.flatten(1).amin(1) == 1.0).float().view(-1, 1, 1, 1)
    classes = []
    for groups in (((1.0 - target),), (target * (1.0 - whole), target * whole)):
        means = []
        for group in groups:
            w = weight * valid * group
            denom = w.sum()
            if float(denom) > MIN_WEIGHT_SUM:
                means.append((bce * w).sum() / denom)
        if means:
            classes.append(torch.stack(means).mean())
    if not classes:
        return None
    return torch.stack(classes).mean()


def rank_loss(critic, out_perturbed, tho, generator):
    b = tho.shape[0]
    if b < 2:
        return None
    w_i = tissue_grid(tho)
    w_j = w_i.roll(1, dims=0)
    ww = w_i * w_j
    denom = ww.sum()
    if float(denom) <= MIN_WEIGHT_SUM:
        return None
    sign = random_signs(b, generator, tho.device)
    s_i = source_from_tho(tho, sign)
    s_j = s_i.roll(1, dims=0)
    paired = critic(torch.cat([s_i, s_j], dim=0), torch.cat([out_perturbed, out_perturbed], dim=0))
    matched, mismatched = paired[:b], paired[b:]
    return (ww * F.softplus(matched - mismatched)).sum() / denom


def match_ramp(step_count, part):
    start = part["match_start"]
    if step_count < start:
        return 0.0
    return min(1.0, (step_count + 1 - start) / (part["match_full"] - start))
