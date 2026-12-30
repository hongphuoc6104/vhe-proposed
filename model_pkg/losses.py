import torch
import torch.nn.functional as F


def mean_of(values):
    return torch.stack(values).mean()


def d_loss(real, fake):
    return mean_of([
        0.5 * (F.mse_loss(r, torch.ones_like(r)) + F.mse_loss(f, torch.zeros_like(f)))
        for r, f in zip(real, fake, strict=True)
    ])


def g_loss(fake):
    return mean_of([F.mse_loss(f, torch.ones_like(f)) for f in fake])


class LeCam:
    def __init__(self, decay):
        self.decay = decay
        self.real = []
        self.fake = []

    def __call__(self, real, fake):
        real_means = [float(r.detach().mean()) for r in real]
        fake_means = [float(f.detach().mean()) for f in fake]
        if not self.real:
            self.real, self.fake = list(real_means), list(fake_means)
        loss = mean_of([
            F.relu(r - avg_f).pow(2).mean() + F.relu(avg_r - f).pow(2).mean()
            for r, f, avg_r, avg_f in zip(real, fake, self.real, self.fake, strict=True)
        ])
        self.real = [self.decay * a + (1.0 - self.decay) * m for a, m in zip(self.real, real_means)]
        self.fake = [self.decay * a + (1.0 - self.decay) * m for a, m in zip(self.fake, fake_means)]
        return loss


def nce_loss(queries, keys, batch, tau):
    losses = []
    for q, k in zip(queries, keys, strict=True):
        q, k = (t.float().view(batch, -1, t.shape[-1]) for t in (q, k.detach()))
        logits = torch.bmm(q, k.transpose(1, 2)) / tau
        n = logits.shape[1]
        target = torch.arange(n, device=q.device).repeat(batch)
        losses.append(F.cross_entropy(logits.reshape(-1, n), target))
    return mean_of(losses)


def luminance(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def replicate_pad(x, n):
    return F.pad(x, (n, n, n, n), mode="replicate")


def box_mean(x, size):
    x = F.avg_pool2d(replicate_pad(x, size // 2), (1, size), stride=1)
    return F.avg_pool2d(x, (size, 1), stride=1)


def dilate(x, size):
    x = F.max_pool2d(replicate_pad(x, size // 2), (1, size), stride=1)
    return F.max_pool2d(x, (size, 1), stride=1)


@torch.no_grad()
def glass_and_tissue(x):
    x = ((x.float().clamp(-1.0, 1.0) + 1.0) * 0.5).clamp(0.0, 1.0)
    lum = luminance(x)
    chroma = x.amax(1, keepdim=True) - x.amin(1, keepdim=True)
    padded = replicate_pad(lum, 1)
    lum3 = F.avg_pool2d(padded, 3, stride=1)
    range3 = F.max_pool2d(padded, 3, stride=1) + F.max_pool2d(-padded, 3, stride=1)
    mean31 = box_mean(lum, 31)
    std31 = torch.sqrt((box_mean(lum * lum, 31) - mean31 * mean31).clamp_min(0.0) + 1e-8)
    bright = (lum3 > 0.86) & (chroma < 0.075) & (range3 < 0.10)
    flat = (lum3 > 0.42) & (mean31 > 0.44) & (range3 < 0.065) & (std31 < 0.032) & (chroma < 0.075)
    tissue = 1.0 - (bright | flat).float()
    opened = dilate(-dilate(-tissue, 5), 5)
    glass = (1.0 - opened).clamp(0.0, 1.0)
    glass = F.avg_pool2d(glass, 5, stride=1, padding=2, count_include_pad=False).clamp(0.0, 1.0)
    return glass, (1.0 - glass).clamp(0.0, 1.0)


def glass_loss(fake, source):
    glass = glass_and_tissue(source)[0]
    mask = 1.0 - F.max_pool2d(1.0 - glass, 11, stride=1, padding=5)
    mass = mask.sum()
    if float(mass) <= 16.0:
        return None
    x = (fake.float() + 1.0) * 0.5
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    penalty = (
        F.relu((r - g).abs() - 0.035)
        + F.relu((b - 0.5 * (r + g)).abs() - 0.045)
        + F.relu(0.42 - luminance(x))
    )
    return (penalty * mask).sum() / mass


def gaussian_blur(x, sigma):
    radius = int(3.0 * sigma + 0.5)
    grid = torch.arange(-radius, radius + 1, dtype=torch.float32, device=x.device)
    kernel = torch.exp(-(grid * grid) / (2.0 * sigma * sigma))
    kernel = kernel / kernel.sum()
    ch = x.shape[1]
    x = F.pad(x, (radius, radius, 0, 0), mode="reflect")
    x = F.conv2d(x, kernel.view(1, 1, 1, -1).repeat(ch, 1, 1, 1), groups=ch)
    x = F.pad(x, (0, 0, radius, radius), mode="reflect")
    return F.conv2d(x, kernel.view(1, 1, -1, 1).repeat(ch, 1, 1, 1), groups=ch)


def band_pass(x):
    return gaussian_blur(x, 1.2) - gaussian_blur(x, 5.0)


def consistency_loss(fake, turned_back, reference, source, low_weight, low_sigma):
    tissue = glass_and_tissue(source)[1]
    mass = tissue.sum()
    if float(mass) <= 16.0:
        return None
    fake, turned_back, reference = (
        ((t.float() + 1.0) * 0.5).clamp(0.0, 1.0) for t in (fake, turned_back, reference)
    )
    detail = (band_pass(luminance(fake)) - band_pass(luminance(turned_back))).abs()
    low = (gaussian_blur(fake, low_sigma) - gaussian_blur(reference, low_sigma)).abs().mean(1, keepdim=True)
    return ((detail + low_weight * low) * tissue).sum() / mass
