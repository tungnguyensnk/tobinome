"""Image quality metrics on GPU tensors (3,h,w) float 0..255, restricted to a boolean mask (h,w)."""
import torch
import torch.nn.functional as F


def psnr(a, b, mask):
    m = ((a - b) ** 2)[:, mask].mean()
    return float(10 * torch.log10(255.0 ** 2 / m)) if m > 0 else 99.0


def _gauss(size=11, sigma=1.5, device='cpu'):
    x = torch.arange(size, device=device, dtype=torch.float32) - size // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim_map(a, b):
    # standard ssim (gaussian 11x11, sigma 1.5) per channel, averaged over channels -> (h,w)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    k = _gauss(device=a.device)

    def blur(x):
        return F.conv2d(x[:, None], k, padding=k.shape[-1] // 2)[:, 0]

    mu_a, mu_b = blur(a), blur(b)
    s_aa, s_bb, s_ab = blur(a * a) - mu_a ** 2, blur(b * b) - mu_b ** 2, blur(a * b) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (s_aa + s_bb + c2))
    return s.mean(0)


def ssim(a, b, mask):
    return float(ssim_map(a, b)[mask].mean())
