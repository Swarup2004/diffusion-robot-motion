"""Shared DDPM machinery: noise schedule, training loss, guided sampler, and two denoiser networks
(a 1D temporal U-Net for trajectories and a residual MLP for low-dimensional vectors such as joint angles)."""
import copy, math
import torch, torch.nn as nn, torch.nn.functional as F


def get_device():
    if torch.backends.mps.is_available(): return torch.device("mps")
    if torch.cuda.is_available(): return torch.device("cuda")
    return torch.device("cpu")


class Diffusion:
    """Epsilon-prediction DDPM with a cosine schedule (Nichol & Dhariwal 2021)."""

    def __init__(self, T=100, device="cpu"):
        x = torch.linspace(0, T, T + 1, dtype=torch.float64)
        ac = torch.cos((x / T + 0.008) / 1.008 * math.pi / 2) ** 2
        ac = ac / ac[0]
        betas = (1 - ac[1:] / ac[:-1]).clamp(1e-4, 0.999).float()
        self.T, self.betas = T, betas.to(device)
        self.alphas = 1 - self.betas
        self.abar = torch.cumprod(self.alphas, 0)
        self.abar_prev = torch.cat([torch.ones(1, device=device), self.abar[:-1]])

    def loss(self, model, x0, cond, fix=None, mask=None):
        """fix(x, cond) overwrites known entries (inpainting); mask zeroes their loss."""
        t = torch.randint(0, self.T, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        ab = self.abar[t].view(-1, *[1] * (x0.dim() - 1))
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * noise
        if fix is not None: xt = fix(xt, cond)
        err = (model(xt, t, cond) - noise) ** 2
        return (err * mask).sum() / mask.expand_as(err).sum() if mask is not None else err.mean()

    @torch.no_grad()
    def sample(self, model, cond, shape, fix=None, cost=None, scale=0.0, guide_iters=3,
               clip=1.0, record_every=0):
        """Ancestral DDPM sampling. If `cost` is given, the predicted clean sample x0 is pushed down
        the cost gradient at every step (reconstruction guidance), which lets the model satisfy
        constraints it never saw in training. Returns (x, list_of_x0_snapshots)."""
        x = torch.randn(shape, device=cond.device)
        snaps = []
        for i in reversed(range(self.T)):
            if fix is not None: x = fix(x, cond)
            t = torch.full((shape[0],), i, device=x.device, dtype=torch.long)
            ab, ap, b, a = self.abar[i], self.abar_prev[i], self.betas[i], self.alphas[i]
            eps = model(x, t, cond)
            x0 = (x - (1 - ab).sqrt() * eps) / ab.sqrt()
            if clip: x0 = x0.clamp(-clip, clip)
            if cost is not None and scale > 0:
                for _ in range(guide_iters):
                    with torch.enable_grad():
                        xg = x0.detach().requires_grad_(True)
                        g, = torch.autograd.grad(cost(xg, i).sum(), xg)  # cost may depend on step i
                    x0 = (x0 - scale * g).clamp(-clip, clip) if clip else x0 - scale * g
                if fix is not None: x0 = fix(x0, cond)
            mean = (ap.sqrt() * b / (1 - ab)) * x0 + (a.sqrt() * (1 - ap) / (1 - ab)) * x
            x = mean + (b * (1 - ap) / (1 - ab)).sqrt() * torch.randn_like(x) if i > 0 else mean
            if record_every and (i % record_every == 0 or i == self.T - 1): snaps.append(x0.cpu())
        if fix is not None: x = fix(x, cond)
        return x, snaps


class EMA:
    def __init__(self, model, decay=0.999):
        self.model, self.decay = copy.deepcopy(model).eval(), decay
        for p in self.model.parameters(): p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for e, p in zip(self.model.parameters(), model.parameters()): e.lerp_(p, 1 - self.decay)


class SinEmb(nn.Module):
    def __init__(self, d): super().__init__(); self.d = d

    def forward(self, t):
        h = self.d // 2
        f = torch.exp(-math.log(10000) * torch.arange(h, device=t.device) / (h - 1))
        a = t.float()[:, None] * f[None]
        return torch.cat([a.sin(), a.cos()], -1)


def embedder(cdim, ed):
    temb = nn.Sequential(SinEmb(128), nn.Linear(128, ed), nn.Mish(), nn.Linear(ed, ed))
    cemb = nn.Sequential(nn.Linear(cdim, ed), nn.Mish(), nn.Linear(ed, ed))
    return temb, cemb


class ResBlock1D(nn.Module):
    def __init__(self, ci, co, ed):
        super().__init__()
        self.c1 = nn.Sequential(nn.Conv1d(ci, co, 5, padding=2), nn.GroupNorm(8, co), nn.Mish())
        self.c2 = nn.Sequential(nn.Conv1d(co, co, 5, padding=2), nn.GroupNorm(8, co), nn.Mish())
        self.film = nn.Linear(ed, 2 * co)
        self.skip = nn.Conv1d(ci, co, 1) if ci != co else nn.Identity()

    def forward(self, x, e):
        sc, sh = self.film(e).chunk(2, -1)
        h = self.c1(x) * (1 + sc[..., None]) + sh[..., None]  # FiLM conditioning
        return self.c2(h) + self.skip(x)


class TemporalUNet(nn.Module):
    """1D U-Net over the time axis of a trajectory (Janner et al. 2022, 'Diffuser'). x: (B, H, xdim)."""

    def __init__(self, xdim, cdim, dims=(32, 64, 128), ed=128):
        super().__init__()
        self.temb, self.cemb = embedder(cdim, ed)
        self.inp = nn.Conv1d(xdim, dims[0], 5, padding=2)
        pairs = list(zip((dims[0],) + dims[:-1], dims))
        n = len(pairs)
        self.down = nn.ModuleList(nn.ModuleList([ResBlock1D(a, b, ed), ResBlock1D(b, b, ed),
                                                 nn.Conv1d(b, b, 3, 2, 1) if i < n - 1 else nn.Identity()])
                                  for i, (a, b) in enumerate(pairs))
        self.mid = nn.ModuleList([ResBlock1D(dims[-1], dims[-1], ed), ResBlock1D(dims[-1], dims[-1], ed)])
        self.up = nn.ModuleList(nn.ModuleList([ResBlock1D(2 * b, a, ed), ResBlock1D(a, a, ed),
                                               nn.ConvTranspose1d(a, a, 4, 2, 1) if i < n - 1 else nn.Identity()])
                                for i, (a, b) in enumerate(reversed(pairs)))
        self.out = nn.Sequential(nn.Conv1d(dims[0], dims[0], 5, padding=2), nn.Mish(), nn.Conv1d(dims[0], xdim, 1))

    def forward(self, x, t, c):
        e = self.temb(t) + self.cemb(c)
        h, hs = self.inp(x.transpose(1, 2)), []
        for r1, r2, d in self.down:
            h = r2(r1(h, e), e); hs.append(h); h = d(h)
        for r in self.mid: h = r(h, e)
        for r1, r2, u in self.up:
            h = u(r2(r1(torch.cat([h, hs.pop()], 1), e), e))
        return self.out(h).transpose(1, 2)


class MLPDenoiser(nn.Module):
    """Residual MLP with FiLM conditioning for small vectors (e.g. joint configurations)."""

    def __init__(self, xdim, cdim, hid=512, depth=4, ed=256):
        super().__init__()
        self.temb, self.cemb = embedder(cdim, ed)
        self.inp = nn.Linear(xdim, hid)
        self.blocks = nn.ModuleList(nn.ModuleList([nn.LayerNorm(hid), nn.Linear(hid, hid), nn.Linear(hid, hid),
                                                   nn.Linear(ed, 2 * hid)]) for _ in range(depth))
        self.out = nn.Sequential(nn.LayerNorm(hid), nn.Linear(hid, xdim))

    def forward(self, x, t, c):
        e, h = self.temb(t) + self.cemb(c), self.inp(x)
        for ln, l1, l2, film in self.blocks:
            sc, sh = film(e).chunk(2, -1)
            h = h + l2(F.mish(l1(ln(h)) * (1 + sc) + sh))
        return self.out(h)


def mlp(i, o, hid=512, depth=4):
    layers, d = [], i
    for _ in range(depth): layers += [nn.Linear(d, hid), nn.Mish()]; d = hid
    return nn.Sequential(*layers, nn.Linear(d, o))
