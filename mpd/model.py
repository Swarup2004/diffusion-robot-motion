"""Motion Planning Diffusion (Carvalho et al., IROS 2023), re-implemented for the MuJoCo Panda.

  * trajectory tau in R^{H x 14}: H=64 waypoints of state s=[q, qdot] (paper: "H=64 and d=14")
  * 25 diffusion steps, exponential beta schedule, epsilon-prediction, temporal U-Net (Diffuser-style)
  * start/goal states are hard-set (inpainted) at every reverse step, as in the paper; optionally (cond=True)
    they are also fed to the network via FiLM (an ablation: it gave no gain over inpainting alone)
  * planning-as-inference guidance (paper Alg. 1): tau_{t-1} = mu_t - sum_i lambda_i grad c_i(mu_t) + sigma_t z
    with collision (sphere SDF), GP smoothness prior and joint-limit costs
"""
import math, torch, numpy as np
from core.diffusion import TemporalUNet
from mpd.env import Q_LO, Q_HI, DOF, H, TorchFK, collision_cost

T_DIFF = 25
PRED = "x0"          # network predicts the clean trajectory (Diffuser default); paper states epsilon
DURATION = 5.0                       # seconds for the whole motion (sets dt for the velocity channels)
DT = DURATION / (H - 1)


def exponential_betas(T=T_DIFF, beta_start=1e-4, beta_end=0.9):
    """Betas growing geometrically (the paper found exponential better than linear)."""
    return torch.tensor(np.exp(np.linspace(np.log(beta_start), np.log(beta_end), T)), dtype=torch.float32)


def cosine_betas(T=T_DIFF, s=0.008):
    """Nichol & Dhariwal (2021) cosine schedule: spreads the high/mid-noise levels over many steps."""
    f = np.cos((np.arange(T + 1) / T + s) / (1 + s) * np.pi / 2) ** 2
    return torch.tensor(np.clip(1 - f[1:] / f[:-1], 1e-5, 0.999), dtype=torch.float32)


SCHEDULE = "cosine"   # paper: exponential; it squeezes the mid-noise levels into the last 2-3 of 25 steps


class Normalizer:
    """q -> [-1,1] by joint limits; qdot -> [-1,1] by the dataset's max |qdot| per joint."""
    def __init__(self, vmax, device):
        self.lo, self.hi = Q_LO.to(device), Q_HI.to(device)
        self.vmax = torch.as_tensor(vmax, dtype=torch.float32, device=device)

    def norm(self, x):
        q, v = x[..., :DOF], x[..., DOF:]
        return torch.cat([2 * (q - self.lo) / (self.hi - self.lo) - 1, v / self.vmax], -1)

    def unnorm(self, x):
        q, v = x[..., :DOF], x[..., DOF:]
        return torch.cat([(q + 1) / 2 * (self.hi - self.lo) + self.lo, v * self.vmax], -1)


def build_net(device, cond=True):
    """cond=True: start/goal joints are also fed to the network via FiLM (ablation; the paper only inpaints)."""
    return TemporalUNet(2 * DOF, 2 * DOF if cond else 1, dims=(64, 128, 256), ed=128).to(device)


def with_velocity(Q):
    """Q (..., H, 7) joint positions -> (..., H, 14) states with finite-difference velocities, rest-to-rest."""
    V = np.gradient(Q, DT, axis=-2); V[..., 0, :] = 0; V[..., -1, :] = 0
    return np.concatenate([Q, V], -1)


class MPD:
    def __init__(self, net, normalizer, device, T=T_DIFF, cond=True):
        self.net, self.nz, self.dev, self.T, self.cond = net, normalizer, device, T, cond
        self.b = (cosine_betas(T) if SCHEDULE == "cosine" else exponential_betas(T)).to(device); self.a = 1 - self.b; self.ab = torch.cumprod(self.a, 0)
        self.ab_prev = torch.cat([torch.ones(1, device=device), self.ab[:-1]])
        self.sigma = ((1 - self.ab_prev) / (1 - self.ab) * self.b).sqrt()       # posterior std
        self.fk = TorchFK(device)

    # ---------- training ----------
    def loss(self, x0):
        """x0 normalised (B,H,14). Start/goal states are clamped in x_t (Diffuser conditioning); loss on the rest."""
        B = len(x0); t = torch.randint(0, self.T, (B,), device=self.dev)
        eps = torch.randn_like(x0); ab = self.ab[t][:, None, None]
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
        xt[:, 0], xt[:, -1] = x0[:, 0], x0[:, -1]
        pred = self.net(xt, t, self.context(x0[:, 0], x0[:, -1]))
        target = x0 if PRED == "x0" else eps
        return ((pred - target)[:, 1:-1] ** 2).mean()

    def context(self, s0, sH):
        """Normalised start/goal joints (B,14), or a dummy zero input for the inpainting-only model."""
        return torch.cat([s0[:, :DOF], sH[:, :DOF]], -1) if self.cond else torch.zeros(len(s0), 1, device=self.dev)

    def mean(self, x, i, c0):
        """Mean of p(tau_{i-1} | tau_i). x0-prediction: posterior mean q(tau_{i-1} | tau_i, x0_hat)."""
        t = torch.full((len(x),), i, device=self.dev, dtype=torch.long)
        out = self.net(x, t, c0)
        if PRED == "x0":
            x0 = out.clamp(-1, 1)
            c1 = self.ab_prev[i].sqrt() * self.b[i] / (1 - self.ab[i]); c2 = self.a[i].sqrt() * (1 - self.ab_prev[i]) / (1 - self.ab[i])
            return c1 * x0 + c2 * x
        return ((x - self.b[i] / (1 - self.ab[i]).sqrt() * out) / self.a[i].sqrt()).clamp(-1.5, 1.5)

    # ---------- costs (operate on un-normalised states) ----------
    def costs(self, x, obs, w_coll, w_smooth, w_lim=1.0, eps=0.03):
        s = self.nz.unnorm(x); q, v = s[..., :DOF], s[..., DOF:]
        c_coll = collision_cost(q, self.fk, obs, eps=eps).sum(-1)                                   # sum over waypoints
        # GP (constant-velocity) prior: || s_{t+1} - Phi s_t ||^2, Phi = [[I, dt I], [0, I]]
        rp = q[:, 1:] - q[:, :-1] - DT * v[:, :-1]; rv = v[:, 1:] - v[:, :-1]
        c_gp = (rp ** 2).sum((-1, -2)) / DT ** 2 + (rv ** 2).sum((-1, -2))
        c_lim = (torch.relu(q - Q_HI.to(self.dev)) ** 2 + torch.relu(Q_LO.to(self.dev) - q) ** 2).sum((-1, -2))
        return w_coll * c_coll + w_smooth * c_gp + w_lim * c_lim

    # ---------- sampling ----------
    @torch.no_grad()
    def sample(self, start, goal, n, obs=None, w_coll=0.0, w_smooth=0.0, n_guide=5, guide_frac=0.5,
               n_post=5, record=False):
        """start/goal (7,) radians. Returns un-normalised trajectories (n,H,14) and optional x0 snapshots."""
        ends = self.nz.norm(torch.tensor(np.stack([np.r_[start, np.zeros(DOF)], np.r_[goal, np.zeros(DOF)]]),
                                         dtype=torch.float32, device=self.dev))
        x = torch.randn(n, H, 2 * DOF, device=self.dev)
        guide = obs is not None and (w_coll > 0 or w_smooth > 0)
        snaps = []

        def fix(x): x[:, 0], x[:, -1] = ends[0], ends[1]; return x

        def guide_step(x):
            for _ in range(n_guide):
                with torch.enable_grad():
                    xg = x.detach().requires_grad_(True)
                    g, = torch.autograd.grad(self.costs(xg, obs, w_coll, w_smooth).sum(), xg)
                x = fix((x - g).clamp(-1.5, 1.5))
            return x

        x = fix(x)
        c0 = self.context(ends[0:1].expand(n, -1), ends[1:2].expand(n, -1))
        for i in reversed(range(self.T)):
            mu = fix(self.mean(x, i, c0))
            if guide and i < math.ceil(guide_frac * self.T):     # guide only in the last part of denoising
                mu = guide_step(mu)
            x = fix(mu + (self.sigma[i] * torch.randn_like(x) if i > 0 else 0))
            if record: snaps.append(self.nz.unnorm(x).cpu())
        if guide:                                                  # a few noise-free guided steps at t=0
            for _ in range(n_post):
                x = guide_step(fix(self.mean(x, 0, c0)))
        return self.nz.unnorm(x), snaps
