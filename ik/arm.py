"""Redundant 4-link planar arm. Reaching a 2D point leaves 2 free degrees of freedom, so every
reachable target has a continuum of valid joint configurations: a natural multimodal problem."""
import math, torch, torch.nn.functional as F

LINKS = torch.tensor([0.35, 0.30, 0.20, 0.15])                         # total reach 1.0
LIMITS = torch.tensor([math.pi, 0.8 * math.pi, 0.8 * math.pi, 0.8 * math.pi])  # |q_i| <= limit
DOF = 4


def fk(q):
    """q (B, 4) radians -> joint positions (B, 5, 2), base at origin."""
    L = LINKS.to(q.device)
    a = torch.cumsum(q, -1)
    steps = torch.stack([L * a.cos(), L * a.sin()], -1)
    return torch.cat([torch.zeros_like(steps[:, :1]), torch.cumsum(steps, 1)], 1)


def to_q(xn): return xn * LIMITS.to(xn.device)        # normalised [-1,1] -> radians
def to_n(q): return q / LIMITS.to(q.device)


def random_q(n, device="cpu"): return (torch.rand(n, DOF, device=device) * 2 - 1) * LIMITS.to(device)


def reach_cost(xn, target):
    return ((fk(to_q(xn))[:, -1] - target) ** 2).sum(-1)


def link_points(q, k=6):
    """Points sampled along every link (B, 4*k, 2), used for obstacle checks."""
    j = fk(q)
    a = torch.linspace(0, 1, k, device=q.device)[None, None, :, None]
    return (j[:, :-1, None] * (1 - a) + j[:, 1:, None] * a).reshape(q.shape[0], -1, 2)


def obstacle_cost(xn, obs, margin=0.04):
    """obs (M, 3) circles; squared penetration of the arm's links."""
    d = (link_points(to_q(xn))[:, :, None] - obs[None, None, :, :2]).norm(dim=-1)
    return (F.relu(obs[:, 2] + margin - d) ** 2).sum((1, 2))
