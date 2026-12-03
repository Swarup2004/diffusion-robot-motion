"""2D point-robot world: random circular obstacles in [-1,1]^2, an expert demo generator,
collision checks (numpy for data/eval, torch for diffusion guidance)."""
import numpy as np
import torch, torch.nn.functional as F

H, K, ROBOT_R = 64, 3, 0.03          # waypoints per trajectory, obstacles per scene, robot radius
CDIM = 4 + 3 * K                     # cond = [start, goal, (x, y, r) * K]
_t = np.linspace(0, 1, 200)[:, None]
_BERN = np.concatenate([(1 - _t) ** 3, 3 * (1 - _t) ** 2 * _t, 3 * (1 - _t) * _t ** 2, _t ** 3], 1)  # (200, 4)


def sample_scene(rng, min_dist=0.3):
    while True:
        s, g = rng.uniform(-0.9, 0.9, (2, 2))
        if np.linalg.norm(s - g) > min_dist: break
    obs = []
    while len(obs) < K:
        # most obstacles sit near the straight line so the scene actually needs planning
        c = s + rng.uniform(0.2, 0.8) * (g - s) + rng.normal(0, 0.12, 2) if rng.random() < 0.7 else rng.uniform(-0.9, 0.9, 2)
        r = rng.uniform(0.08, 0.25)
        if min(np.linalg.norm(c - s), np.linalg.norm(c - g)) > r + ROBOT_R + 0.04: obs.append([*c, r])
    obs = np.array(obs)
    return s, g, obs[np.argsort(obs[:, 0])]


def collides(paths, obs, margin=ROBOT_R):
    """paths (N, T, 2), obs (K, 3) -> bool (N,): any point inside an inflated obstacle or outside bounds."""
    d = np.linalg.norm(paths[:, :, None, :] - obs[None, None, :, :2], axis=-1) - obs[:, 2]
    return (d < margin).any((1, 2)) | (np.abs(paths) > 1.0).any((1, 2))


def resample(p, n=H):
    """Re-parameterise a dense polyline (T, 2) to n points evenly spaced in arc length."""
    cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    u = np.linspace(0, cum[-1], n)
    return np.stack([np.interp(u, cum, p[:, 0]), np.interp(u, cum, p[:, 1])], 1)


def expert_demo(rng, s, g, obs, n_cand=256, slack=1.1):
    """Sampling-based planner: random cubic Bezier curves, keep collision-free ones, then pick
    uniformly among those within `slack` x the shortest. Near-equal alternatives (left vs right of
    an obstacle) are chosen at random, which makes the demo distribution genuinely multimodal."""
    mid = s + (g - s) * np.array([[1 / 3], [2 / 3]])
    ctrl = np.where(rng.random((n_cand, 1, 1)) < 0.5, mid + rng.normal(0, 0.5, (n_cand, 2, 2)),
                    rng.uniform(-1.2, 1.2, (n_cand, 2, 2)))
    P = np.concatenate([np.broadcast_to(s, (n_cand, 1, 2)), ctrl, np.broadcast_to(g, (n_cand, 1, 2))], 1)
    dense = np.einsum("tk,nkd->ntd", _BERN, P)
    ok = ~collides(dense, obs, ROBOT_R + 0.01)
    if not ok.any(): return None
    dense = dense[ok]
    L = np.linalg.norm(np.diff(dense, axis=1), axis=-1).sum(1)
    pick = rng.choice(np.flatnonzero(L <= slack * L.min()))
    return resample(dense[pick])


def make_cond(s, g, obs): return np.concatenate([s, g, obs.ravel()]).astype(np.float32)


def generate(n, seed=0):
    rng, X, C = np.random.default_rng(seed), [], []
    while len(X) < n:
        s, g, obs = sample_scene(rng)
        p = expert_demo(rng, s, g, obs)
        if p is not None: X.append(p.astype(np.float32)); C.append(make_cond(s, g, obs))
    return np.stack(X), np.stack(C)


# ---------- evaluation helpers ----------
def densify(p, k=8):
    a = np.linspace(0, 1, k, endpoint=False)[:, None]
    seg = p[:-1, None] * (1 - a) + p[1:, None] * a
    return np.concatenate([seg.reshape(-1, 2), p[-1:]])


def success(p, obs):
    """Collision-free (checked on a densified path so 'teleporting' through obstacles fails)."""
    return not collides(densify(p)[None], obs, margin=0.0)[0]


def length(p): return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def jerk(p): return float((np.diff(p, 2, axis=0) ** 2).sum(1).mean())


# ---------- torch costs for guidance ----------
def fix_endpoints(x, c):
    x = x.clone(); x[:, 0] = c[:, 0:2]; x[:, -1] = c[:, 2:4]; return x


def collision_cost(x, obs, margin=ROBOT_R + 0.03):
    """x (B, H, 2), obs (B, M, 3) -> (B,) squared penetration into inflated obstacles + bounds."""
    d = (x[:, :, None, :] - obs[:, None, :, :2]).norm(dim=-1)
    pen = F.relu(obs[:, None, :, 2] + margin - d)
    return (pen ** 2).sum((1, 2)) + (F.relu(x.abs() - 0.98) ** 2).sum((1, 2))


def smooth_cost(x): return ((x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]) ** 2).sum((1, 2))
