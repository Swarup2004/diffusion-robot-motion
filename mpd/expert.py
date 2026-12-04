"""Expert demonstrations for the MPD reproduction: RRT-Connect -> shortcutting -> resampling to H
waypoints -> collision-checked smoothing (a cheap stand-in for the paper's GPMP optimisation stage).
Also used as the RRT-Connect baseline. Usage: python -m mpd.expert  (generates data/mpd_demos.npz)"""
import os, sys, time
import numpy as np
from multiprocessing import Pool
from mpd.env import Checker, sample_free, Q_LO, Q_HI, H, DOF

LO, HI = Q_LO.numpy(), Q_HI.numpy()
STEP = 0.25          # RRT extension step (rad, inf-norm)
RES = 0.03           # edge collision-check resolution (rad)


def _edge_free(ch, a, b):
    n = max(1, int(np.ceil(np.abs(b - a).max() / RES)))
    for s in np.linspace(0, 1, n + 1)[1:]:
        if ch.collides(a + s * (b - a)): return False
    return True


class Tree:
    def __init__(self, root):
        self.V = np.zeros((4096, DOF)); self.P = np.zeros(4096, int); self.V[0] = root; self.n = 1

    def add(self, q, parent):
        if self.n == len(self.V):
            self.V = np.concatenate([self.V, np.zeros_like(self.V)]); self.P = np.concatenate([self.P, np.zeros_like(self.P)])
        self.V[self.n] = q; self.P[self.n] = parent; self.n += 1; return self.n - 1

    def nearest(self, q):
        return int(np.argmin(np.abs(self.V[:self.n] - q).max(1)))

    def path(self, i):
        out = []
        while True:
            out.append(self.V[i])
            if i == 0: return out[::-1]
            i = self.P[i]


def _extend(ch, T, q):
    """One step towards q. Returns (status, idx) with status in {'reached','advanced','trapped'}."""
    i = T.nearest(q); a = T.V[i]; d = q - a; dist = np.abs(d).max()
    new = q if dist <= STEP else a + d * (STEP / dist)
    if not _edge_free(ch, a, new): return "trapped", i
    j = T.add(new, i)
    return ("reached" if dist <= STEP else "advanced"), j


def _connect(ch, T, q):
    while True:
        s, j = _extend(ch, T, q)
        if s != "advanced": return s, j


def rrt_connect(ch, s, g, rng, max_iter=4000):
    A, B = Tree(s), Tree(g); a_is_start = True
    for _ in range(max_iter):
        qr = rng.uniform(LO, HI)
        st, j = _extend(ch, A, qr)
        if st != "trapped":
            st2, k = _connect(ch, B, A.V[j])
            if st2 == "reached":
                pa, pb = A.path(j), B.path(k)
                path = pa + pb[::-1][1:] if a_is_start else pb + pa[::-1][1:]
                return np.array(path)
        A, B = B, A; a_is_start = not a_is_start
    return None


def shortcut(ch, P, rng, iters=60):
    P = list(P)
    for _ in range(iters):
        if len(P) < 3: break
        i, j = sorted(rng.choice(len(P), 2, replace=False))
        if j - i < 2: continue
        if _edge_free(ch, P[i], P[j]): P = P[:i + 1] + P[j:]
    return np.array(P)


def resample(P, n=H):
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1); s = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, P[:, k]) for k in range(DOF)], 1)


def smooth(ch, Q, iters=40, w=0.3):
    """Laplacian smoothing (gradient steps on sum ||q_{t+1}-q_t||^2) accepted only while collision-free."""
    for _ in range(iters):
        N = Q.copy(); N[1:-1] += w * (Q[:-2] + Q[2:] - 2 * Q[1:-1])
        N = np.clip(N, LO, HI)
        if not ch.path_free(N): w *= 0.5
        else: Q = N
        if w < 0.02: break
    return Q


def expert(ch, s, g, rng):
    P = rrt_connect(ch, s, g, rng)
    if P is None: return None
    Q = smooth(ch, resample(shortcut(ch, P, rng)))
    return Q if ch.path_free(Q) else None


MARGIN = 0.05   # expert clearance from obstacles/floor (the paper's GPMP stage optimises with a margin too)


def _context_job(args):
    seed, n_traj = args
    os.nice(10)
    rng = np.random.default_rng(seed); ch = Checker(margin=MARGIN)
    while True:
        s, g = sample_free(ch, rng, 2)
        if np.abs(s - g).max() < 1.0: continue          # skip trivially close contexts
        out = []
        for _ in range(n_traj * 2):
            Q = expert(ch, s, g, rng)
            if Q is not None: out.append(Q)
            if len(out) == n_traj: return s, g, np.stack(out)
        # context too hard for RRT within budget -> draw another


def generate(n_ctx=500, n_traj=20, seed=0, procs=8):
    t = time.time()
    with Pool(procs) as pool:
        res = []
        for k, r in enumerate(pool.imap_unordered(_context_job, [(seed * 100000 + i, n_traj) for i in range(n_ctx)])):
            res.append(r)
            if (k + 1) % 25 == 0: print(f"  {k + 1}/{n_ctx} contexts  {time.time() - t:.0f}s", flush=True)
    S = np.stack([r[0] for r in res]); G = np.stack([r[1] for r in res]); X = np.stack([r[2] for r in res])
    return S, G, X


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    S, G, X = generate(n, 20)
    np.savez_compressed("data/mpd_demos.npz", S=S, G=G, X=X)
    print("saved", X.shape, flush=True)
