"""Benchmark for the MPD reproduction on the MuJoCo Panda (paper protocol: 100 test contexts x 100 samples).

Methods: RRT-Connect (+shortcut/smoothing), GPMP-style trajectory optimisation from GP-prior samples,
diffusion prior without guidance (DPrior), MPD (diffusion + cost guidance). Collision ground truth is
MuJoCo's exact mesh collision, checked densely between waypoints (stricter than waypoint-only checking).
Usage:  python -m mpd.evaluate tune | bench"""
import sys, os, time, json
import numpy as np, torch
from multiprocessing import Pool
from core.diffusion import get_device
from mpd.env import Checker, sample_free, obstacle_tensor, DOF, H, Q_LO, Q_HI
from mpd.model import MPD, Normalizer, build_net, DT
from mpd import expert

OUT = "results/mpd"
dev = torch.device("cpu") if os.environ.get("MPD_CPU") else get_device()


def load(name):
    ck = torch.load(f"checkpoints/{name}.pt", map_location=dev, weights_only=False)
    cond = ck.get("cond", False); net = build_net(dev, cond); net.load_state_dict(ck["net"]); net.eval()
    return MPD(net, Normalizer(ck["vmax"], dev), dev, cond=cond)


def contexts(n, seed, extra=False):
    ch = Checker(extra, margin=expert.MARGIN); rng = np.random.default_rng(seed); out = []
    while len(out) < n:
        s, g = sample_free(ch, rng, 2)
        if np.abs(s - g).max() >= 1.0: out.append((s, g))
    return out


# ---------------- collision checking in parallel ----------------
_CH = {}
def _check(args):
    Q, extra = args
    if extra not in _CH: os.nice(10) if not _CH else None; _CH[extra] = Checker(extra)
    ch = _CH[extra]
    return ch.path_free(Q), ch.in_collision_frac(Q)


def metrics(trajs, pool, extra, t_sec):
    """trajs (N,H,7) joint positions for ONE context -> dict of the paper's metrics (+ free fraction)."""
    res = pool.map(_check, [(q, extra) for q in trajs])
    free = np.array([r[0] for r in res]); inter = np.array([r[1] for r in res])
    m = {"T": t_sec, "S": float(free.any()) * 100, "free%": free.mean() * 100, "I": inter.mean() * 100}
    F = trajs[free]
    if len(F):
        m["PL"] = float(np.linalg.norm(np.diff(F, axis=1), axis=-1).sum(1).mean())
        m["smooth"] = float((np.linalg.norm(F[:, 2:] - 2 * F[:, 1:-1] + F[:, :-2], axis=-1) ** 2).sum(1).mean())
        m["Var"] = float(F.var(0).sum()) if len(F) > 1 else 0.0
    return m, free


def agg(rows):
    keys = sorted({k for r in rows for k in r})
    return {k: (float(np.mean([r[k] for r in rows if k in r])), float(np.std([r[k] for r in rows if k in r]))) for k in keys}


# ---------------- methods ----------------
def run_mpd(model, s, g, n, obs, w):
    if dev.type == "mps": torch.mps.synchronize()
    t = time.time()
    x, _ = model.sample(s, g, n, obs=obs, **w)
    q = x[..., :DOF].cpu().numpy()
    return q, time.time() - t


def run_gpmp(model, s, g, n, obs, iters=300, lr=0.02, w_coll=1.0, w_smooth=1e-3):
    """GPMP-style baseline: n samples from a GP prior around the straight line, optimised with Adam on the same
    collision + GP-smoothness + joint-limit costs that MPD uses for guidance (no learned prior)."""
    t = time.time(); nz = model.nz
    a = torch.linspace(0, 1, H, device=dev)[:, None]
    s_, g_ = torch.tensor(s, dtype=torch.float32, device=dev), torch.tensor(g, dtype=torch.float32, device=dev)
    q = s_ + a * (g_ - s_)
    bridge = torch.cumsum(torch.randn(n, H, DOF, device=dev), 1) * 0.15                 # Brownian bridge noise
    bridge = bridge - a * bridge[:, -1:]
    q = (q + bridge).clamp(Q_LO.to(dev), Q_HI.to(dev)); q[:, 0], q[:, -1] = s_, g_
    q = q.requires_grad_(True); opt = torch.optim.Adam([q], lr)
    mask = torch.ones(1, H, 1, device=dev); mask[:, 0] = mask[:, -1] = 0
    for _ in range(iters):
        v = torch.diff(q, dim=1, prepend=q[:, :1]) / DT
        c = model.costs(nz.norm(torch.cat([q, v], -1)), obs, w_coll, w_smooth).sum()
        opt.zero_grad(); c.backward(); q.grad *= mask; opt.step()
    return q.detach().cpu().numpy(), time.time() - t


def _rrt_job(args):
    s, g, seed, extra = args
    os.nice(10)
    ch = Checker(extra); rng = np.random.default_rng(seed); t = time.time()
    Q = expert.expert(ch, s, g, rng)
    return Q, time.time() - t


def run_rrt(s, g, n, pool, extra, seed):
    out = pool.map(_rrt_job, [(s, g, seed * 1000 + k, extra) for k in range(n)])
    Q = np.stack([q if q is not None else np.linspace(s, g, H) for q, _ in out])
    return Q, float(np.sum([t for _, t in out]))


# ---------------- experiments ----------------
W_DEFAULT = {"w_coll": 0.02, "w_smooth": 1e-4, "n_guide": 5, "guide_frac": 0.5, "n_post": 5}
if os.path.exists(f"{OUT}/guidance.json"): W_DEFAULT.update(json.load(open(f"{OUT}/guidance.json")))


def evaluate(method, ctxs, extra, pool, model=None, n=100, w=None, guide_obs=True, seed=0):
    obs = obstacle_tensor(extra if guide_obs else False, dev)
    rows = []; torch.manual_seed(seed)
    for k, (s, g) in enumerate(ctxs):
        if method == "mpd": q, t = run_mpd(model, s, g, n, obs, w or W_DEFAULT)
        elif method == "dprior": q, t = run_mpd(model, s, g, n, None, {})
        elif method == "gpmp": q, t = run_gpmp(model, s, g, n, obs)
        elif method == "rrt": q, t = run_rrt(s, g, n, pool, extra, seed + k)
        rows.append(metrics(q, pool, extra, t)[0])
    return agg(rows)


def fmt(name, a):
    g = lambda k: f"{a[k][0]:.1f}±{a[k][1]:.1f}" if k in a else "-"
    return f"| {name} | {a['T'][0]:.2f}s | {g('S')} | {g('free%')} | {g('I')} | {g('PL')} | {g('smooth')} | {g('Var')} |"


HDR = "| Method | T | S (%) | collision-free samples (%) | I (%) | PL | smoothness | Var |\n|---|---|---|---|---|---|---|---|"


def tune():
    """Small guidance-weight sweep on validation contexts (seed 777, NOT the test contexts)."""
    model = load("mpd2500"); ctxs = contexts(12, 777); res = {}
    with Pool(8) as pool:
        for wc in [0.005, 0.02, 0.05]:
            for ws in [0.0, 1e-4]:
                w = dict(W_DEFAULT, w_coll=wc, w_smooth=ws)
                a = evaluate("mpd", ctxs, False, pool, model, 64, w)
                res[f"{wc}/{ws}"] = a; print(f"w_coll {wc} w_smooth {ws}: free% {a['free%'][0]:.1f} S {a['S'][0]:.0f} smooth {a.get('smooth', (0,))[0]:.3f}", flush=True)
    json.dump(res, open(f"{OUT}/tune.json", "w"), indent=1)
    # pick: most collision-free samples; ties (within 1 point) broken by smoothness
    top = max(a["free%"][0] for a in res.values())
    key = min((k for k, a in res.items() if a["free%"][0] >= top - 1), key=lambda k: res[k].get("smooth", (9e9,))[0])
    wc, ws = map(float, key.split("/"))
    json.dump({"w_coll": wc, "w_smooth": ws}, open(f"{OUT}/guidance.json", "w")); print("chosen", key, flush=True)


def ablate():
    """Ablations on the Panda Spheres test contexts: data size (500 vs 2500 contexts) and conditioning."""
    test = contexts(100, 999); lines = []
    with Pool(8) as pool:
        for n in ["mpd500", "mpd2500_inpaint"]:
            if not os.path.exists(f"checkpoints/{n}.pt"): continue
            mdl = load(n)
            for meth, lab in [("dprior", "prior only"), ("mpd", "MPD")]:
                a = evaluate(meth, test, False, pool, mdl, 100, W_DEFAULT); lines.append(fmt(f"{n}: {lab}", a)); print(lines[-1], flush=True)
    open(f"{OUT}/ablation.md", "w").write(HDR + "\n" + "\n".join(lines) + "\n")


def bench(w):
    os.makedirs(OUT, exist_ok=True)
    test = contexts(100, 999); test_x = contexts(100, 998, extra=True)
    m2500 = load("mpd2500")
    extra_models = []   # ablation models are evaluated separately by ablate()
    lines, table = [HDR], {}
    with Pool(8) as pool:
        for env, ctxs, extra in [("Panda Spheres", test, False), ("Panda Spheres + Extra Obstacles", test_x, True)]:
            lines.append(f"| **{env}** | | | | | | | |")
            runs = [("RRT-Connect + smoothing (20/ctx)", "rrt", None, 20), ("GPMP-style trajopt (no learned prior)", "gpmp", m2500, 100),
                    ("Diffusion prior, no guidance", "dprior", m2500, 100), ("**MPD (diffusion + guidance)**", "mpd", m2500, 100)]
            for n, mdl in extra_models:
                runs += [(f"ablation {n}: prior", "dprior", mdl, 100), (f"ablation {n}: MPD", "mpd", mdl, 100)]
            for name, meth, model, n in runs:
                t = time.time(); a = evaluate(meth, ctxs, extra, pool, model, n, w)
                table[f"{env} / {name}"] = a; lines.append(fmt(name, a))
                print(lines[-1], f"  ({time.time() - t:.0f}s)", flush=True)
                json.dump(table, open(f"{OUT}/metrics.json", "w"), indent=1)
    open(f"{OUT}/table.md", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "tune": tune()
    elif sys.argv[1] == "ablate": ablate()
    else:
        w = dict(W_DEFAULT, **json.loads(sys.argv[2])) if len(sys.argv) > 2 else W_DEFAULT
        bench(w)
