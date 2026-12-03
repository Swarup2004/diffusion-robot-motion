"""Evaluate the trajectory diffusion planner and produce all figures/GIFs.
Usage: python -m planner.evaluate [--n 300]"""
import argparse, json, os
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from core.diffusion import Diffusion, TemporalUNet, mlp, get_device
from planner.env import (sample_scene, expert_demo, make_cond, success, length, jerk, fix_endpoints,
                         collision_cost, smooth_cost, resample, H, K, CDIM)

dev = get_device(); OUT = "results/planner"
diff = Diffusion(100, dev)
ck = torch.load("checkpoints/planner.pt", map_location=dev)
model = TemporalUNet(2, CDIM).to(dev); model.load_state_dict(ck["diffusion"]); model.eval()
bc = mlp(CDIM, H * 2).to(dev); bc.load_state_dict(ck["bc"]); bc.eval()
C_DEMO, C_BC, C_DIFF, C_GUIDE = "#888888", "#d62728", "#1f77b4", "#2ca02c"


def plan(cond, n=16, guide_obs=None, scale=0.0, record_every=0):
    """Sample n trajectories per scene. cond (13,) or batched (S,13). guide_obs (M,3) or (S,M,3):
    obstacles used by the guidance cost, which may include obstacles the model is NOT conditioned on.
    Returns (n,H,2) for one scene or (S,n,H,2) for a batch."""
    single = np.ndim(cond) == 1
    c = torch.tensor(np.atleast_2d(cond), device=dev).repeat_interleave(n, 0)
    cost = None
    if guide_obs is not None:
        go = np.asarray(guide_obs, dtype=np.float32)
        o = torch.tensor(go[None] if single else go, device=dev).repeat_interleave(n, 0)
        cost = lambda x, i: collision_cost(x, o) + 1e-3 * smooth_cost(x)
    x, snaps = diff.sample(model, c, (len(c), H, 2), fix=fix_endpoints, cost=cost, scale=scale, record_every=record_every)
    x = x.cpu().numpy().reshape(-1, n, H, 2)
    return (x[0] if single else x), snaps


def best(paths, obs):
    """Cheap best-of-N selection."""
    return paths[best_index(paths, obs)]


def best_index(paths, obs):
    """Collision-free (densified check) first, then least penetration, then shortest."""
    o = torch.tensor(obs, dtype=torch.float32)[None].repeat(len(paths), 1, 1)
    bad = np.array([not success(p, obs) for p in paths], float)
    score = bad * 1e3 + collision_cost(torch.tensor(paths), o, margin=0.0).numpy() * 1e3 + np.array([length(p) for p in paths])
    return int(score.argmin())


def bc_plan(cond):
    with torch.no_grad(): return bc(torch.tensor(cond, device=dev)[None]).view(H, 2).cpu().numpy()


def draw(ax, s, g, obs, extra=None, title=None):
    for o in obs: ax.add_patch(plt.Circle(o[:2], o[2], color="#444", alpha=0.85))
    for o in (extra if extra is not None else []): ax.add_patch(plt.Circle(o[:2], o[2], color="#ff7f0e", alpha=0.85))
    ax.plot(*s, "o", c="k", ms=7); ax.plot(*g, "*", c="gold", mec="k", ms=14)
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    if title: ax.set_title(title, fontsize=10)


def benchmark_scenes(n, rng=None):
    rng, scenes = rng or np.random.default_rng(1234), []
    while len(scenes) < n:
        s, g, obs = sample_scene(rng); demo = expert_demo(rng, s, g, obs)
        if demo is not None: scenes.append((s, g, obs, demo))
    return scenes


def benchmark(n):
    rng = np.random.default_rng(1234)
    keys = ["BC (MLP regression)", "Diffusion, 1 sample", "Diffusion, best of 16", "Diffusion + guidance, best of 16"]
    unseen = ["Diffusion, best of 16 (blind)", "Diffusion + guidance, best of 16"]
    R = {k: {"succ": [], "len_ratio": [], "jerk": []} for k in keys + ["unseen: " + u for u in unseen]}
    scenes = benchmark_scenes(n, rng)

    def rec(k, p, obs, demo):
        ok = success(p, obs); R[k]["succ"].append(ok)
        if ok: R[k]["len_ratio"].append(length(p) / length(demo)); R[k]["jerk"].append(jerk(p))

    B = 25  # scenes per GPU batch (x16 samples each)
    for i in range(0, n, B):
        chunk = scenes[i:i + B]
        conds = np.stack([make_cond(s, g, o) for s, g, o, _ in chunk])
        obs_b = np.stack([o for _, _, o, _ in chunk])
        # Unseen obstacle: drop a new obstacle on the expert path; the network is not told about it.
        allo_b = np.stack([np.concatenate([o, [[*d[H // 2] + rng.normal(0, 0.03, 2), 0.12]]]) for _, _, o, d in chunk])
        P, _ = plan(conds, 16); PG, _ = plan(conds, 16, obs_b, 0.05); PU, _ = plan(conds, 16, allo_b, 0.05)
        for j, (s, g, obs, demo) in enumerate(chunk):
            rec(keys[0], bc_plan(conds[j]), obs, demo)
            rec(keys[1], P[j, 0], obs, demo); rec(keys[2], best(P[j], obs), obs, demo)
            rec(keys[3], best(PG[j], obs), obs, demo)
            rec("unseen: " + unseen[0], best(P[j], obs), allo_b[j], demo)  # can only rank by obstacles it knows
            rec("unseen: " + unseen[1], best(PU[j], allo_b[j]), allo_b[j], demo)
        print(f"  {i + len(chunk)}/{n}", flush=True)
    table = {k: {"success_%": 100 * np.mean(v["succ"]), "length_vs_expert": float(np.mean(v["len_ratio"] or [np.nan])),
                 "mean_sq_accel": float(np.mean(v["jerk"] or [np.nan]))} for k, v in R.items()}
    return table, scenes


def fig_grid(scenes):
    fig, axs = plt.subplots(2, 4, figsize=(14, 7.2))
    for ax, (s, g, obs, demo) in zip(axs.ravel(), scenes):
        cond = make_cond(s, g, obs); draw(ax, s, g, obs)
        for p in plan(cond, 8, obs, 0.05)[0]: ax.plot(*p.T, c=C_DIFF, lw=1.2, alpha=0.7)
        ax.plot(*demo.T, "--", c=C_DEMO, lw=1.5); ax.plot(*bc_plan(cond).T, c=C_BC, lw=2)
    axs[0, 0].plot([], [], "--", c=C_DEMO, label="expert demo"); axs[0, 0].plot([], [], c=C_BC, label="BC (MLP)")
    axs[0, 0].plot([], [], c=C_DIFF, label="diffusion samples"); axs[0, 0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Held-out scenes: 8 diffusion samples per scene vs. behaviour cloning", fontsize=13)
    fig.tight_layout(); fig.savefig(f"{OUT}/samples_grid.png", dpi=130, bbox_inches="tight"); plt.close(fig)


def fig_multimodal():
    """Symmetric scene: demos go left or right with equal probability. Regression averages them."""
    s, g = np.array([-0.8, 0.0]), np.array([0.8, 0.0])
    obs = np.array([[-0.75, 0.85, 0.1], [0.0, 0.0, 0.25], [0.75, -0.85, 0.1]])
    cond = make_cond(s, g, obs)
    P, _ = plan(cond, 64)
    pb = bc_plan(cond)
    up = (P[:, H // 2, 1] > 0).mean()
    rng = np.random.default_rng(0); demos = [expert_demo(rng, s, g, obs) for _ in range(20)]
    PG, _ = plan(cond, 64, obs, 0.05)
    upg = (PG[:, H // 2, 1] > 0).mean()
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.6))
    draw(axs[0], s, g, obs, title="Expert demos (20)")
    for d in demos: axs[0].plot(*d.T, c=C_DEMO, lw=1, alpha=0.8)
    draw(axs[1], s, g, obs, title=f"BC regression: averages the modes\n(collision: {not success(pb, obs)})")
    axs[1].plot(*pb.T, c=C_BC, lw=2.5)
    draw(axs[2], s, g, obs, title=f"Diffusion (64 samples): {100 * up:.0f}% above / {100 * (1 - up):.0f}% below\n"
                                   f"collision-free: {np.mean([success(p, obs) for p in P]) * 100:.0f}%")
    for p in P: axs[2].plot(*p.T, c=C_DIFF, lw=1, alpha=0.5)
    draw(axs[3], s, g, obs, title=f"Diffusion + collision guidance: {100 * upg:.0f}% / {100 * (1 - upg):.0f}%\n"
                                   f"collision-free: {np.mean([success(p, obs) for p in PG]) * 100:.0f}%")
    for p in PG: axs[3].plot(*p.T, c=C_GUIDE, lw=1, alpha=0.5)
    fig.tight_layout(); fig.savefig(f"{OUT}/multimodality.png", dpi=130, bbox_inches="tight"); plt.close(fig)
    return {"bc_collides": bool(not success(pb, obs)), "diffusion_frac_above": float(up),
            "diffusion_collision_free_%": float(np.mean([success(p, obs) for p in P]) * 100),
            "guided_frac_above": float(upg), "guided_collision_free_%": float(np.mean([success(p, obs) for p in PG]) * 100)}


def fig_unseen(scenes):
    fig, axs = plt.subplots(2, 3, figsize=(11, 7.4))
    rng = np.random.default_rng(7)
    picked = []
    for s, g, obs, demo in scenes[8:]:  # show scenes where the blind planner actually hits the new obstacle
        new = np.array([[*demo[H // 2], 0.12]]); allo = np.concatenate([obs, new])
        hits = np.mean([not success(p, allo) for p in plan(make_cond(s, g, obs), 8)[0]])
        if hits >= 0.6: picked.append((s, g, obs, new, allo))
        if len(picked) == 3: break
    for j, (s, g, obs, new, allo) in enumerate(picked):
        cond = make_cond(s, g, obs)
        for i, (sc, name) in enumerate([(0.0, "no guidance"), (0.05, "collision guidance")]):
            ax = axs[i, j]; draw(ax, s, g, obs, extra=new, title=name)
            for p in plan(cond, 8, allo if sc else None, sc)[0]:
                ax.plot(*p.T, c=C_GUIDE if sc else C_DIFF, lw=1.2, alpha=0.75)
    fig.suptitle("Orange obstacle is NOT in the model's conditioning: test-time guidance avoids it", fontsize=12)
    fig.tight_layout(); fig.savefig(f"{OUT}/unseen_obstacle_guidance.png", dpi=130, bbox_inches="tight"); plt.close(fig)


def gif_denoise(scene):
    s, g, obs, _ = scene
    _, snaps = plan(make_cond(s, g, obs), 12, record_every=2)
    fig, ax = plt.subplots(figsize=(5, 5)); lines = []

    def frame(k):
        ax.clear(); draw(ax, s, g, obs, title=f"denoising step {100 - 2 * k if k else 100}/100")
        for p in snaps[k].numpy(): ax.plot(*p.T, c=C_DIFF, lw=1.2, alpha=0.8)
    frames = list(range(len(snaps))) + [len(snaps) - 1] * 10
    FuncAnimation(fig, frame, frames=frames).save(f"{OUT}/denoising.gif", writer=PillowWriter(fps=12))
    plt.close(fig)


def gif_closed_loop():
    """Receding-horizon control with a moving obstacle: replan every tick from the current state,
    execute a short step along the plan. Selection favours plans consistent with the previous one."""
    s, g = np.array([-0.85, -0.1]), np.array([0.85, 0.1])
    static = np.array([[-0.3, 0.45, 0.2], [0.35, -0.45, 0.2]])
    pos, prev, hist, frames, step = s.copy(), None, [s.copy()], [], 0.045
    min_clear = np.inf
    for tick in range(80):
        mov = np.array([0.0, 0.55 * np.sin(tick * 0.12), 0.17])
        obs = np.concatenate([static, mov[None]]); obs = obs[np.argsort(obs[:, 0])]
        if np.linalg.norm(g - pos) < 0.12: break
        P, _ = plan(make_cond(pos, g, obs), 16, obs, 0.05)
        o = torch.tensor(obs, dtype=torch.float32)[None].repeat(16, 1, 1)
        score = collision_cost(torch.tensor(P), o, margin=0.03).numpy() * 1e3 + np.array([length(p) for p in P])
        if prev is not None:  # temporal consistency: stay in the same homotopy class if possible
            score += 0.5 * np.linalg.norm(P - prev[None], axis=-1).mean(1)
        plan_ = P[score.argmin()]
        cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(plan_, axis=0), axis=1))])
        nxt = np.array([np.interp(step, cum, plan_[:, d]) for d in range(2)])
        pos = nxt; hist.append(pos.copy())
        prev = resample(plan_[np.searchsorted(cum, step):] if np.searchsorted(cum, step) < H - 2 else plan_)
        min_clear = min(min_clear, float((np.linalg.norm(obs[:, :2] - pos, axis=1) - obs[:, 2]).min()))
        frames.append((obs, P, plan_, np.array(hist)))
    fig, ax = plt.subplots(figsize=(5, 5))

    def frame(k):
        obs, P, pl, h = frames[k]; ax.clear(); draw(ax, s, g, obs, title=f"closed-loop replanning, tick {k}")
        for p in P: ax.plot(*p.T, c=C_DIFF, lw=0.6, alpha=0.3)
        ax.plot(*pl.T, c=C_GUIDE, lw=2); ax.plot(*h.T, c="k", lw=2); ax.plot(*h[-1], "o", c="k", ms=8)
    FuncAnimation(fig, frame, frames=list(range(len(frames))) + [len(frames) - 1] * 12).save(
        f"{OUT}/closed_loop.gif", writer=PillowWriter(fps=10))
    plt.close(fig)
    return {"reached_goal": bool(np.linalg.norm(g - pos) < 0.12), "ticks": len(frames), "min_clearance": min_clear}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--figs-only", action="store_true", help="reuse benchmark numbers from metrics.json")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True); torch.manual_seed(0)
    if a.figs_only:
        table, scenes = json.load(open(f"{OUT}/metrics.json"))["benchmark"], benchmark_scenes(a.n)
    else:
        table, scenes = benchmark(a.n)
    res = {"benchmark": table, "multimodal_scene": fig_multimodal(), "closed_loop": gif_closed_loop()}
    fig_grid(scenes[:8]); fig_unseen(scenes); gif_denoise(scenes[2])
    json.dump(res, open(f"{OUT}/metrics.json", "w"), indent=2)
    print(f"\n{'method':45s} {'success %':>9s} {'len/expert':>10s} {'accel^2':>9s}")
    for k, v in table.items():
        print(f"{k:45s} {v['success_%']:9.1f} {v['length_vs_expert']:10.3f} {v['mean_sq_accel']:9.5f}")
    print(json.dumps({k: res[k] for k in ["multimodal_scene", "closed_loop"]}, indent=1))


if __name__ == "__main__":
    main()
