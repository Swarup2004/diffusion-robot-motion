"""Evaluate diffusion IK: accuracy, diversity, baseline comparison, obstacle-aware IK via guidance.
Usage: python -m ik.evaluate"""
import json, os
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from core.diffusion import Diffusion, MLPDenoiser, mlp, get_device
from ik.arm import fk, random_q, to_q, to_n, reach_cost, obstacle_cost, LIMITS, DOF

dev = get_device(); OUT = "results/ik"
diff = Diffusion(100, dev)
ck = torch.load("checkpoints/ik.pt", map_location=dev)
model = MLPDenoiser(DOF, 2).to(dev); model.load_state_dict(ck["diffusion"]); model.eval()
bc = mlp(2, DOF).to(dev); bc.load_state_dict(ck["bc"]); bc.eval()


def solve(target, n, obs=None, reach_scale=0.0, obs_scale=0.0, obs_until=0, record_every=0):
    """target (2,) -> n joint configurations (n, 4) in radians; target (S,2) -> (S*n, 4), grouped per target."""
    c = torch.tensor(np.atleast_2d(target), device=dev, dtype=torch.float32).repeat_interleave(n, 0)
    tgt = c
    cost = None
    if reach_scale or obs_scale:
        o = None if obs is None else torch.tensor(obs, device=dev, dtype=torch.float32)
        # obstacles shape the coarse (early) steps; reach is enforced throughout so late steps restore accuracy
        cost = lambda x, i: reach_scale * reach_cost(x, tgt) + (obs_scale * obstacle_cost(x, o) if o is not None and i >= obs_until else 0)
    x, snaps = diff.sample(model, c, (len(c), DOF), cost=cost, scale=1.0, record_every=record_every)
    return to_q(x), [to_q(s.to(dev)) for s in snaps]


def refine(q, target, obs, steps=100, lr=0.02):
    """Short local optimisation (Adam on joint angles) of reach + collision, seeded by samples."""
    tg = torch.tensor(target, device=dev, dtype=torch.float32); o = torch.tensor(obs, device=dev, dtype=torch.float32)
    x = to_n(q).clone().requires_grad_(True); opt = torch.optim.Adam([x], lr)
    for _ in range(steps):
        loss = (100 * reach_cost(x, tg) + 10 * obstacle_cost(x, o, 0.02)).sum()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): x.clamp_(-1, 1)
    return to_q(x.detach())


def err(q, target): return (fk(q)[:, -1] - torch.tensor(target, device=q.device, dtype=torch.float32)).norm(dim=-1)


def stats(e):
    e = e.cpu().numpy() * 100  # metres -> cm (arm reach = 1 m)
    return {"mean_cm": float(e.mean()), "median_cm": float(np.median(e)), "within_1cm_%": float((e < 1).mean() * 100),
            "within_2cm_%": float((e < 2).mean() * 100)}


def draw_arm(ax, q, **kw):
    j = fk(q[None].cpu())[0].numpy(); ax.plot(*j.T, "-", solid_capstyle="round", **kw)


def setup(ax, target, title):
    ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, ls=":", color="#aaa"))
    ax.plot(*target, "*", c="gold", mec="k", ms=15, zorder=5); ax.plot(0, 0, "s", c="k", ms=8)
    ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=10)


def main():
    os.makedirs(OUT, exist_ok=True); torch.manual_seed(0)
    # ---- benchmark on 500 reachable targets, 32 samples each ----
    targets = fk(random_q(500))[:, -1].numpy()
    n = 32
    E = {"BC (MLP regression)": [], "Diffusion": [], "Diffusion + reach guidance": []}
    T_rep = np.repeat(targets, n, 0)
    with torch.no_grad(): qb = to_q(bc(torch.tensor(targets, device=dev)))
    E["BC (MLP regression)"].append(err(qb, targets))
    q, _ = solve(targets, n); E["Diffusion"].append(err(q, T_rep))
    div = [torch.pdist(qi).mean().item() for qi in q.cpu().view(-1, n, DOF)]  # mean pairwise joint distance (rad)
    q, _ = solve(targets, n, reach_scale=0.05); E["Diffusion + reach guidance"].append(err(q, T_rep))
    table = {k: stats(torch.cat(v)) for k, v in E.items()}
    table["Diffusion"]["mean_pairwise_joint_dist_rad"] = float(np.mean(div))

    # ---- figure: many solutions for several targets ----
    tg = [np.array(t) for t in [(0.55, 0.35), (-0.3, 0.6), (0.1, -0.45), (-0.75, -0.2)]]
    fig, axs = plt.subplots(1, 5, figsize=(19, 4.2))
    for ax, t in zip(axs[:4], tg):
        q, _ = solve(t, 24, reach_scale=0.05)
        setup(ax, t, f"24 IK solutions, mean err {err(q, t).mean().item() * 100:.2f} cm")
        for qi in q: draw_arm(ax, qi, c="#1f77b4", lw=2, alpha=0.35)
        with torch.no_grad(): draw_arm(ax, to_q(bc(torch.tensor(t, device=dev, dtype=torch.float32)[None]))[0], c="#d62728", lw=2.5)
    # obstacle-aware IK: same model, obstacles only enter through guidance
    t = np.array([0.6, 0.15]); obs = np.array([[0.32, 0.38, 0.13], [0.35, -0.2, 0.1]])
    q, _ = solve(t, 96, obs, reach_scale=0.05, obs_scale=0.3); q = refine(q, t, obs)
    oc = obstacle_cost(to_n(q), torch.tensor(obs, device=dev, dtype=torch.float32), margin=0.0)
    ok = (oc < 1e-6) & (err(q, t) < 0.01)
    q = q[ok][:24]
    setup(axs[4], t, f"obstacle-aware: {ok.float().mean().item() * 100:.0f}% valid (free, <1 cm)")
    for o in obs: axs[4].add_patch(plt.Circle(o[:2], o[2], color="#ff7f0e", alpha=0.85))
    for qi in q: draw_arm(axs[4], qi, c="#2ca02c", lw=2, alpha=0.4)
    axs[0].plot([], [], c="#1f77b4", label="diffusion"); axs[0].plot([], [], c="#d62728", label="BC regression")
    axs[0].legend(loc="lower left", fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/ik_solutions.png", dpi=130, bbox_inches="tight"); plt.close(fig)

    # obstacle-aware vs unguided collision rate on the same scene
    q0, _ = solve(t, 256); q1, _ = solve(t, 256, obs, reach_scale=0.05, obs_scale=0.3)
    q2 = refine(q1, t, obs); q3 = refine(random_q(256, dev), t, obs)
    o = torch.tensor(obs, device=dev, dtype=torch.float32)
    valid = lambda q: float(((obstacle_cost(to_n(q), o, 0.0) < 1e-6) & (err(q, t) < 0.01)).float().mean() * 100)
    table["obstacle_scene"] = {
        "collision_free_%_unguided": float((obstacle_cost(to_n(q0), o, 0.0) < 1e-6).float().mean() * 100),
        "collision_free_%_guided": float((obstacle_cost(to_n(q1), o, 0.0) < 1e-6).float().mean() * 100),
        "valid_%_unguided (free & <1cm)": valid(q0), "valid_%_guided (free & <1cm)": valid(q1),
        "valid_%_guided+refine": valid(q2), "valid_%_random_seeds+refine": valid(q3),
        "diversity_rad_guided+refine": float(torch.pdist(q2.cpu()).mean()),
        "diversity_rad_random+refine": float(torch.pdist(q3.cpu()).mean())}

    # ---- GIF: denoising arm configurations ----
    t = np.array([0.45, 0.5]); _, snaps = solve(t, 16, reach_scale=0.05, record_every=2)
    fig, ax = plt.subplots(figsize=(5, 5))

    def frame(k):
        ax.clear(); setup(ax, t, f"denoising joint angles, step {100 - 2 * k if k else 100}/100")
        for qi in snaps[k]: draw_arm(ax, qi.clamp(-LIMITS.to(dev), LIMITS.to(dev)), c="#1f77b4", lw=2, alpha=0.45)
    FuncAnimation(fig, frame, frames=list(range(len(snaps))) + [len(snaps) - 1] * 10).save(
        f"{OUT}/ik_denoising.gif", writer=PillowWriter(fps=12))
    plt.close(fig)

    json.dump(table, open(f"{OUT}/metrics.json", "w"), indent=2)
    print(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
