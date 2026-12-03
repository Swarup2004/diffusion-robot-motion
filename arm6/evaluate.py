"""Evaluate pose-conditioned diffusion IK on the 6-DOF arm: accuracy, how many distinct IK
branches are recovered, comparison with regression and with random-seed optimisation.
Usage: python -m arm6.evaluate"""
import json, math, os
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from core.diffusion import Diffusion, get_device
from arm6.kinematics import fk, pose_cond, decode, random_q, pose_error, refine, distinct, XDIM
from arm6.train import build, CKPT

dev = get_device(); OUT = "results/arm6"
diff = Diffusion(100, dev)
ck = torch.load(CKPT, map_location=dev)
model, bc = build(dev)
model.load_state_dict(ck["diffusion"]); bc.load_state_dict(ck["bc"]); model.eval(); bc.eval()
POS_TOL, ORI_TOL = 0.001, math.radians(1.0)          # success: within 1 mm and 1 degree
COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2"]


def sample(cond, n, record_every=0):
    """cond (S,9) -> raw diffusion joint samples (S*n, 6), grouped per target."""
    c = cond.repeat_interleave(n, 0)
    x, snaps = diff.sample(model, c, (len(c), XDIM), record_every=record_every)
    return decode(x), [decode(s.to(dev)) for s in snaps]


def solve(cond, n=32, steps=60):
    """Full pipeline: diffusion seeds -> short refinement. Returns joints (S*n,6) and success mask."""
    q, _ = sample(cond, n)
    q = refine(q, cond.repeat_interleave(n, 0), steps)
    pe, oe = pose_error(q, cond.repeat_interleave(n, 0))
    return q, (pe < POS_TOL) & (oe < ORI_TOL)


def branch_count(q, ok, n):
    """Mean number of distinct successful solutions per target."""
    return float(np.mean([len(distinct(qi[oi])) for qi, oi in zip(q.view(-1, n, 6).cpu(), ok.view(-1, n).cpu())]))


def stats(pe, oe):
    return {"pos_err_mm_median": float(pe.median() * 1000), "ori_err_deg_median": float(torch.rad2deg(oe.median())),
            "success_%": float(((pe < POS_TOL) & (oe < ORI_TOL)).float().mean() * 100)}


def draw_arm(ax, q, color, lw=3, alpha=1.0):
    P, R = fk(q[None].cpu()); P = P[0].numpy()
    ax.plot(*P.T, "-o", c=color, lw=lw, ms=3.5, alpha=alpha)


def draw_frame(ax, pos, R, s=0.08):
    for k, c in enumerate(["r", "g", "b"]):
        ax.plot(*np.stack([pos, pos + s * R[:, k]]).T, c=c, lw=2)


def setup3d(ax, title=None):
    ax.set_xlim(-0.8, 0.8); ax.set_ylim(-0.8, 0.8); ax.set_zlim(-0.4, 1.0)
    ax.set_box_aspect((1.6, 1.6, 1.4)); ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
    ax.plot([0, 0], [0, 0], [-0.4, 0], c="k", lw=6)   # pedestal
    if title: ax.set_title(title, fontsize=10)


def main():
    os.makedirs(OUT, exist_ok=True); torch.manual_seed(0)
    S, n = 300, 32
    q_true = random_q(S, dev); P, R = fk(q_true); cond = pose_cond(P[:, -1], R)
    rep = cond.repeat_interleave(n, 0)
    table = {}
    with torch.no_grad(): qb = decode(bc(cond))
    table["Regression (MLP)"] = stats(*pose_error(qb, cond))
    table["Regression + refinement"] = stats(*pose_error(refine(qb, cond), cond))
    q_raw, _ = sample(cond, n)
    table["Diffusion, raw samples"] = stats(*pose_error(q_raw, rep))
    q_ref = refine(q_raw, rep); pe, oe = pose_error(q_ref, rep)
    table["Diffusion + refinement"] = stats(pe, oe)
    table["Diffusion + refinement"]["distinct_solutions_per_pose"] = branch_count(q_ref, (pe < POS_TOL) & (oe < ORI_TOL), n)
    table["Diffusion + refinement"]["poses_with_>=1_solution_%"] = float(((pe < POS_TOL) & (oe < ORI_TOL)).view(S, n).any(1).float().mean() * 100)
    q_rand = refine(random_q(S * n, dev), rep); pe, oe = pose_error(q_rand, rep)
    table["Random seeds + refinement"] = stats(pe, oe)
    table["Random seeds + refinement"]["distinct_solutions_per_pose"] = branch_count(q_rand, (pe < POS_TOL) & (oe < ORI_TOL), n)
    table["Random seeds + refinement"]["poses_with_>=1_solution_%"] = float(((pe < POS_TOL) & (oe < ORI_TOL)).view(S, n).any(1).float().mean() * 100)
    json.dump(table, open(f"{OUT}/metrics.json", "w"), indent=2)
    print(json.dumps(table, indent=1), flush=True)

    # ---- figure: distinct IK solutions for three target poses ----
    # showcase targets = FK of typical working configurations, so they are guaranteed reachable
    q_show = torch.tensor([[0.6, -1.2, 1.6, -1.95, -1.57, 0.3], [2.2, -0.9, -1.4, -0.6, 1.2, 0.0],
                           [-0.8, -1.9, 1.2, 0.3, 1.0, 1.0]], device=dev)
    Ps, Rs = fk(q_show); targets = [(Ps[k, -1].cpu().numpy(), Rs[k]) for k in range(3)]
    fig = plt.figure(figsize=(16, 5.6))
    for k, (pos, Rt) in enumerate(targets):
        c = pose_cond(torch.tensor(pos[None], device=dev), Rt[None])
        q, ok = solve(c, 64); sol = q[ok]; keep = distinct(sol.cpu())
        ax = fig.add_subplot(1, 3, k + 1, projection="3d"); setup3d(ax, f"{len(keep)} distinct IK solutions for one gripper pose")
        for j, i in enumerate(keep): draw_arm(ax, sol[i], COLORS[j % 8])
        draw_frame(ax, pos, Rt.cpu().numpy()); ax.view_init(22, [-60, 25, -60][k])
    fig.tight_layout(); fig.savefig(f"{OUT}/arm6_solutions.png", dpi=130, bbox_inches="tight"); plt.close(fig)

    # ---- GIF: denoising, then orbit around the distinct solutions ----
    pos, Rt = targets[0]
    c = pose_cond(torch.tensor(pos[None], device=dev), Rt[None])
    q, snaps = sample(c, 16, record_every=4)
    qf = refine(q, c.repeat(16, 1)); pe, oe = pose_error(qf, c.repeat(16, 1)); okm = (pe < POS_TOL) & (oe < ORI_TOL)
    sol = qf[okm]; keep = distinct(sol.cpu()); sol = sol[keep]
    fig = plt.figure(figsize=(5.5, 5.5)); ax = fig.add_subplot(projection="3d")
    nd, norbit = len(snaps), 48

    def frame(f):
        ax.clear()
        if f < nd:
            setup3d(ax, f"denoising step {100 - 4 * f if f else 100}/100")
            for qi in snaps[f]: draw_arm(ax, qi, "#1f77b4", lw=2, alpha=0.35)
            ax.view_init(22, -60)
        else:
            setup3d(ax, f"{len(sol)} distinct solutions after refinement")
            for j, qi in enumerate(sol): draw_arm(ax, qi, COLORS[j % 8])
            ax.view_init(22, -60 + (f - nd) * 360 / norbit)
        draw_frame(ax, pos, Rt.cpu().numpy())
    FuncAnimation(fig, frame, frames=nd + norbit).save(f"{OUT}/arm6_denoise_orbit.gif", writer=PillowWriter(fps=12))
    plt.close(fig)


if __name__ == "__main__":
    main()
