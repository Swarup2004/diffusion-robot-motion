"""Execute MPD plans on the simulated Franka Panda in MuJoCo physics and render videos.

The planned joint trajectory (64 waypoints over 5 s) is tracked by the Panda's own position actuators
(menagerie gains) with gravity compensation, as on the real robot's controller. We log tracking error
and any robot contact with obstacles during the physical rollout.
Video: diffusion denoising (end-effector traces of the sampled batch), then the chosen plan executed.
Usage: python -m mpd.execute"""
import os, json
os.environ["MPD_CPU"] = "1"   # sample on CPU: MPS + OpenGL rendering together hung the GPU on this Mac
import numpy as np, torch, mujoco, imageio
from mpd.env import Checker, build, obstacle_tensor, TorchFK, DOF, H, FINGER
from mpd.model import DURATION
from mpd.evaluate import load, contexts, W_DEFAULT, dev

OUT = "results/mpd"; FPS = 30
fk_cpu = TorchFK("cpu")


def ee_path(Q):
    return fk_cpu.ee(torch.tensor(np.asarray(Q), dtype=torch.float32)).numpy()


def choose(Q, ch):
    """Best plan = collision-free (dense exact check) with the lowest length + smoothness score."""
    free = np.array([ch.path_free(q) for q in Q])
    if not free.any(): return None, free
    L = np.linalg.norm(np.diff(Q, axis=1), axis=-1).sum(1) + 5 * (np.linalg.norm(Q[:, 2:] - 2 * Q[:, 1:-1] + Q[:, :-2], axis=-1) ** 2).sum(1)
    L[~free] = np.inf
    return int(np.argmin(L)), free


TAU_MAX = np.array([87, 87, 87, 87, 12, 12, 12.0])     # Franka Panda joint torque limits (N m)


def rollout(m, Q, settle=1.0, kp=400.0, kd=40.0):
    """Computed-torque control: tau = M(q)(qdd_ref + kp e + kd edot) + bias(q, qdot), clipped to the Panda's
    torque limits. The menagerie position servos are switched off for the arm joints (fingers keep theirs).
    Returns qpos log (at video FPS), obstacle-contact count, max/mean tracking error and peak |tau|/limit."""
    m.actuator_gainprm[:7, 0] = 0; m.actuator_biasprm[:7, :3] = 0
    d = mujoco.MjData(m); d.qpos[:7] = Q[0]; d.qpos[7:9] = FINGER; d.ctrl[7] = 255
    mujoco.mj_forward(m, d)
    tw = np.linspace(0, DURATION, H); robot = m.body("link0").id
    Vd = np.gradient(Q, tw, axis=0); Ad = np.gradient(Vd, tw, axis=0)
    n = int((DURATION + settle) / m.opt.timestep); log, hit, err, sat = [], 0, [], 0.0
    M = np.zeros((m.nv, m.nv))
    for k in range(n):
        t = min(k * m.opt.timestep, DURATION)
        qr = np.array([np.interp(t, tw, Q[:, j]) for j in range(DOF)])
        vr = np.array([np.interp(t, tw, Vd[:, j]) for j in range(DOF)]) if t < DURATION else np.zeros(DOF)
        ar = np.array([np.interp(t, tw, Ad[:, j]) for j in range(DOF)]) if t < DURATION else np.zeros(DOF)
        mujoco.mj_fullM(m, d, M)
        u = ar + kp * (qr - d.qpos[:7]) + kd * (vr - d.qvel[:7])
        tau = M[:7, :7] @ u + d.qfrc_bias[:7] + m.dof_damping[:7] * d.qvel[:7]
        sat = max(sat, float(np.max(np.abs(tau) / TAU_MAX)))
        d.qfrc_applied[:7] = np.clip(tau, -TAU_MAX, TAU_MAX)
        mujoco.mj_step(m, d)
        for i in range(d.ncon):
            c = d.contact[i]; b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if c.dist < 0 and min(b1, b2) == 0 and max(b1, b2) >= robot:   # robot touching obstacle/floor
                hit += 1
        err.append(np.abs(d.qpos[:7] - qr).max())
        if k % int(1 / (FPS * m.opt.timestep)) == 0: log.append(d.qpos.copy())
    return np.array(log), hit, float(np.max(err)), float(np.mean(err)), sat


def add_point(scn, p, rgba, size=0.006):
    if scn.ngeom >= scn.maxgeom: return
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([size, 0, 0]), np.asarray(p, float),
                        np.eye(3).flatten(), np.asarray(rgba, np.float32))
    scn.ngeom += 1


def render_episode(path, m, snaps, Q_all, free, best, qlog, title_cam=(135, -24, 2.5)):
    r = mujoco.Renderer(m, 720, 1280, max_geom=20000); d = mujoco.MjData(m)
    cam = mujoco.MjvCamera(); cam.azimuth, cam.elevation, cam.distance = title_cam; cam.lookat[:] = [0.15, 0, 0.5]
    r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False   # trace dots would cast distracting shadows
    frames = []; k_show = np.arange(0, len(Q_all), max(1, len(Q_all) // 30))
    d.qpos[:7] = Q_all[best][0]; d.qpos[7:9] = FINGER; mujoco.mj_forward(m, d)
    # phase 1: denoising - EE traces of 30 samples, each diffusion step held for a few frames
    for s in snaps:
        P = ee_path(s[k_show, :, :DOF])
        for _ in range(4):
            r.update_scene(d, cam)
            for tr in P:
                for p in tr[::2]: add_point(r.scene, p, [0.2, 0.45, 0.95, 0.7], 0.005)
            frames.append(r.render().copy())
    # phase 2: final samples coloured by exact collision check (green free / red colliding), best in gold
    P = ee_path(Q_all[k_show]); Pb = ee_path(Q_all[best])
    for _ in range(FPS):
        r.update_scene(d, cam)
        for i, tr in zip(k_show, P):
            for p in tr[::2]: add_point(r.scene, p, [0.1, 0.75, 0.3, 0.8] if free[i] else [0.9, 0.15, 0.1, 0.8], 0.005)
        for p in Pb: add_point(r.scene, p, [1, 0.75, 0, 1], 0.008)
        frames.append(r.render().copy())
    # phase 3: physics rollout of the best plan with its trace
    for q in qlog:
        d.qpos[:] = q; mujoco.mj_forward(m, d); r.update_scene(d, cam)
        for p in Pb: add_point(r.scene, p, [1, 0.75, 0, 1], 0.007)
        frames.append(r.render().copy())
    imageio.mimsave(path, frames, fps=FPS, macro_block_size=8)
    imageio.imwrite(path.replace(".mp4", "_final.png"), frames[len(snaps) * 4 + 2])


def main():
    os.makedirs(OUT, exist_ok=True)
    model = load("mpd2500_inpaint"); torch.manual_seed(3); summary = []   # headline: paper-faithful inpainting-only model
    eps = [("spheres", False, contexts(100, 999)[:3]), ("extra_obstacles", True, contexts(100, 998, extra=True)[:3])]
    for tag, extra, ctxs in eps:
        ch = Checker(extra); m = build(extra, visual=True)
        for k, (s, g) in enumerate(ctxs):
            x, snaps = model.sample(s, g, 100, obs=obstacle_tensor(extra, dev), record=True, **W_DEFAULT)
            Q = x[..., :DOF].cpu().numpy(); snaps = [sn.numpy() for sn in snaps]
            best, free = choose(Q, ch)
            if best is None: summary.append({"ep": f"{tag}_{k}", "free%": 0}); continue
            qlog, hit, emax, emean, sat = rollout(m, Q[best])
            summary.append({"ep": f"{tag}_{k}", "free%": float(free.mean() * 100), "physics_obstacle_contacts": hit,
                            "track_err_max_rad": emax, "track_err_mean_rad": emean, "peak_torque_over_limit": sat})
            print(summary[-1], flush=True)
            render_episode(f"{OUT}/panda_{tag}_{k}.mp4", m, snaps, Q, free, best, qlog)
    json.dump(summary, open(f"{OUT}/execution.json", "w"), indent=1)


if __name__ == "__main__":
    main()
