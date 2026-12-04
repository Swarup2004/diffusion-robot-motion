"""Interactive MPD simulation: pick a 3-D point, the Panda plans to it with Motion Planning Diffusion around
obstacles that are re-randomised every time, then executes the plan in MuJoCo physics.

The diffusion prior was trained in the fixed "Panda Spheres" scene. Here the obstacles are new every round,
so the prior has never seen them: only the guidance cost knows where they are (the paper's "extra
obstacles" setting, pushed further). If no sampled plan is collision-free we say so and fall back to
RRT-Connect, so the robot never drives through an obstacle.

Interactive (opens the MuJoCo viewer; macOS needs mjpython):
    .venv/bin/python .venv/bin/mjpython -m mpd.sim     (mjpython via python: the folder name has a space)
  In the viewer (click the 3-D window first):  arrow keys move the red target in x / y, X / Z (or PgUp / PgDn)
  move it up / down, 5 cm per press. SPACE = plan and go.  N = new random obstacles.  M = random reachable target.
  (Mouse: double-click the red ball, then Ctrl + right-drag.)
  In the terminal you can also type:  x y z  (metres, e.g. 0.5 0.2 0.4) | go | new | rand | quit
Headless videos (no window):
    .venv/bin/python -m mpd.sim --video 3"""
import os, sys, time, threading, queue, argparse, json
os.environ["MPD_CPU"] = "1"   # CPU sampling: MPS together with OpenGL rendering hung the GPU on this Mac
import numpy as np, torch, mujoco
from mpd.env import Checker, build, TorchFK, collision_cost, DOF, H, FINGER, Q_LO, Q_HI, Q_HOME
from mpd.model import DURATION
from mpd.evaluate import load, W_DEFAULT
from mpd.execute import choose, add_point, rollout, ee_path, TAU_MAX
from mpd import expert

SLOTS = 6                      # up to 6 random spheres + 6 random boxes
N_SAMPLES = 64                 # headless videos; the interactive viewer uses 24 (CPU sampling, ~6 s per plan)
fk = TorchFK("cpu")


# ------------------------------------------------------------------ obstacles
def random_obstacles(rng, q_now, target=None, n=None):
    """List of (kind, pos, size, yaw). Rejects obstacles touching the arm in its current pose, the base column,
    or the current target."""
    ch = Checker(margin=0.06, fixed=False, slots=SLOTS)
    n = n or int(rng.integers(6, 10)); obs = []; ns = nb = 0
    while len(obs) < n:
        kind = "sphere" if (rng.random() < 0.55 and ns < SLOTS) or nb >= SLOTS else "box"
        p = np.array([rng.uniform(-0.45, 0.75), rng.uniform(-0.65, 0.65), rng.uniform(0.08, 0.95)])
        size = [rng.uniform(0.06, 0.11)] if kind == "sphere" else list(rng.uniform(0.04, 0.09, 3))
        r = size[0] if kind == "sphere" else float(np.linalg.norm(size))
        if np.linalg.norm(p[:2]) < 0.22 + r: continue                     # keep the base column clear
        if target is not None and np.linalg.norm(p - target) < r + 0.12: continue
        cand = obs + [(kind, p, size, float(rng.uniform(0, np.pi)))]
        apply_obstacles(ch.m, cand)
        if ch.collides(q_now): continue
        obs = cand; ns += kind == "sphere"; nb += kind == "box"
    return obs


def apply_obstacles(m, obs):
    """Write obstacles into the model's slot geoms (unused slots: hidden and collision-free)."""
    used = {"s": 0, "b": 0}
    for g in range(m.ngeom):
        nm = m.geom(g).name
        if nm.startswith("slot_"): m.geom_contype[g] = m.geom_conaffinity[g] = 0; m.geom_rgba[g, 3] = 0; m.geom_pos[g] = [0, 0, -5]
    for kind, p, size, yaw in obs:
        k = "s" if kind == "sphere" else "b"; g = m.geom(f"slot_{k}{used[k]}").id; used[k] += 1
        half = np.array([size[0]] * 3) if kind == "sphere" else np.array(size)
        m.geom_pos[g] = p; m.geom_size[g] = [size[0], 0, 0] if kind == "sphere" else size
        m.geom_quat[g] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        m.geom_aabb[g] = np.r_[0, 0, 0, half]; m.geom_rbound[g] = np.linalg.norm(half) if kind == "box" else size[0]
        m.geom_contype[g] = m.geom_conaffinity[g] = 2; m.geom_rgba[g, 3] = 1


def obstacle_tensor(obs):
    """Spheres (x,y,z,r) for the guidance cost; a box is covered by its circumscribed sphere (as in mpd.env)."""
    return torch.tensor([list(p) + [s[0] if k == "sphere" else float(np.linalg.norm(s))] for k, p, s, _ in obs],
                        dtype=torch.float32)


# ------------------------------------------------------------------ IK: 3-D point -> goal joint configurations
def ik(target, obs_t, ch, q_ref, n=256, iters=250, rng=None):
    """Batched gradient IK on the differentiable FK (end-effector = point between the fingertips), with the
    collision cost as a penalty. Returns collision-free solutions within 1 cm, closest to q_ref first."""
    rng = rng or np.random.default_rng()
    lo, hi = Q_LO.numpy(), Q_HI.numpy()
    q0 = np.concatenate([rng.uniform(lo, hi, (n - 32, DOF)), q_ref + rng.normal(0, 0.3, (32, DOF))])
    q = torch.tensor(np.clip(q0, lo, hi), dtype=torch.float32, requires_grad=True)
    p = torch.tensor(target, dtype=torch.float32); opt = torch.optim.Adam([q], 0.05)
    for it in range(iters):
        e = ((fk.ee(q) - p) ** 2).sum(-1)
        c = collision_cost(q, fk, obs_t, eps=0.05) if it > iters // 3 else 0
        loss = (100 * e + c + 1e-3 * ((q - torch.tensor(q_ref, dtype=torch.float32)) ** 2).sum(-1)).sum()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): q.data = torch.max(torch.min(q.data, Q_HI), Q_LO)
    with torch.no_grad(): err = (fk.ee(q) - p).norm(dim=-1).numpy()
    Q = q.detach().numpy(); ok = [i for i in np.argsort(np.abs(Q - q_ref).max(1)) if err[i] < 0.01 and not ch.collides(Q[i])]
    out = []
    for i in ok:                                  # keep a few distinct solutions
        if all(np.abs(Q[i] - Q[j]).max() > 0.3 for j in out): out.append(i)
        if len(out) == 3: break
    return [(Q[i], float(err[i])) for i in out]


def random_target(rng, ch_margin):
    while True:
        q = rng.uniform(Q_LO.numpy(), Q_HI.numpy())
        if ch_margin.collides(q): continue
        p = fk.ee(torch.tensor(q, dtype=torch.float32)).numpy()
        if p[2] > 0.12 and np.linalg.norm(p[:2]) > 0.3: return p


# ------------------------------------------------------------------ planning
class Planner:
    def __init__(self, n=N_SAMPLES):
        self.n = n; self.model = load("mpd2500_inpaint")
        self.ch = Checker(fixed=False, slots=SLOTS)                 # exact mesh check, for choosing plans
        self.ch_goal = Checker(margin=0.02, fixed=False, slots=SLOTS)

    def set_obstacles(self, obs):
        self.obs = obs; self.obs_t = obstacle_tensor(obs)
        apply_obstacles(self.ch.m, obs); apply_obstacles(self.ch_goal.m, obs)

    def plan(self, q_start, target, rng, log=print):
        """-> dict with the chosen trajectory, all samples, snapshots and stats (or None)."""
        t0 = time.time()
        goals = ik(target, self.obs_t, self.ch_goal, q_start, rng=rng)
        if not goals:
            log("  IK: no collision-free arm pose reaches that point (inside/too close to an obstacle or out of reach)")
            return None
        log(f"  IK: {len(goals)} goal pose(s), error {goals[0][1] * 100:.1f} cm  ({time.time() - t0:.1f}s)")
        for k, (g, err) in enumerate(goals):
            t1 = time.time()
            x, snaps = self.model.sample(q_start, g, self.n, obs=self.obs_t, record=True, **W_DEFAULT)
            Q = x[..., :DOF].numpy(); best, free = choose(Q, self.ch)
            log(f"  MPD (goal pose {k + 1}): {free.sum()}/{self.n} samples collision-free  ({time.time() - t1:.1f}s)")
            if best is not None:
                return dict(Q=Q[best], all=Q, free=free, snaps=[s.numpy() for s in snaps], method="MPD",
                            free_frac=float(free.mean()), ik_err=err, t=time.time() - t0)
        log("  no collision-free diffusion sample -> falling back to RRT-Connect")
        for g, err in goals:
            Q = expert.expert(self.ch, q_start, g, rng)
            if Q is not None:
                return dict(Q=Q, all=Q[None], free=np.array([True]), snaps=[], method="RRT-Connect (fallback)",
                            free_frac=0.0, ik_err=err, t=time.time() - t0)
        log("  RRT-Connect also failed")
        return None


# ------------------------------------------------------------------ physics controller (same as mpd.execute)
class Controller:
    """Computed-torque tracking of a joint trajectory; holds the last pose when idle."""
    def __init__(self, m, d):
        self.m, self.d = m, d; m.actuator_gainprm[:7, 0] = 0; m.actuator_biasprm[:7, :3] = 0
        self.M = np.zeros((m.nv, m.nv)); self.set_hold(d.qpos[:7].copy())

    def set_hold(self, q): self.Q = None; self.hold = q

    def set_traj(self, Q):
        self.tw = np.linspace(0, DURATION, H); self.Q = Q; self.t0 = self.d.time
        self.V = np.gradient(Q, self.tw, axis=0); self.A = np.gradient(self.V, self.tw, axis=0)

    def busy(self): return self.Q is not None

    def step(self):
        m, d = self.m, self.d
        if self.Q is not None:
            t = d.time - self.t0
            if t >= DURATION: self.set_hold(self.Q[-1])
        if self.Q is None: qr, vr, ar = self.hold, np.zeros(DOF), np.zeros(DOF)
        else:
            qr = np.array([np.interp(t, self.tw, self.Q[:, j]) for j in range(DOF)])
            vr = np.array([np.interp(t, self.tw, self.V[:, j]) for j in range(DOF)])
            ar = np.array([np.interp(t, self.tw, self.A[:, j]) for j in range(DOF)])
        mujoco.mj_fullM(m, d, self.M)
        tau = self.M[:7, :7] @ (ar + 400 * (qr - d.qpos[:7]) + 40 * (vr - d.qvel[:7])) + d.qfrc_bias[:7] + m.dof_damping[:7] * d.qvel[:7]
        d.qfrc_applied[:7] = np.clip(tau, -TAU_MAX, TAU_MAX); d.ctrl[7] = 255
        mujoco.mj_step(m, d)
        robot = m.body("link0").id
        return sum(1 for i in range(d.ncon) if d.contact[i].dist < 0 and
                   min(m.geom_bodyid[d.contact[i].geom1], m.geom_bodyid[d.contact[i].geom2]) == 0 and
                   max(m.geom_bodyid[d.contact[i].geom1], m.geom_bodyid[d.contact[i].geom2]) >= robot)


# ------------------------------------------------------------------ interactive viewer
def interactive(seed):
    import mujoco.viewer
    rng = np.random.default_rng(seed); planner = Planner(24)
    m = build(visual=True, fixed=False, slots=SLOTS, target=True); d = mujoco.MjData(m)
    d.qpos[:7] = Q_HOME; d.qpos[7:9] = FINGER; mujoco.mj_forward(m, d)
    ctl = Controller(m, d); cmds = queue.Queue(); status = {"text": "move the red ball, then SPACE"}
    STEP = 0.05   # metres per key press
    keymap = {32: "go", ord("N"): "new", ord("M"): "rand",
              265: "nudge 1 0 0", 264: "nudge -1 0 0", 263: "nudge 0 1 0", 262: "nudge 0 -1 0",    # arrows: x / y
              266: "nudge 0 0 1", 267: "nudge 0 0 -1", ord("X"): "nudge 0 0 1", ord("Z"): "nudge 0 0 -1"}  # up / down
    HELP = ("Arrows: move target x/y (5 cm)\nX / Z (or PgUp / PgDn): target up / down\nSPACE: plan + go\n"
            "N: new random obstacles\nM: random target\nor type  x y z  in the terminal")
    tgt = np.array([0.5, 0.0, 0.5]); tbody = m.body("target").id
    tgeom = [g for g in range(m.ngeom) if m.geom_bodyid[g] == tbody][0]
    SHOULDER, REACH = np.array([0, 0, 0.333]), 0.85     # Panda: ~0.855 m reach measured from joint 2

    def reach_msg():
        r = np.linalg.norm(tgt - SHOULDER)
        if r > REACH: return f"OUT OF REACH: {r:.2f} m from the shoulder (max {REACH}) - move the ball closer"
        if tgt[2] < 0.05: return "too close to the floor - move the ball up"
        return None
    ch_margin = Checker(margin=0.05, fixed=False, slots=SLOTS)

    def new_obstacles():
        obs = random_obstacles(rng, d.qpos[:7].copy(), d.mocap_pos[0].copy())
        apply_obstacles(m, obs); apply_obstacles(ch_margin.m, obs); planner.set_obstacles(obs)
        print(f"new scene: {len(obs)} random obstacles", flush=True)

    def stdin_reader():
        for line in sys.stdin:
            cmds.put(line.strip())
    threading.Thread(target=stdin_reader, daemon=True).start()

    with mujoco.viewer.launch_passive(m, d, key_callback=lambda k: keymap.get(k) and cmds.put(keymap[k])) as v:
        v.cam.azimuth, v.cam.elevation, v.cam.distance = 135, -24, 2.6; v.cam.lookat[:] = [0.15, 0, 0.45]
        # our keys N, M, X, Z are also MuJoCo viewer shortcuts (island, centre of mass, texture, light):
        # keep those display flags as they started so our keys don't toggle grey markers etc.
        V = mujoco.mjtVisFlag; keep = [V.mjVIS_ISLAND, V.mjVIS_COM, V.mjVIS_TEXTURE, V.mjVIS_LIGHT]
        keep_val = {f: v.opt.flags[f] for f in keep}
        tgt[:] = random_target(rng, ch_margin)
        with v.lock(): d.mocap_pos[0] = tgt; new_obstacles()
        v.sync(); print(__doc__.split("Headless")[0], flush=True)

        def draw(traces=(), gold=None, show=True):
            with v.lock():
                v.user_scn.ngeom = 0
                for P, rgba in traces:
                    for p in P[::2]: add_point(v.user_scn, p, rgba, 0.005)
                if gold is not None:
                    for p in gold: add_point(v.user_scn, p, [1, 0.75, 0, 1], 0.008)
            v.sync()

        gold = None; contacts = 0; goal_pt = tgt.copy()
        while v.is_running():
            try: c = cmds.get_nowait()
            except queue.Empty: c = None
            if c and ctl.busy() and not c.startswith("nudge") and c not in ("rand", "m"):
                status["text"] = "busy - wait until the arm stops"; c = None
            if c:
                parts = c.lower().split()
                if len(parts) == 3:
                    try: tgt[:] = [float(x) for x in parts]; c = "go"
                    except ValueError: pass
                if parts and parts[0] == "nudge":
                    tgt[:] = np.clip(tgt + STEP * np.array([float(x) for x in parts[1:]]), [-0.9, -0.9, 0.03], [0.9, 0.9, 1.2])
                    status["text"] = reach_msg() or "target moved - SPACE to go"
                if c in ("q", "quit", "exit"): break
                elif c in ("new", "n"):
                    with v.lock(): new_obstacles()
                    gold = None; draw()
                elif c in ("rand", "m"):
                    tgt[:] = random_target(rng, ch_margin); status["text"] = "random target - SPACE to go"
                elif c in ("go", "") and reach_msg():
                    status["text"] = reach_msg(); print("  " + status["text"], flush=True)
                elif c in ("go", ""):
                    target = tgt.copy(); goal_pt = target.copy(); print(f"planning to {np.round(target, 3)} ...", flush=True)
                    v.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT, "planning", f"target {np.round(target, 2)}"))
                    res = planner.plan(d.qpos[:7].copy(), target, rng, log=lambda s: print(s, flush=True))
                    if res is None:
                        status["text"] = "NO PLAN: no collision-free arm pose at that point - move the ball or press N"; continue
                    sub = np.arange(0, len(res["all"]), max(1, len(res["all"]) // 24))
                    for s in res["snaps"]:                                   # denoising animation
                        draw([(P, [0.2, 0.45, 0.95, 0.7]) for P in ee_path(s[sub, :, :DOF])]); time.sleep(0.08)
                    gold = ee_path(res["Q"])
                    draw([(P, [0.1, 0.75, 0.3, 0.8] if res["free"][i] else [0.9, 0.15, 0.1, 0.8])
                          for i, P in zip(sub, ee_path(res["all"][sub]))], gold); time.sleep(1.0)
                    draw(gold=gold); ctl.set_traj(res["Q"]); contacts = 0
                    status["text"] = (f"{res['method']}: {res['free_frac'] * 100:.0f}% of {planner.n} samples collision-free, "
                                      f"planned in {res['t']:.1f}s")
                    print("  " + status["text"], flush=True)
            # real-time physics for one display frame
            t_frame = time.time()
            with v.lock():
                if v.perturb.active and v.perturb.select == tbody: tgt[:] = d.mocap_pos[0]   # mouse drag
                d.mocap_pos[0] = tgt
                for f, val in keep_val.items(): v.opt.flags[f] = val
                m.geom_rgba[tgeom] = [0.55, 0.55, 0.55, 0.9] if reach_msg() else [0.9, 0.1, 0.1, 0.9]   # grey = unreachable
                was_busy = ctl.busy()
                for _ in range(int(1 / 60 / m.opt.timestep)): contacts += ctl.step()
                if was_busy and not ctl.busy():
                    ee = fk.ee(torch.tensor(d.qpos[:7], dtype=torch.float32)).numpy()
                    print(f"  reached: end-effector {np.linalg.norm(ee - goal_pt) * 100:.1f} cm from the planned target, "
                          f"obstacle contacts during execution: {contacts}", flush=True)
            v.set_texts([(None, mujoco.mjtGridPos.mjGRID_TOPLEFT, "executing" if ctl.busy() else "ready", status["text"]),
                         (None, mujoco.mjtGridPos.mjGRID_TOPRIGHT, "target (m)", f"x {tgt[0]:+.2f}  y {tgt[1]:+.2f}  z {tgt[2]:+.2f}"),
                         (None, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, HELP, None)])
            v.sync(); time.sleep(max(0, 1 / 60 - (time.time() - t_frame)))


# ------------------------------------------------------------------ headless videos
def videos(n, seed, out="results/mpd/sim"):
    import imageio
    os.makedirs(out, exist_ok=True); rng = np.random.default_rng(seed); planner = Planner(); summary = []
    m = build(visual=True, fixed=False, slots=SLOTS, target=True)
    ch_margin = Checker(margin=0.05, fixed=False, slots=SLOTS); q_now = Q_HOME.copy()
    for ep in range(n):
        obs = random_obstacles(rng, q_now)
        apply_obstacles(m, obs); apply_obstacles(ch_margin.m, obs); planner.set_obstacles(obs)
        target = random_target(rng, ch_margin)
        print(f"episode {ep}: {len(obs)} obstacles, target {np.round(target, 3)}", flush=True)
        res = planner.plan(q_now, target, rng)
        if res is None: summary.append({"ep": ep, "plan": None}); continue
        qlog, hit, emax, emean, sat = rollout(m, res["Q"])
        m = build(visual=True, fixed=False, slots=SLOTS, target=True); apply_obstacles(m, obs)  # rollout zeroed gains
        d = mujoco.MjData(m); d.mocap_pos[0] = target
        ee = fk.ee(torch.tensor(qlog[-1][:7], dtype=torch.float32)).numpy()
        summary.append({"ep": ep, "method": res["method"], "free%": res["free_frac"] * 100, "plan_s": res["t"],
                        "contacts": hit, "track_err_mean": emean, "ee_to_target_cm": float(np.linalg.norm(ee - target) * 100)})
        print(" ", summary[-1], flush=True)
        r = mujoco.Renderer(m, 720, 1280, max_geom=20000); r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        cam = mujoco.MjvCamera(); cam.azimuth, cam.elevation, cam.distance = 135, -24, 2.6; cam.lookat[:] = [0.15, 0, 0.45]
        frames = []; d.qpos[:7] = q_now; d.qpos[7:9] = FINGER; mujoco.mj_forward(m, d)
        sub = np.arange(0, len(res["all"]), max(1, len(res["all"]) // 24)); gold = ee_path(res["Q"])
        for s in res["snaps"]:
            for _ in range(3):
                r.update_scene(d, cam)
                for P in ee_path(s[sub, :, :DOF]):
                    for p in P[::2]: add_point(r.scene, p, [0.2, 0.45, 0.95, 0.7], 0.005)
                frames.append(r.render().copy())
        for _ in range(30):
            r.update_scene(d, cam)
            for i, P in zip(sub, ee_path(res["all"][sub])):
                for p in P[::2]: add_point(r.scene, p, [0.1, 0.75, 0.3, 0.8] if res["free"][i] else [0.9, 0.15, 0.1, 0.8], 0.005)
            for p in gold: add_point(r.scene, p, [1, 0.75, 0, 1], 0.008)
            frames.append(r.render().copy())
        for q in qlog:
            d.qpos[:] = q; mujoco.mj_forward(m, d); r.update_scene(d, cam)
            for p in gold: add_point(r.scene, p, [1, 0.75, 0, 1], 0.007)
            frames.append(r.render().copy())
        imageio.mimsave(f"{out}/random_{ep}.mp4", frames, fps=30, macro_block_size=8); r.close()
        q_now = qlog[-1][:7].copy()
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--video", type=int, default=0); ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    videos(a.video, a.seed or 0) if a.video else interactive(a.seed)
