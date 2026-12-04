"""Panda Spheres environment for the MPD reproduction (Carvalho et al., IROS 2023).

Ground-truth collision checking uses MuJoCo's exact mesh collision on the real Franka Panda model
(google-deepmind/mujoco_menagerie). Guidance uses a differentiable sphere approximation of the arm
computed with a PyTorch forward-kinematics chain read from the same MuJoCo model."""
from pathlib import Path
import numpy as np, torch, mujoco

ROOT = Path(__file__).resolve().parent.parent
PANDA_XML = ROOT / "assets/mujoco_menagerie/franka_emika_panda/panda.xml"
DOF, H = 7, 64
FINGER = 0.04
_m0 = mujoco.MjModel.from_xml_path(str(PANDA_XML))
Q_LO = torch.tensor(_m0.jnt_range[:7, 0], dtype=torch.float32)
Q_HI = torch.tensor(_m0.jnt_range[:7, 1], dtype=torch.float32)
Q_HOME = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853])

# "Panda Spheres": fixed spheres in the workspace, as in MPD's EnvSpheres3D (x, y, z, radius)
SPHERES = np.array([
    [0.45, 0.30, 0.55, 0.10], [0.45, -0.35, 0.45, 0.11], [-0.10, 0.50, 0.50, 0.10],
    [-0.10, -0.50, 0.65, 0.10], [0.60, 0.00, 0.20, 0.10], [0.30, 0.00, 0.95, 0.10],
    [-0.45, 0.20, 0.30, 0.10], [-0.40, -0.25, 0.80, 0.10], [0.20, 0.55, 0.15, 0.10],
    [0.15, -0.55, 0.20, 0.10]])
# test-time "Extra Obstacles": boxes and spheres the model never saw during training
EXTRA = [("sphere", [0.35, 0.15, 0.30], [0.08]), ("box", [0.0, 0.40, 0.85], [0.08, 0.08, 0.08]),
         ("box", [0.40, -0.10, 0.70], [0.06, 0.06, 0.06]), ("sphere", [-0.30, -0.45, 0.35], [0.08])]


def build(extra=False, floor=True, visual=False, margin=0.0, fixed=True, slots=0, target=False):
    """Compile Panda + obstacles. Obstacles/floor use contype=2; link0 can't touch them (it's bolted down).
    fixed=False drops the training spheres; slots=k adds k sphere + k box obstacle slots that mpd.sim moves and
    resizes at run time; target=True adds a draggable (mocap) goal marker without collisions."""
    spec = mujoco.MjSpec.from_file(str(PANDA_XML))
    wb = spec.worldbody
    if visual:
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
        wb.add_light(pos=[0, 0, 3], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8])
    if floor:
        wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.05], pos=[0, 0, 0],
                    contype=2, conaffinity=2, rgba=[0.85, 0.85, 0.82, 1])
    for k, (x, y, z, r) in enumerate(SPHERES if fixed else []):
        wb.add_geom(name=f"obs{k}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[r, 0, 0], pos=[x, y, z],
                    contype=2, conaffinity=2, rgba=[0.35, 0.45, 0.85, 1])
    if extra:
        for k, (kind, p, s) in enumerate(EXTRA):
            t = mujoco.mjtGeom.mjGEOM_SPHERE if kind == "sphere" else mujoco.mjtGeom.mjGEOM_BOX
            wb.add_geom(name=f"extra{k}", type=t, size=(s + [0, 0])[:3] if kind == "sphere" else s, pos=p,
                        contype=2, conaffinity=2, rgba=[0.95, 0.55, 0.15, 1])
    for k in range(slots):
        for kind, t, sz in [("s", mujoco.mjtGeom.mjGEOM_SPHERE, [0.1, 0, 0]), ("b", mujoco.mjtGeom.mjGEOM_BOX, [0.1] * 3)]:
            wb.add_geom(name=f"slot_{kind}{k}", type=t, size=sz, pos=[0, 0, -5], contype=2, conaffinity=2,
                        rgba=[0.95, 0.55, 0.15, 1])
    if target:
        b = wb.add_body(name="target", mocap=True, pos=[0.5, 0, 0.5])
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.025, 0, 0], contype=0, conaffinity=0, rgba=[0.9, 0.1, 0.1, 0.9])
    for g in spec.geoms:   # set before compile: MuJoCo also aggregates these flags per body for broadphase
        if (g.contype or g.conaffinity) and g.parent.name not in ("world", "", "target"):
            g.contype, g.conaffinity = 1, (1 if g.parent.name == "link0" else 3)
    m = spec.compile()
    if margin:   # inflate obstacles/floor: contacts are reported while the robot is closer than `margin`
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == 0: m.geom_margin[g] = margin
    return m


class Checker:
    """Exact collision checker (robot vs obstacles/floor, and robot self-collision) using MuJoCo."""
    def __init__(self, extra=False, margin=0.0, **kw):
        self.m = build(extra, margin=margin, **kw); self.d = mujoco.MjData(self.m); self.margin = margin
        self.robot = self.m.body("link0").id

    def collides(self, q):
        d = self.d
        d.qpos[:7] = q; d.qpos[7:9] = FINGER
        mujoco.mj_kinematics(self.m, d); mujoco.mj_collision(self.m, d)
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            lim = self.margin if min(b1, b2) == 0 else 0.0          # margin only w.r.t. obstacles, not self
            if c.dist < lim and (self.m.geom_bodyid[c.geom1] >= self.robot or self.m.geom_bodyid[c.geom2] >= self.robot):
                return True
        return False

    def path_free(self, Q, res=0.03):
        """Densify a joint path so no joint moves more than `res` rad between checks."""
        Q = np.asarray(Q)
        for a, b in zip(Q[:-1], Q[1:]):
            n = max(1, int(np.ceil(np.abs(b - a).max() / res)))
            for s in np.linspace(0, 1, n, endpoint=False):
                if self.collides(a + s * (b - a)): return False
        return not self.collides(Q[-1])

    def in_collision_frac(self, Q):
        return float(np.mean([self.collides(q) for q in Q]))


# ----------------------------- differentiable FK + collision spheres -----------------------------
def _quat2mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _fit_spheres(pts, k, rng):
    """k-means on mesh vertices; radius = 95th-percentile distance of the assigned vertices."""
    c = pts[rng.choice(len(pts), k, replace=False)]
    for _ in range(30):
        a = np.argmin(((pts[:, None] - c[None]) ** 2).sum(-1), 1)
        c = np.stack([pts[a == j].mean(0) if (a == j).any() else c[j] for j in range(k)])
    r = np.array([np.percentile(np.linalg.norm(pts[a == j] - c[j], axis=1), 95) if (a == j).sum() > 3 else 0.02
                  for j in range(k)])
    return c, r


def _robot_spheres():
    m = _m0; rng = np.random.default_rng(0)
    per = {"link1": 4, "link2": 4, "link3": 4, "link4": 4, "link5": 6, "link6": 4, "link7": 3, "hand": 5}
    centers, radii, bodies = [], [], []
    for name, k in per.items():
        b = m.body(name).id; pts = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_group[g] == 3:
                mid = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                pts.append(v @ _quat2mat(m.geom_quat[g]).T + m.geom_pos[g])
        pts = np.concatenate(pts)
        if name == "hand":   # cover the open fingers too (fingertips ~0.11 m below the hand origin)
            pts = np.concatenate([pts, np.array([[0, y, z] for y in (-0.04, 0.04) for z in (0.07, 0.1)])])
        c, r = _fit_spheres(pts, k, rng)
        centers.append(c); radii.append(r); bodies += [b] * k
    return np.concatenate(centers), np.concatenate(radii), np.array(bodies)


class TorchFK:
    """Batched FK for joints 1-7 (hinges about local z), chained exactly as in the MuJoCo model."""
    def __init__(self, device):
        m = _m0; self.dev = device
        self.names = ["link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand"]
        ids = [m.body(n).id for n in self.names]
        self.pos = torch.tensor(np.stack([m.body_pos[i] for i in ids]), dtype=torch.float32, device=device)
        self.rot = torch.tensor(np.stack([_quat2mat(m.body_quat[i]) for i in ids]), dtype=torch.float32, device=device)
        c, r, b = _robot_spheres()
        self.sc = torch.tensor(c, dtype=torch.float32, device=device)
        self.sr = torch.tensor(r, dtype=torch.float32, device=device)
        self.sb = torch.tensor([ids.index(x) for x in b], device=device)

    def frames(self, q):
        """q (..., 7) -> world rotations (..., 8, 3, 3) and positions (..., 8, 3) for link1..link7, hand."""
        sh = q.shape[:-1]; q = q.reshape(-1, 7)
        R = torch.eye(3, device=self.dev).expand(len(q), 3, 3); p = torch.zeros(len(q), 3, device=self.dev)
        Rs, ps = [], []
        for k in range(8):
            p = p + (R @ self.pos[k][:, None])[..., 0]; R = R @ self.rot[k]
            if k < 7:
                c, s = torch.cos(q[:, k]), torch.sin(q[:, k]); z, o = torch.zeros_like(c), torch.ones_like(c)
                Rz = torch.stack([c, -s, z, s, c, z, z, z, o], -1).view(-1, 3, 3)
                R = R @ Rz
            Rs.append(R); ps.append(p)
        return torch.stack(Rs, 1).view(*sh, 8, 3, 3), torch.stack(ps, 1).view(*sh, 8, 3)

    def spheres(self, q):
        """World-frame collision spheres (..., S, 3) and radii (S,)."""
        R, p = self.frames(q)
        Rb, pb = R[..., self.sb, :, :], p[..., self.sb, :]
        return (Rb @ self.sc[:, :, None])[..., 0] + pb, self.sr

    def ee(self, q):
        R, p = self.frames(q); return p[..., -1, :] + 0.1034 * R[..., -1, :, 2]


def obstacle_tensor(extra=False, device="cpu"):
    """Obstacles as spheres (x,y,z,r) for the guidance cost; boxes are covered by their circumscribed sphere."""
    rows = [list(s) for s in SPHERES]
    if extra:
        for kind, p, s in EXTRA: rows.append(list(p) + [s[0] if kind == "sphere" else float(np.linalg.norm(s))])
    return torch.tensor(rows, dtype=torch.float32, device=device)


def collision_cost(q, fk, obs, eps=0.03, floor=True):
    """MPD collision cost: sum over arm spheres and obstacles of max(0, eps - signed distance)."""
    c, r = fk.spheres(q)                                           # (..., S, 3)
    d = torch.cdist(c.reshape(-1, c.shape[-2], 3), obs[None, :, :3].expand(c[..., 0, 0].numel(), -1, -1))
    d = d.view(*c.shape[:-1], len(obs)) - r[:, None] - obs[:, 3]
    cost = torch.relu(eps - d).sum((-1, -2))
    if floor: cost = cost + torch.relu(eps - (c[..., 2] - r)).sum(-1)
    return cost


def sample_free(checker, rng, n=1):
    out = []
    while len(out) < n:
        q = rng.uniform(Q_LO.numpy(), Q_HI.numpy())
        if not checker.collides(q): out.append(q)
    return np.array(out)
