"""6-DOF industrial arm with UR5 kinematics (standard DH parameters from the manufacturer's spec).
A full end-effector pose (position + orientation) generally has up to 8 discrete IK solutions
(shoulder left/right x elbow up/down x wrist flip): a sharply multimodal target for diffusion.
Joints are represented as (sin, cos) pairs so the model never sees the +-pi wrap-around."""
import math, torch

D = torch.tensor([0.089159, 0.0, 0.0, 0.10915, 0.09465, 0.0823])
A = torch.tensor([0.0, -0.425, -0.39225, 0.0, 0.0, 0.0])
ALPHA = torch.tensor([math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0])
DOF, XDIM, CDIM = 6, 12, 9      # x = (sin q, cos q); cond = position + first two rotation columns


def fk(q):
    """q (B,6) -> joint origins (B,7,3) and end-effector rotation (B,3,3)."""
    B, dev = q.shape[0], q.device
    d, a, al = D.to(dev), A.to(dev), ALPHA.to(dev)
    T = torch.eye(4, device=dev).repeat(B, 1, 1)
    pts = [T[:, :3, 3]]
    ca, sa = al.cos(), al.sin()
    for i in range(DOF):
        ct, st = q[:, i].cos(), q[:, i].sin()
        z, o = torch.zeros_like(ct), torch.ones_like(ct)
        Ti = torch.stack([
            torch.stack([ct, -st * ca[i], st * sa[i], a[i] * ct], -1),
            torch.stack([st, ct * ca[i], -ct * sa[i], a[i] * st], -1),
            torch.stack([z, z + sa[i], z + ca[i], z + d[i]], -1),
            torch.stack([z, z, z, o], -1)], 1)
        T = T @ Ti
        pts.append(T[:, :3, 3])
    return torch.stack(pts, 1), T[:, :3, :3]


def pose_cond(pos, R): return torch.cat([pos, R[:, :, 0], R[:, :, 1]], -1)


def encode(q): return torch.cat([q.sin(), q.cos()], -1)
def decode(x): return torch.atan2(x[:, :DOF], x[:, DOF:])


def random_q(n, device="cpu"): return (torch.rand(n, DOF, device=device) * 2 - 1) * math.pi


def pose_error(q, cond):
    """-> position error (m) and orientation error (rad) w.r.t. cond (B,9)."""
    P, R = fk(q)
    pe = (P[:, -1] - cond[:, :3]).norm(dim=-1)
    x, y = cond[:, 3:6], cond[:, 6:9]
    Rt = torch.stack([x, y, torch.cross(x, y, dim=-1)], -1)
    tr = (Rt.transpose(1, 2) @ R).diagonal(dim1=1, dim2=2).sum(-1)
    return pe, torch.arccos(((tr - 1) / 2).clamp(-1, 1))


def pose_loss(q, cond):
    P, R = fk(q)
    return ((P[:, -1] - cond[:, :3]) ** 2).sum(-1) + 0.1 * (((R[:, :, 0] - cond[:, 3:6]) ** 2).sum(-1) +
                                                            ((R[:, :, 1] - cond[:, 6:9]) ** 2).sum(-1))


def refine(q, cond, steps=60, lr=0.02):
    """Short local optimisation of joint angles toward the target pose (seeded by samples)."""
    q = q.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([q], lr)
    for _ in range(steps):
        loss = pose_loss(q, cond).sum(); opt.zero_grad(); loss.backward(); opt.step()
    return torch.remainder(q.detach() + math.pi, 2 * math.pi) - math.pi


def rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return torch.tensor([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                         [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                         [-sp, cp * sr, cp * cr]])


def distinct(q, tol=0.2):
    """Indices of mutually distinct configurations (wrapped joint distance > tol rad)."""
    keep = []
    for i in range(len(q)):
        if all((torch.remainder(q[i] - q[j] + math.pi, 2 * math.pi) - math.pi).abs().max() > tol for j in keep):
            keep.append(i)
    return keep
