"""Train pose-conditioned diffusion IK for the 6-DOF arm, plus a regression baseline.
Data is unlimited: random joint angles -> forward kinematics -> (pose, joints) pairs.
Usage: python -m arm6.train [--steps 30000]"""
import argparse, os, time
import torch
from core.diffusion import Diffusion, MLPDenoiser, EMA, mlp, get_device
from arm6.kinematics import fk, pose_cond, encode, random_q, XDIM, CDIM

CKPT = "checkpoints/arm6.pt"


def build(dev):
    return MLPDenoiser(XDIM, CDIM, hid=512, depth=6).to(dev), mlp(CDIM, XDIM).to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--bs", type=int, default=1024)
    a = ap.parse_args()
    torch.manual_seed(0); dev = get_device()
    diff = Diffusion(100, dev)
    model, bc = build(dev); ema = EMA(model)
    print(f"diffusion params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M on {dev}", flush=True)
    opt = torch.optim.AdamW(list(model.parameters()) + list(bc.parameters()), 3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        q = random_q(a.bs, dev); P, R = fk(q); c = pose_cond(P[:, -1], R); x0 = encode(q)
        l_diff = diff.loss(model, x0, c)
        l_bc = ((bc(c) - x0) ** 2).mean()
        opt.zero_grad(); (l_diff + l_bc).backward(); opt.step(); sched.step(); ema.update(model)
        if step % 1000 == 0:
            print(f"step {step:6d}  diffusion {l_diff.item():.4f}  bc {l_bc.item():.4f}  {time.time() - t0:.0f}s", flush=True)
    os.makedirs("checkpoints", exist_ok=True)
    torch.save({"diffusion": ema.model.state_dict(), "bc": bc.state_dict()}, CKPT)
    print("saved", CKPT)


if __name__ == "__main__":
    main()
