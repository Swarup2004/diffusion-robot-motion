"""Train a conditional diffusion model p(q | target) for inverse kinematics, plus an MLP regression
baseline. Data is free and infinite: sample joint angles, run forward kinematics.
Usage: python -m ik.train [--steps 30000]"""
import argparse, os, time
import torch
from core.diffusion import Diffusion, MLPDenoiser, EMA, mlp, get_device
from ik.arm import fk, random_q, to_n, DOF

CKPT = "checkpoints/ik.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=1024)
    a = ap.parse_args()
    torch.manual_seed(0); dev = get_device()
    diff = Diffusion(100, dev)
    model = MLPDenoiser(DOF, 2).to(dev); ema = EMA(model)
    bc = mlp(2, DOF).to(dev)
    opt = torch.optim.AdamW(list(model.parameters()) + list(bc.parameters()), 3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        q = random_q(a.bs, dev); target = fk(q)[:, -1]; x0 = to_n(q)
        l_diff = diff.loss(model, x0, target)
        l_bc = ((bc(target) - x0) ** 2).mean()
        opt.zero_grad(); (l_diff + l_bc).backward(); opt.step(); sched.step(); ema.update(model)
        if step % 1000 == 0:
            print(f"step {step:6d}  diffusion {l_diff.item():.4f}  bc {l_bc.item():.4f}  {time.time() - t0:.0f}s", flush=True)
    os.makedirs("checkpoints", exist_ok=True)
    torch.save({"diffusion": ema.model.state_dict(), "bc": bc.state_dict()}, CKPT)
    print("saved", CKPT)


if __name__ == "__main__":
    main()
