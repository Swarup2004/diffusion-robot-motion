"""Train the trajectory diffusion model and a behaviour-cloning (MLP regression) baseline.
Usage: python -m planner.train [--scenes 40000] [--steps 30000]"""
import argparse, os, time
from multiprocessing import Pool
import numpy as np, torch
from core.diffusion import Diffusion, TemporalUNet, EMA, mlp, get_device
from planner.env import generate, fix_endpoints, H, CDIM

DATA, CKPT = "data/planner_demos.npz", "checkpoints/planner.pt"


def load_data(n):
    if os.path.exists(DATA): d = np.load(DATA); return d["X"], d["C"]
    t, chunks = time.time(), 8
    with Pool(chunks) as pool:
        parts = pool.starmap(generate, [(n // chunks, seed) for seed in range(chunks)])
    X, C = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    os.makedirs("data", exist_ok=True); np.savez_compressed(DATA, X=X, C=C)
    print(f"generated {len(X)} demos in {time.time() - t:.0f}s")
    return X, C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=40000)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=256)
    a = ap.parse_args()
    torch.manual_seed(0); dev = get_device()
    X, C = load_data(a.scenes)
    X, C = torch.tensor(X, device=dev), torch.tensor(C, device=dev)

    diff = Diffusion(100, dev)
    model = TemporalUNet(2, CDIM).to(dev); ema = EMA(model)
    bc = mlp(CDIM, H * 2).to(dev)
    print(f"diffusion params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M on {dev}")
    opt = torch.optim.AdamW(list(model.parameters()) + list(bc.parameters()), 2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    mask = torch.ones(1, H, 1, device=dev); mask[:, 0] = mask[:, -1] = 0  # endpoints are given

    t0 = time.time()
    for step in range(1, a.steps + 1):
        idx = torch.randint(0, len(X), (a.bs,), device=dev)
        x0, c = X[idx], C[idx]
        l_diff = diff.loss(model, x0, c, fix=fix_endpoints, mask=mask)
        l_bc = ((bc(c).view(-1, H, 2) - x0) ** 2).mean()
        opt.zero_grad(); (l_diff + l_bc).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); ema.update(model)
        if step % 1000 == 0:
            print(f"step {step:6d}  diffusion {l_diff.item():.4f}  bc {l_bc.item():.5f}  {time.time() - t0:.0f}s", flush=True)
    os.makedirs("checkpoints", exist_ok=True)
    torch.save({"diffusion": ema.model.state_dict(), "bc": bc.state_dict()}, CKPT)
    print("saved", CKPT)


if __name__ == "__main__":
    main()
