"""Train the MPD diffusion prior on expert Panda trajectories.
Usage: python -m mpd.train NAME N_CONTEXTS STEPS   e.g.  python -m mpd.train mpd500 500 40000"""
import sys, time, json, copy
import numpy as np, torch
from core.diffusion import get_device, EMA
from mpd.model import MPD, Normalizer, build_net, with_velocity

def main(name, n_ctx, steps, bs=128, lr=2e-4, cond=True):
    dev = get_device(); torch.manual_seed(0)
    D = np.load("data/mpd_demos.npz"); X = with_velocity(D["X"][:n_ctx])            # (C,20,H,14)
    n_val = max(1, int(0.05 * len(X)))                                                 # 5% of contexts held out
    tr, va = X[n_val:].reshape(-1, *X.shape[2:]), X[:n_val].reshape(-1, *X.shape[2:])
    vmax = np.abs(tr[..., 7:]).max((0, 1)) + 1e-3
    nz = Normalizer(vmax, dev); net = build_net(dev, cond); mpd = MPD(net, nz, dev, cond=cond)
    tr = nz.norm(torch.tensor(tr, dtype=torch.float32, device=dev)); va = nz.norm(torch.tensor(va, dtype=torch.float32, device=dev))
    print(f"{name}: train {len(tr)} traj, val {len(va)}, params {sum(p.numel() for p in net.parameters())/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.02)
    ema = EMA(net, 0.999); best, hist, t0 = 1e9, [], time.time()
    for it in range(1, steps + 1):
        loss = mpd.loss(tr[torch.randint(0, len(tr), (bs,), device=dev)])
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step(); ema.update(net)
        if it % 2000 == 0 or it == steps:
            ev = ema.model; m2 = MPD(ev, nz, dev, cond=cond)
            with torch.no_grad():
                torch.manual_seed(1); vl = np.mean([m2.loss(va[k:k + 512]).item() for k in range(0, len(va), 512)])
            hist.append((it, loss.item(), vl))
            print(f"  step {it} train {loss.item():.4f} val(EMA) {vl:.4f}  {time.time() - t0:.0f}s", flush=True)
            if vl < best:   # early stopping on validation loss, as in the paper: keep the best EMA weights
                best = vl; torch.save({"net": ev.state_dict(), "vmax": vmax, "cond": cond, "n_ctx": n_ctx, "step": it}, f"checkpoints/{name}.pt")
    json.dump({"hist": hist, "best_val": best}, open(f"logs/{name}_train.json", "w"))

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), cond=not (len(sys.argv) > 4 and sys.argv[4] == "inpaint"))
