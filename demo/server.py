"""Live interactive demo: a tiny stdlib HTTP server that runs the trained diffusion models on request.
Usage: python -m demo.server   then open http://localhost:8765"""
import json, time, traceback
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import numpy as np, torch
import planner.evaluate as P
import ik.evaluate as I
from planner.env import make_cond, success
from ik.arm import fk, to_n, obstacle_cost

PAGE = Path(__file__).with_name("index.html")
r3 = lambda a: np.round(np.asarray(a, dtype=float), 3).tolist()


def plan_request(d):
    s, g = np.array(d["start"], float), np.array(d["goal"], float)
    obs = np.array(d["obstacles"], float); obs = obs[np.argsort(obs[:, 0])]   # model sees exactly these 3
    extra = np.array(d.get("extra", []), float).reshape(-1, 3)                 # "unseen": guidance only
    allo, n, guide = np.concatenate([obs, extra]), int(d.get("n", 16)), bool(d.get("guidance"))
    t = time.time()
    paths, snaps = P.plan(make_cond(s, g, obs), n, allo if guide else None, 0.05 if guide else 0.0, record_every=10)
    ms = (time.time() - t) * 1000
    ok = [bool(success(p, allo)) for p in paths]
    return {"paths": r3(paths), "snaps": [r3(x) for x in snaps], "ok": ok, "best": P.best_index(paths, allo), "ms": ms}


def ik_request(d):
    tgt = np.array(d["target"], np.float32)
    obs = np.array(d.get("obstacles", []), float).reshape(-1, 3)
    n, guide = int(d.get("n", 24)), bool(d.get("guidance"))
    t = time.time()
    if guide and len(obs):
        q, snaps = I.solve(tgt, n, obs, reach_scale=0.05, obs_scale=0.3, record_every=10); q = I.refine(q, tgt, obs)
    else:
        q, snaps = I.solve(tgt, n, reach_scale=0.05 if guide else 0.0, record_every=10)
    ms = (time.time() - t) * 1000
    err = I.err(q, tgt).cpu().numpy()
    free = (obstacle_cost(to_n(q), torch.tensor(obs, device=q.device, dtype=torch.float32), 0.0) < 1e-6).cpu().numpy() \
        if len(obs) else np.ones(n, bool)
    return {"arms": r3(fk(q).cpu()), "snaps": [r3(fk(s).cpu()) for s in snaps], "err_cm": r3(err * 100),
            "ok": [bool(f and e < 0.01) for f, e in zip(free, err)], "ms": ms}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code); self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"): self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        else: self._send(404, {"error": "not found"})

    def do_POST(self):
        try:
            d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            route = {"/plan": plan_request, "/ik": ik_request}.get(self.path)
            self._send(200, route(d)) if route else self._send(404, {"error": "not found"})
        except Exception as e:
            traceback.print_exc(); self._send(500, {"error": str(e)})

    def log_message(self, *a): pass


if __name__ == "__main__":
    # single-threaded on purpose: one GPU job at a time (concurrent MPS work hung on this machine)
    print("demo running at http://localhost:8765", flush=True)
    HTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
