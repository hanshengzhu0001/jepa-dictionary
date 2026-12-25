"""E025 world tuning: how often do pushes move objects? Runs variants given as env strings. Prints per variant:
moved = share of objects moved > 5 px in a 120-step scene; win = share of 5-step windows where some object moves > 2 px;
pix = mean share of image pixels that change over 5 steps; near-wall = share of objects ending within 30 px of a wall."""
import os, sys, subprocess, json
if len(sys.argv) > 1 and sys.argv[1] == "one":
    import numpy as np, many_world as M; N = int(sys.argv[2]); mv, wn, px, wall = [], [], [], []
    for k in range(N):
        w = M.World(10_000 + k); P = [np.array([b.position for b in w.obj])]; im0 = w.render() if k < 40 else None
        for t in range(120):
            w.step(w.policy()); P.append(np.array([b.position for b in w.obj]))
            if im0 is not None and t % 5 == 4: im = w.render(); px.append((np.abs(im.astype(int) - im0).sum(2) > 30).mean()); im0 = im
        P = np.array(P); mv += list(np.linalg.norm(P[-1] - P[0], axis=1) > 5); d = np.linalg.norm(P[5::5] - P[:-5:5], axis=2).max(1); wn += list(d > 2)
        wall += list((np.minimum(P[-1], 512 - P[-1]).min(1) < 30))
    print(json.dumps(dict(moved=float(np.mean(mv)), win=float(np.mean(wn)), pix=float(np.mean(px)), wall=float(np.mean(wall)))))
else:
    b = {"MW_VERSION": "2", "MW_MOVES": "push,push,push,graze"}
    V = [("push-only (round 1 best)", b), ("+ speed 150", {**b, "MW_SPEED": "150"}), ("+ pushes 20-50", {**b, "MW_LEFT": "20,50"}),
         ("+ speed 150, pushes 20-50", {**b, "MW_SPEED": "150", "MW_LEFT": "20,50"}), ("+ speed 200, pushes 20-50", {**b, "MW_SPEED": "200", "MW_LEFT": "20,50"})]
    ps = [(nm, subprocess.Popen([sys.executable, __file__, "one", "300"], env={**os.environ, **e}, stdout=subprocess.PIPE, text=True)) for nm, e in V]
    for nm, p in ps: print(f"{nm:24s} {p.communicate()[0].strip()}", flush=True)
