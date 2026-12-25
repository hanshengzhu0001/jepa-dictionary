"""E021 step 2: how much of a frozen encoder's latent do a short position list and the full simulator state explain, on unseen demonstrations?
usage: libero_check.py DIR"""
import sys, numpy as np, torch
D = sys.argv[1]; DEV = "cuda" if torch.cuda.is_available() else "cpu"
def explained(X, Y, demo):
    """variance of Y explained by a nonlinear reader of X; whole demonstrations held out (70/15/15). The first 256 principal components are the target; the rest counts as unexplained."""
    u = np.random.default_rng(0).permutation(np.unique(demo)); a, b = int(.7 * len(u)), int(.85 * len(u)); tr, va, te = (np.isin(demo, s) for s in (u[:a], u[a:b], u[b:]))
    X = X[:, X[tr].std(0) > 1e-5]; xm, xs = X[tr].mean(0), X[tr].std(0); T = lambda v: torch.tensor(v, dtype=torch.float32, device=DEV); x = T(np.clip((X - xm) / xs, -8, 8)); Yt = T(Y); mu = Yt[T(tr).bool()].mean(0); Yt = Yt - mu
    _, _, V = torch.svd_lowrank(Yt[T(tr).bool()], 256, niter=4); y = Yt @ V; s = y[T(tr).bool()].std(); y = y / s; I = [torch.tensor(np.nonzero(i)[0], device=DEV) for i in (tr, va, te)]; best = []
    for wd, dr in ((1e-2, .0), (1e-1, .2)):
        torch.manual_seed(0); L = torch.nn; n = L.Sequential(L.Linear(x.shape[1], 1024), L.SiLU(), L.Dropout(dr), L.Linear(1024, 1024), L.SiLU(), L.Dropout(dr), L.Linear(1024, 256)).to(DEV); op = torch.optim.AdamW(n.parameters(), 1e-3, weight_decay=wd); sc = torch.optim.lr_scheduler.CosineAnnealingLR(op, 6000); bv = (1e9, None)
        for k in range(6000):
            j = I[0][torch.randint(0, len(I[0]), (512,), device=DEV)]; l = ((n(x[j]) - y[j]) ** 2).sum(1).mean(); op.zero_grad(); l.backward(); op.step(); sc.step()
            if k % 200 == 199:
                n.eval()
                with torch.no_grad(): v = ((n(x[I[1]]) - y[I[1]]) ** 2).sum(1).mean().item(); p = n(x[I[2]])
                n.train(); bv = min(bv, (v, p), key=lambda t: t[0])
        best.append(bv)
    p = min(best, key=lambda t: t[0])[1]; yt = Yt[I[2]]; tot = ((yt - yt.mean(0)) ** 2).sum(); return 100 * (1 - ((p * s @ V.T - yt) ** 2).sum() / tot).item(), 100 * (1 - ((y[I[2]] * s @ V.T - yt) ** 2).sum() / tot).item()
def rot(v):
    """axis-angle to the 9 numbers of the rotation matrix, which have no jumps"""
    t = np.linalg.norm(v, axis=1)[:, None, None] + 1e-9; k = v / t[:, 0]; K = np.zeros((len(v), 3, 3)); K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]; K -= K.transpose(0, 2, 1); return (np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K).reshape(-1, 9)
def lists(q):
    """short = gripper pose and opening + xyz of every free object; full = all joint positions"""
    if "short" in q: return q["short"], q["full"]
    S = q["S"]; i, pos, oth = 1, [], []
    for t in q["jt"]: k = {"free": 7, "ball": 4}.get(str(t), 1); (pos if t == "free" else oth).append((i, k)); i += k
    nv = sum({7: 6, 4: 3}.get(k, 1) for _, k in pos + oth); assert S.shape[1] == i + nv, (S.shape, i, nv)
    O = q["O"]; g = np.c_[O[:, :3], rot(O[:, 3:6]), O[:, 6:]]; xyz = np.concatenate([S[:, a:a + 3] for a, _ in pos], 1)
    quat = [S[:, a + 3:a + 7] * np.where(S[:, a + 3:a + 4] < 0, -1, 1) for a, _ in pos]; return np.c_[g, xyz], np.c_[g, xyz, np.concatenate(quat, 1), np.concatenate([S[:, a:a + k] for a, k in oth], 1)]
for sc in ("KITCHEN_SCENE4", "LIVING_ROOM_SCENE2", "STUDY_SCENE1", "CUBE"):
    for e in ("dinov3", "vjepa21"):
        q = np.load(f"{D}/{e}_{sc}.npz"); a, b = lists(q); Z = q["Z"].astype(np.float32); d = q["demo"]; (s, cap), (f, _) = explained(a, Z, d), explained(b, Z, d)
        print(f"{sc:20s} {e:8s} frames {len(Z)}  short list ({a.shape[1]}) {s:3.0f}%   full state ({b.shape[1]}) {f:3.0f}%   [256 components hold {cap:.0f}%]   {'PASS' if s < 70 and f - s >= 15 else 'fail'}", flush=True)
    if sc != "CUBE":  # near copies: gripper + object positions along the demonstration, resampled to 20 points
        P = np.stack([np.stack([np.interp(np.linspace(0, 1, 20), np.linspace(0, 1, (d == i).sum()), c) for c in np.c_[a[d == i][:, :3], a[d == i][:, 14:]].T], 1) for i in np.unique(d)]); M = np.sqrt(((P[:, None] - P[None]) ** 2).sum(3).mean(2)); t = M[np.triu_indices(len(M), 1)]; np.fill_diagonal(M, 9); print(f"   near copies: nearest other demonstration median {100 * np.median(M.min(1)):.1f} cm, smallest {100 * M.min():.1f} cm, typical pair {100 * np.median(t):.1f} cm", flush=True)
