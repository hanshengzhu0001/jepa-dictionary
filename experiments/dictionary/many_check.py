"""E024 G1 check. Rules: docs/experiments/E024. usage: many_check.py DIR dinov3,vjepa21   or   many_check.py DIR fake (known-answer test of this script, no encoder)"""
import sys, os, json, h5py, numpy as np, torch; D, which = sys.argv[1:3]; sys.argv = ["x", D]; code = open("libero_check.py").read(); STEPS = int(os.environ.get("STEPS", 6000)); exec(code[:code.index("def rot(")].replace("6000", "STEPS")); T = lambda v: torch.tensor(v, dtype=torch.float32, device=DEV)
from many_world import COLOURS, SHAPES
def load(k): h = h5py.File(f"{D}/{k}.h5", "r"); return h["state"][:], h["scene"][:]
def parts(S): O = S[:, 2:38].reshape(-1, 6, 6); return S[:, :2], O, S[:, 38:].reshape(-1, 2, 3)
def maps(xy, w, K=10, sg=1.0):
    """soft K x K occupancy map: order of the objects does not matter"""
    c = (np.arange(K) + .5) * 512 / K; g = np.exp(-((xy[..., 0, None] - c) / (512 / K * sg)) ** 2 / 2)[..., None, :] * np.exp(-((xy[..., 1, None] - c) / (512 / K * sg)) ** 2 / 2)[..., :, None]; return (g * w[..., None, None]).sum(1).reshape(len(xy), -1)
def lists(S):
    p, O, Zn = parts(S); pr, xy, an = O[..., 0], O[..., 1:3], O[..., 3]; pos = [maps(p[:, None], np.ones((len(S), 1))), maps(xy, pr), maps(Zn[..., :2], np.ones((len(S), 2)))]
    ang = [maps(xy, pr * f(k * an)) for k in (1, 3, 4) for f in (np.cos, np.sin)]; look = [maps(xy, pr * (O[..., 4] == s)) for s in range(4)] + [maps(xy, pr * (O[..., 5] == c)) for c in range(6)] + [maps(Zn[..., :2], (Zn[..., 2] == c) * 1.) for c in range(6)]
    return np.concatenate(pos, 1), np.concatenate(pos + ang, 1), np.concatenate(pos + ang + look, 1)
def facts(S): _, O, Zn = parts(S); pr = O[..., 0] > 0; return np.stack([(pr & (O[..., 5] == c)).any(1) for c in range(6)] + [(pr & (O[..., 4] == s)).any(1) for s in range(4)] + [(Zn[..., 2] == c).any(1) for c in range(6)], 1), pr.sum(1)
def auc(p, y): r = np.empty(len(p)); r[np.argsort(p)] = np.arange(1, len(p) + 1); n = y.sum(); return (r[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n)) if 0 < n < len(y) else np.nan
def reader(X, Y, tr, va, others):
    """ridge and a small network, better one on the validation scenes; returns predictions for each matrix in others"""
    m, s = X[tr].mean(0), X[tr].std(0) + 1e-3; n_ = lambda A: T((A - m) / s); x, y = n_(X[tr]), T(Y[tr]); ym = y.mean(0); xv, yv = n_(X[va]), T(Y[va]); K = x @ x.T; best = (9e9, None); I = torch.eye(len(x), device=DEV); k = K.diagonal().mean()
    for l in (1e-3, 1e-2, 1e-1, 1): a = torch.linalg.solve(K + l * k * I, y - ym); w = x.T @ a; v = ((xv @ w + ym - yv) ** 2).mean().item(); best = min(best, (v, lambda A, w=w: n_(A) @ w + ym), key=lambda q: q[0])
    torch.manual_seed(0); L = torch.nn; net = L.Sequential(L.Dropout(.2), L.Linear(x.shape[1], 1024), L.SiLU(), L.Dropout(.3), L.Linear(1024, 512), L.SiLU(), L.Linear(512, y.shape[1])).to(DEV); op = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=.05); N_ = STEPS // 2; sc = torch.optim.lr_scheduler.CosineAnnealingLR(op, N_); bn = (9e9, None)
    for q in range(N_):
        j = torch.randint(0, len(x), (256,), device=DEV); l = ((net(x[j]) - (y[j] - ym)) ** 2).mean(); op.zero_grad(); l.backward(); op.step(); sc.step()
        if q % 100 == 99:
            net.eval()
            with torch.no_grad(): v = ((net(xv) + ym - yv) ** 2).mean().item()
            if v < bn[0]: bn = (v, [p.detach().clone() for p in net.parameters()])
            net.train()
    net.eval()
    if bn[0] < best[0]:
        with torch.no_grad(): [p.copy_(q) for p, q in zip(net.parameters(), bn[1])]
        fn = lambda A: net(n_(A)) + ym
    else: fn = best[1]
    with torch.no_grad(): return [torch.cat([fn(A[i:i + 2048]) for i in range(0, len(A), 2048)]).cpu().numpy() for A in others], "network" if bn[0] < best[0] else "ridge"
def split(sc): u = np.random.default_rng(0).permutation(np.unique(sc)); a, b = int(.7 * len(u)), int(.85 * len(u)); return [np.isin(sc, k) for k in (u[:a], u[a:b], u[b:])]
def check(nm, S, sc, Z, extra):
    tr, va, te = split(sc); P, A, Fu = lists(S); ex = [explained(q, Z, sc)[0] for q in (P, A, Fu)]; Y, n = facts(S); pr, kind = reader(Z, Y * 2. - 1, tr, va, [Z[te]] + [e[1] for e in extra]); (cn,), _ = reader(Z, (n[:, None] - 4.5) / 1.5, tr, va, [Z[te]]); (go,), _ = reader(np.eye(4, dtype=np.float32)[n - 3], Y * 2. - 1, tr, va, [np.eye(4, dtype=np.float32)[n[te] - 3]]); y, m = Y[te], n[te]
    au = np.array([auc(pr[0][:, i], y[:, i]) for i in range(16)]); h = np.clip(np.round(cn[:, 0] * 1.5 + 4.5), 3, 6); gu = np.array([auc(go[:, i] + 1e-9 * np.random.default_rng(i).random(len(go)), y[:, i]) for i in range(10)]); ba = float(np.mean([(h[m == c] == c).mean() for c in range(3, 7)])); p1 = ex[2] - ex[1] >= 15; p2 = au[:10].mean() >= .9 and au[:10].min() >= .8; p3 = ba >= .8
    print(f"\n### {nm} ({kind})\n1 explained: positions {ex[0]:.0f}%  + angles {ex[1]:.0f}%  + shape and colour {ex[2]:.0f}%   gain {ex[2] - ex[1]:.0f}   {'PASS' if p1 else 'fail'}"); print("2 colour " + " ".join(f"{c} {v:.2f}" for c, v in zip(COLOURS, au)) + " | shape " + " ".join(f"{c} {v:.2f}" for c, v in zip(SHAPES, au[6:])) + f" | mean {au[:10].mean():.2f} worst {au[:10].min():.2f}   {'PASS' if p2 else 'fail'}"); print(f"  guessing from the count alone: colour {gu[:6].mean():.2f}, shape {gu[6:].mean():.2f}"); print(f"3 count balanced accuracy {ba:.2f}   {'PASS' if p3 else 'fail'}"); print(f"  zone colours mean {au[10:].mean():.2f}")
    r = dict(explained=ex, auc=au.tolist(), count=ba, guess_from_count=gu.tolist(), passed=[bool(p1), bool(p2), bool(p3)]); _, O, _ = parts(S); er = []
    for c in range(6): k = (O[..., 0] > 0) & (O[..., 5] == c); w = k.any(1); xy = (O[..., 1:3] * k[..., None]).sum(1); (q,), _ = reader(Z, xy / 256 - 1, tr & w, va & w, [Z[te & w]]); er.append(float(np.median(np.linalg.norm((q + 1) * 256 - xy[te & w], axis=1))))
    print("  where is the red/green/... object, median error px of 512: " + " ".join(f"{e:.0f}" for e in er)); r["where_px"] = er
    for (k, _, s2), q in zip(extra, pr[1:]): Y2, _ = facts(s2); a2 = np.array([auc(q[:, i], Y2[:, i]) for i in range(10)]); r[k] = a2.tolist(); print(f"  {k}: colour mean {np.nanmean(a2[:6]):.2f}, shape mean {np.nanmean(a2[6:]):.2f}")
    sys.stdout.flush(); return r
if __name__ == "__main__":
    S, sc = load("main"); f0 = np.r_[True, np.diff(sc) > 0]; M = lists(S[f0][:1500])[0]; d = torch.cdist(T(M), T(M)); ty = d[~torch.eye(len(M), dtype=torch.bool, device=DEV)].median().item(); d.fill_diagonal_(1e9); nn = d.min(1)[0]; p4 = nn.min().item() >= .25 * ty; print(f"4 near-copies: closest scene {nn.min().item() / ty:.2f} of a typical distance (median nearest {nn.median().item() / ty:.2f})   {'PASS' if p4 else 'fail'}"); res = {"near_copy": p4}
    if which == "fake":
        g = np.random.default_rng(0); P, A, Fu = lists(S); R = g.standard_normal((Fu.shape[1], 512)) / 30
        for nm, k in (("FAKE positions and angles only: 1, 2 must fail", A.shape[1]), ("FAKE everything: 1, 2 must pass", Fu.shape[1])): Z = Fu[:, :k] @ R[:k]; Z = (Z + g.standard_normal(Z.shape) * Z.std() * .1).astype(np.float32); res[nm] = check(nm, S, sc, Z, [])
    else:
        for e in which.split(","):
            pool = lambda k: np.load(f"{D}/{e}_{k}.npy").astype(np.float32); four = lambda z: z.reshape(*z.shape[:2], 4, 2, 4, 2).mean((3, 5)).reshape(len(z), -1); Z8 = {k: pool(k) for k in ("main", "heldout", "twins")}
            r = res[e] = check(f"{e} 4x4", S, sc, four(Z8["main"]), [(k, four(Z8[k]), load(k)[0]) for k in ("heldout", "twins")])
            if not all(r["passed"][1:]): res[e + "_8x8_diagnosis"] = check(f"{e} 8x8 (diagnosis only)", S, sc, Z8["main"].reshape(len(S), -1), [(k, Z8[k].reshape(len(Z8[k]), -1), load(k)[0]) for k in ("heldout", "twins")])
        print("\nG1", "PASS" if p4 and all(all(res[e]["passed"]) for e in which.split(",")) else "FAIL")
    json.dump(res, open(f"{D}/check_{which.replace(',', '_')}.json", "w")); print("CHECK DONE")
