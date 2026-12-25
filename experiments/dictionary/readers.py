"""E009b: are the low Facts scores real? Second readers, per the ADR-0011 amendment.
frozen linear : the official Facts reader            frozen MLP : nonlinear reader trained on receiver latents
refit linear  : new reader trained on translated probe frames (is the fact still there at all?)
R2 of block angle on the final windows, then the Facts score with the frozen MLP (min over groups)."""
from diagnose import npz, aff
from action_dictionary import *
Yp, Yt = Yof(D["state_probe"]), Yof(D["state_test"][500:, 2])
ym, ys = Yp.mean(0), Yp.std(0)
def r2(p, g): q = G[g]; return 1 - ((p - Yt)[:, q] ** 2).sum() / ((Yt - Yt.mean(0))[:, q] ** 2).sum()
def ridge(X):
    mx = X.mean(0); Xc = X - mx; W = np.linalg.solve(Xc.T @ Xc + 1e-3 * np.trace(Xc.T @ Xc) / 192 * np.eye(192), Xc.T @ (Yp - ym))
    return (lambda Q: (Q - mx) @ W + ym), W
def mlp(X, seed=0):
    torch.manual_seed(seed); n = torch.nn.Sequential(torch.nn.Linear(192, 512), torch.nn.GELU(), torch.nn.Dropout(.1), torch.nn.Linear(512, 6)).to(dev)
    x, y = t(X), t((Yp - ym) / ys); o = torch.optim.AdamW(n.parameters(), 1e-3, weight_decay=.05); best = (9e9, None)
    for s in range(4000):
        i = torch.randint(0, 5000, (256,), device=dev); n.train(); l = ((n(x[i] + .1 * torch.randn(256, 192, device=dev)) - y[i]) ** 2).mean(); o.zero_grad(); l.backward(); o.step()
        if s % 200 == 199:
            n.eval()
            with torch.no_grad(): v = ((n(x[5000:]) - y[5000:]) ** 2).mean().item()
            if v < best[0]: best = (v, {a: b.clone() for a, b in n.state_dict().items()})
    n.load_state_dict(best[1]); n.eval()
    def f(Q):
        with torch.no_grad(): return n(t(Q)).cpu().numpy() * ys + ym
    return f
L = {m: ridge(D[f"{m}_probe"].astype(float)) for m in ("ours", "released")}; N = {m: mlp(D[f"{m}_probe"]) for m in L}
for m in L:
    q = D[f"{m}_test"][500:, 2].astype(float); print(f"{m}: own angle R2 linear {r2(L[m][0](q), 'angle'):.3f} mlp {r2(N[m](q), 'angle'):.3f}; angle reader weight size {np.linalg.norm(L[m][1][:, 4:6]):.3f}")
for a, b in (("ours", "released"), ("released", "ours")):
    X, Y = D[f"{a}_anchor"].astype(float), D[f"{b}_anchor"].astype(float); qa, qb = D[f"{a}_test"][500:, 2].astype(float), D[f"{b}_test"][500:, 2].astype(float); tag = f"{a}->{b}"
    maps = {"linear@1024": [linear(X[:1024], Y[:1024])], "linear@64": [linear(X[anchors(type('o', (), {'X': X}), 64, k)], Y[anchors(type('o', (), {'X': X}), 64, k)]) for k in range(5, 10)]}
    for n in (4, 16, 64): maps[f"action@{n}"] = [aff(npz[f"{tag}|{n}|{k}|W"], npz[f"{tag}|{n}|{k}|b"]) for k in range(5, 10)]
    for name, Ts in maps.items():
        R = []
        for T in Ts:
            z = T(qa); fl, fm, rl = L[b][0](z), N[b](z), ridge(T(D[f"{a}_probe"].astype(float)))[0](z)
            sc = lambda f, o: min(100 * r2(f, g) / r2(o, g) for g in G)
            R.append([r2(fl, "angle"), r2(fm, "angle"), r2(rl, "angle"), sc(fl, L[b][0](qb)), sc(fm, N[b](qb))])
        R = np.mean(R, 0); print(f"{tag} {name:12s} angle R2: frozen linear {R[0]:.2f} frozen mlp {R[1]:.2f} refit linear {R[2]:.2f} | Facts score: linear {R[3]:.0f} mlp {R[4]:.0f}", flush=True)
