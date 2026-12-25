"""E011 test splits 1-3 (split 0 was used for tuning). FROZEN: average of 3 zero-match two-way maps, then 3 rounds of neighbour refit pulled to the start (strength 1).
Plus: E008's one-way few-match recipe, unchanged, re-run without twins (2 draws). Second reader for the zero-match maps."""
from twinfree import *
def pull(A, B, W, V, l=1., rounds=3):
    W0, V0 = W, V; h = lambda P, Q, K0: np.linalg.solve(P.T @ P + l * len(P) * np.eye(192), P.T @ Q + l * len(P) * K0)
    for _ in range(rounds): i, j = mnn(A @ W, B); W, V = h(A[i], B[j], W0), h(B[j], A[i], V0)
    return W, V
def second(p, T):
    Yp, Yt = Yof(ST[p.tr]), p.now; ym, ys = Yp.mean(0), Yp.std(0); torch.manual_seed(0); X = p.Y; n = torch.nn.Sequential(torch.nn.Linear(192, 512), torch.nn.GELU(), torch.nn.Dropout(.1), torch.nn.Linear(512, 6)).to(dev); x, y = t(X), t((Yp - ym) / ys); o = torch.optim.AdamW(n.parameters(), 1e-3, weight_decay=.05); n.train()
    for _ in range(3000): i = torch.randint(0, len(X), (256,), device=dev); l = ((n(x[i] + .1 * torch.randn(256, 192, device=dev)) - y[i]) ** 2).mean(); o.zero_grad(); l.backward(); o.step()
    n.eval(); f = lambda Q: n(t(Q)).detach().cpu().numpy() * ys + ym; r2 = lambda Q, g: 1 - ((Q - Yt)[:, G[g]] ** 2).sum() / ((Yt - Yt.mean(0))[:, G[g]] ** 2).sum()
    return min(100 * r2(f(T(p.H[:, -1])), g) / r2(f(p.own[:, -1]), g) for g in G)
res = {}
for a, b, s in (("ours2e4", "released", 1), ("ours", "ours2e4", 2), ("ours", "released", 3)):
    C = ctx(a, b, s); fw, bw, mx, my, A, B = C; log = res[f"{a}|{b}|{s}"] = {}; Ws = np.load(f"../../results/e011/{a}_{b}_split{s}_ours.npz")["W"][:3]; M = np.mean(Ws, 0); print(f"### {a}->{b} split {s}", flush=True)
    rep(C, "ZERO average of 3", M, M.T, log); W, V = pull(A, B, M, M.T); rep(C, "ZERO final (pulled neighbours)", W, V, log)
    z = (second(fw, lambda q: (q - mx) @ W + my), second(bw, lambda q: (q - my) @ V + mx)); log["second"] = [float(v) for v in z]; print(f"    second reader Facts {z[0]:.0f} back {z[1]:.0f}", flush=True); np.savez(f"../../results/e011/final_{a}_{b}_split{s}.npz", W=W, V=V, mx=mx, my=my)
    json.dump(res, open("../../results/e011/final.json", "w"))
from translators import linear
for a, b, s in (("ours2e4", "released", 1), ("ours", "released", 3)):
    C = ctx(a, b, s); log = res[f"{a}|{b}|{s}"]
    for n in (4, 16, 64):
        for k in (0, 1):
            i = np.random.default_rng(900 + k).permutation(len(C[0].X))[:n]; v = []; l = []
            for p in C[:2]: q = p.score(fit(p, i, k, 1, 1, steps=1500)); v += [q["facts"], q["future"]]; q = p.score(linear(p.X[i], p.Y[i], k)); l += [q["facts"], q["future"]]
            log[f"action@{n}|{k}"], log[f"linear@{n}|{k}"] = [float(x) for x in v], [float(x) for x in l]; print(f"{a}->{b} split {s} {n} true matches draw {k}: action {v[0]:.0f}/{v[1]:.0f} back {v[2]:.0f}/{v[3]:.0f} | plain {l[0]:.0f}/{l[1]:.0f} back {l[2]:.0f}/{l[3]:.0f}", flush=True); json.dump(res, open("../../results/e011/final.json", "w"))
print("END")
