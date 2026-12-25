"""E010: ADR-0011 amendment. Facts on the FRESH windows with a second, nonlinear reader (MLP on the receiver's own probe latents), frozen, worst group.
Maps: ours (average, refined), NGMA best by own score + average of 5, rotation/linear@1024."""
import sys; from final_avg_base import *
from translators import linear, orthogonal
Yp = Yof(D["state_probe"]); Yt = Yof(N["state_fresh"][:, 2]); ym, ys = Yp.mean(0), Yp.std(0)
r2 = lambda p, g: 1 - ((p - Yt)[:, G[g]] ** 2).sum() / ((Yt - Yt.mean(0))[:, G[g]] ** 2).sum()
def mlp(X, seed=0):
    torch.manual_seed(seed); n = torch.nn.Sequential(torch.nn.Linear(192, 512), torch.nn.GELU(), torch.nn.Dropout(.1), torch.nn.Linear(512, 6)).to(dev); x, y = t(X), t((Yp - ym) / ys); o = torch.optim.AdamW(n.parameters(), 1e-3, weight_decay=.05); best = (9e9, None)
    for s in range(4000):
        i = torch.randint(0, 5000, (256,), device=dev); n.train(); l = ((n(x[i] + .1 * torch.randn(256, 192, device=dev)) - y[i]) ** 2).mean(); o.zero_grad(); l.backward(); o.step()
        if s % 200 == 199:
            n.eval()
            with torch.no_grad(): v = ((n(x[5000:]) - y[5000:]) ** 2).mean().item()
            if v < best[0]: best = (v, {a: b.clone() for a, b in n.state_dict().items()})
    n.load_state_dict(best[1]); n.eval(); return lambda Q: n(t(Q)).detach().cpu().numpy() * ys + ym
def lin(X): mx = X.mean(0); C = X - mx; W = np.linalg.solve(C.T @ C + 1e-3 * np.trace(C.T @ C) / 192 * np.eye(192), C.T @ (Yp - ym)); return lambda Q: (Q - mx) @ W + ym
for a, b in (("ours", "released"), ("ours2e4", "released"), ("ours", "ours2e4")):
    M = {}; z = np.load(f"../../results/e010/{a}_{b}_right_20.npz"); M["ours: average of 5"] = (np.mean(z["W"][:5], 0), np.mean(z["W"][:5], 0).T); r = np.load(f"../../results/e010/{a}_{b}_right_20_refined24.npz"); M["ours: refined"] = (r["W"], r["V"]); mx, my = z["mx"], z["my"]
    try: g = np.load(f"ngma_{a}_{b}.npz"); M["NGMA best"] = (g["W"][0], g["W"][0].T); M["NGMA avg 5"] = (np.mean(g["W"][:5], 0), np.mean(g["W"][:5], 0).T)
    except FileNotFoundError: pass
    for s, q, u, v in ((a, b, 0, (mx, my)), (b, a, 1, (my, mx))):
        rl, rm = lin(D[f"{q}_probe"].astype(float)), mlp(D[f"{q}_probe"]); own, src = N[f"{q}_fresh"][:, 2].astype(float), N[f"{s}_fresh"][:, 2].astype(float)
        X, Y = D[f"{s}_anchor"].astype(float)[:1024], D[f"{q}_anchor"].astype(float)[:1024]; maps = {k: (lambda Z, w=w: (Z - v[0]) @ w[u] + v[1]) for k, w in M.items()} | {"rotation 1024": orthogonal(X, Y), "linear 1024": linear(X, Y)}
        for k, T_ in maps.items(): sc = lambda f: min(100 * r2(f(T_(src)), e) / r2(f(own), e) for e in G); print(f"{s}->{q} {k:20s} Facts first reader {sc(rl):.0f} second reader {sc(rm):.0f}", flush=True)
