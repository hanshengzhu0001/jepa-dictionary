"""E009c: two-way action dictionary. One matrix W serves both directions: A->B is zW, B->A is zW^T
(justified when both spaces have near-identity covariance). Loss = anchors + spread + action in BOTH
directions + no-squash. Also returns the label-free objective, used to choose among restarts."""
from action_dictionary import *
def fit2(pab, pba, idx, seed, steps=1500, K=2, lr=3e-3, iso=.3, bs=256, pool=3000, w_spread=1, seed_start=None, act='right'):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); n = len(idx); start = np.random.default_rng(1000 + (seed if seed_start is None else seed_start))
    PA, PB = pab.pa[:pool], pab.pb[:pool]; mx, my = PA.mean(0).astype(float), PB.mean(0).astype(float)
    Q0 = np.linalg.qr(start.standard_normal((192, 192)))[0]
    if n: U, _, V = np.linalg.svd((pab.X[idx] - mx).T @ (pab.Y[idx] - my) + 1e-6 * Q0); Q0 = U @ V
    W = t(Q0).requires_grad_(True); a0, b0 = t(mx), t(my); A, B = t(PA), t(PB); Xa, Ya = t(pab.X[idx]), t(pab.Y[idx]); bank = t(BANK); I = torch.eye(192, device=dev)
    opt = torch.optim.Adam([W], lr); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    F = lambda z: (z - a0) @ W + b0; Bk = lambda z: (z - b0) @ W.T + a0; tail = []
    for s in range(steps):
        za, zb = (P_[torch.as_tensor(rng.integers(0, len(P_), bs), device=dev)] for P_ in (A, B)); loss = 0
        if n: loss = ((F(Xa) - Ya) ** 2).mean() + ((Bk(Ya) - Xa) ** 2).mean()
        R = torch.nn.functional.normalize(torch.randn(192, 256, device=dev), dim=0); sw = lambda u, v: ((u @ R).sort(0).values - (v @ R).sort(0).values).pow(2).mean()
        a = bank[torch.as_tensor(rng.integers(0, len(bank), bs // 2), device=dev), :K] * (act == 'right'); h = bs // 2
        with torch.no_grad(): ta, tb = pab.A.roll(za[:h, None], a, K), pab.B.roll(zb[:h, None], a, K)
        lab = w_spread * (sw(F(za), zb) + sw(Bk(zb), za)) + ((pab.B.roll(F(za[:h])[:, None], a, K) - F(ta)) ** 2).mean() + ((pab.A.roll(Bk(zb[:h])[:, None], a, K) - Bk(tb)) ** 2).mean()
        loss = loss + lab + iso * ((W.T @ W - I) ** 2).sum() / 192
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if s >= steps - 100: tail.append(lab.item())
    Wn = W.detach().cpu().numpy().astype(float)
    return (lambda Q: (Q - mx) @ Wn + my), (lambda Q: (Q - my) @ Wn.T + mx), float(np.mean(tail))
if __name__ == "__main__":
    fw, bw = Pair("ours", "released", "dev"), Pair("released", "ours", "dev")
    def go(n, k, label="", **kw):
        s0 = time.time(); f, g, obj = fit2(fw, bw, anchors(fw, n, k), k, **kw); a, b = fw.score(f), bw.score(g)
        print(f"two-way n={n} k={k} {label:22s} ours->rel {a['facts']:.0f}/{a['future']:.0f}  rel->ours {b['facts']:.0f}/{b['future']:.0f}  label-free objective {obj:.4f}  {time.time()-s0:.0f}s", flush=True)
    def refine(n, k, **kw):
        """two-way (0 matches) first, then free the map from being a rotation, one direction at a time"""
        f, g, _ = fit2(fw, bw, anchors(fw, n, k) if n else np.array([], int), k)
        for p, T in ((fw, f), (bw, g)):
            W0 = T(np.eye(192) + p.pa.mean(0)) - T(p.pa.mean(0)[None].astype(float)); r = p.score(fit(p, anchors(p, n, k), k, 1, 1, steps=800, lr=1e-3, W_init=W0, **kw))
            print(f"two-way then free n={n} k={k} {kw} {p.snd}->{p.rcv} before {p.score(T)['facts']:.0f}/{p.score(T)['future']:.0f} after {r['facts']:.0f}/{r['future']:.0f}", flush=True)
    for a in sys.argv[1:]: exec(a)
    print("END")
