"""E010 dev sweep (zero matches): start from the average of 5 two-way maps, then refine label-free.
mode tied: one W both ways. mode free: separate forward W and backward V + round-trip penalty (no rotation constraint)."""
from action_dictionary import *
def refine(pab, pba, W0, seed=0, steps=800, lr=1e-3, K=2, iso=0.0, cyc=1.0, bs=512, tied=False, pool=3000, ema=0.0, wd=0.0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); PA, PB = pab.pa[:pool], pab.pb[:pool]; mx, my = PA.mean(0).astype(float), PB.mean(0).astype(float)
    W = t(W0).requires_grad_(True); V = W if tied else t(W0.T).requires_grad_(True); a0, b0, A, B, bank = t(mx), t(my), t(PA), t(PB), t(BANK); I = torch.eye(192, device=dev)
    opt = torch.optim.Adam([W] if tied else [W, V], lr); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    F = lambda z: (z - a0) @ W + b0; Bk = lambda z: (z - b0) @ (W.T if tied else V) + a0
    for s in range(steps):
        za, zb = (P_[torch.as_tensor(rng.integers(0, len(P_), bs), device=dev)] for P_ in (A, B)); h = bs // 2
        R = torch.nn.functional.normalize(torch.randn(192, 256, device=dev), dim=0); sw = lambda u, v: ((u @ R).sort(0).values - (v @ R).sort(0).values).pow(2).mean()
        a = bank[torch.as_tensor(rng.integers(0, len(bank), h), device=dev), :K]
        with torch.no_grad(): ta, tb = pab.A.roll(za[:h, None], a, K), pab.B.roll(zb[:h, None], a, K)
        loss = sw(F(za), zb) + sw(Bk(zb), za) + ((pab.B.roll(F(za[:h])[:, None], a, K) - F(ta)) ** 2).mean() + ((pab.A.roll(Bk(zb[:h])[:, None], a, K) - Bk(tb)) ** 2).mean()
        loss = loss + cyc * (((Bk(F(za)) - za) ** 2).mean() + ((F(Bk(zb)) - zb) ** 2).mean()) + iso * ((W.T @ W - I) ** 2).sum() / 192
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    w, v = W.detach().cpu().numpy().astype(float), (W.T if tied else V).detach().cpu().numpy().astype(float)
    return (lambda Q: (Q - mx) @ w + my), (lambda Q: (Q - my) @ v + mx), w, v
if __name__ == "__main__":
    m = np.load("../../results/e009/maps_twoway.npz"); W0 = np.mean([m[f"f{k}W"] for k in range(10, 15)], 0); fw, bw = Pair("ours", "released", "dev"), Pair("released", "ours", "dev")
    for nm, kw in {"tied": dict(tied=True), "free": {}, "free cyc.3": dict(cyc=.3), "free cyc3": dict(cyc=3.), "free K4": dict(K=4), "free lr3e-4": dict(lr=3e-4)}.items():
        s0 = time.time(); f, g, _, _ = refine(fw, bw, W0, **kw); a, b = fw.score(f), bw.score(g); fmt = lambda s: f"{s['facts']:.0f}/{s['future']:.0f} [" + " ".join(f"{x:.0f}" for x, _ in s['groups'].values()) + "]"
        print(f"avg5 -> refine {nm:14s} ours->rel {fmt(a)}  rel->ours {fmt(b)}  {time.time()-s0:.0f}s", flush=True)
