"""E009: why does the reverse direction lag, and why do 0 matched frames fail? (tuning half only)"""
from action_dictionary import *
npz = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/e008/maps.npz"))
PAIRS = P = {("ours", "released"): Pair("ours", "released", "dev"), ("released", "ours"): Pair("released", "ours", "dev")}
def objective(p, T, K=2, N=1500, seed=1):
    """the two label-free terms, on fixed pool samples and actions"""
    rng = np.random.default_rng(seed); z = p.pa[rng.permutation(len(p.pa))[:N]].astype(float); a = t(BANK[rng.permutation(len(BANK))[:N], :K])
    torch.manual_seed(seed); R = torch.nn.functional.normalize(torch.randn(192, 2048), dim=0)
    q = p.pb[rng.permutation(len(p.pb))[:N]]
    sp = ((torch.tensor(T(z), dtype=torch.float32) @ R).sort(0).values - (torch.tensor(q) @ R).sort(0).values).pow(2).mean().item()
    with torch.no_grad():
        ta = p.A.roll(t(z)[:, None], a, K).cpu().numpy().astype(float); tb = p.B.roll(t(T(z))[:, None], a, K).cpu().numpy()
    return sp, ((T(ta.reshape(-1, 192)).reshape(tb.shape) - tb) ** 2).mean()
def line(n, p, T):
    s = p.score(T); sp, ac = objective(p, T); print(f"{n:52s} facts {s['facts']:6.1f} future {s['future']:6.1f} | spread {sp:.4f} action {ac:.4f} sum {sp+ac:.4f}", flush=True)
aff = lambda W, b: (lambda Q: Q @ W + b)
if __name__ == "__main__":
    for d, p in P.items():
        tag, rev = "->".join(d), "->".join(d[::-1]); print("\n==", tag)
        big = linear(p.X, p.Y); line("reference: linear, all 2048 matches", p, big)
        r2 = lambda X, Y, f: 1 - ((f(X) - Y) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum()
        hX, hY = D[f"{p.snd}_test"].reshape(-1, 192).astype(float), D[f"{p.rcv}_test"].reshape(-1, 192).astype(float)
        sv = np.linalg.svd(p.X - p.X.mean(0), compute_uv=False) ** 2; print(f"linear explains {r2(hX, hY, big):.3f} of receiver latents; sender effective dims {sv.sum()**2/(sv**2).sum():.0f}; sender variance/dim {p.X.var(0).mean():.3f}")
        for n in (4, 64):
            for k in (5, 6):
                W, b = npz[f"{tag}|{n}|{k}|W"], npz[f"{tag}|{n}|{k}|b"]; line(f"action@{n} draw {k} (direct)", p, aff(W, b))
                Wr, br = npz[f"{rev}|{n}|{k}|W"], npz[f"{rev}|{n}|{k}|b"]; iv = np.linalg.pinv(Wr, rcond=0.05)
                line(f"action@{n} draw {k} (other direction, inverted)", p, lambda Q: (Q - br) @ iv)
                if k == 5: s1, s2 = (np.linalg.svd(M_, compute_uv=False) for M_ in (W, big(np.eye(192)) - big(np.zeros((1, 192))))); print(f"   stretch factors: learned median {np.median(s1):.2f} min {s1[-1]:.2f}; reference median {np.median(s2):.2f} min {s2[-1]:.2f}")
    p = P[("ours", "released")]; print("\n== zero matches, ours->released")
    for k in range(3): line(f"0 matches, start {k}", p, fit(p, anchors(p, 0, k), k, 1, 1, steps=1500))
    i = anchors(p, 1024, 0); g = fit(p, i, 0, 1, 1, steps=1500); line("action@1024", p, g)
    # start at the reference map, then optimise WITHOUT any matches: does the objective keep it there?
    import action_dictionary as AD
    real = AD.linear; AD.linear = lambda X, Y, s=0: big
    f = fit(p, anchors(p, 4, 0), 0, 1, 1, steps=1500, w_anchor=0.0); AD.linear = real; line("start at reference, matches switched off", p, f)
    print("END")
