"""E015 dev, split 0 ONLY: same zero-match start, but guessed matches come from many more unmatched frames (encode_many.py). No true matches used."""
from twinfree import *
Mz = np.load(os.path.expanduser(os.environ.get("MANY", "~/jepa_data/results/e014/many.npz"))); off = np.r_[0, np.cumsum(ln)[:-1]]; EP = np.searchsorted(off, Mz["idx"], side="right") - 1
assert (FAM[EP] == Mz["fam"]).all(); MF = Mz["fam"]; MS = Mz["state"]; cache = {}
def lat(m): cache.setdefault(m, Mz[m]); return cache[m]
def near(P, Q, ch=4096):
    """index of nearest Q row for each P row"""
    P, Q = t(P), t(Q); return torch.cat([torch.cdist(P[i:i + ch], Q).argmin(1) for i in range(0, len(P), ch)]).cpu().numpy()
def mutual(P, Q): a, b = near(P, Q), near(Q, P); i = np.nonzero(b[a] == np.arange(len(P)))[0]; return i, a[i]
def dense(a, b, seed, n, r=0):
    p = np.random.default_rng(500 + seed).permutation(185); g = np.random.default_rng(r); i, j = (g.permutation(np.nonzero(np.isin(MF, q))[0])[:n] for q in (p[:70], p[70:140])); return lat(a)[i].astype(float), lat(b)[j].astype(float), MS[i], MS[j]
def pullrefit(A, B, W0, V0, l, rounds, W=None, V=None):
    W, V = (W0, V0) if W is None else (W, V); h = lambda P, Q, K0: np.linalg.solve(P.T @ P + (l * len(P) + 1e-3 * np.trace(P.T @ P) / 192) * np.eye(192), P.T @ Q + (l * len(P) + 1e-3 * np.trace(P.T @ P) / 192) * K0)
    for _ in range(rounds): i, j = mutual(A @ W, B); W, V = h(A[i], B[j], W0), h(B[j], A[i], V0)
    return W, V, i, j
if __name__ == "__main__":
    a, b = sys.argv[1:3]; C = ctx(a, b, 0); fw, bw, mx, my, _, _ = C; Ws = np.load(f"../../results/{sys.argv[3]}/{a}_{b}_split0_ours.npz")["W"][:3]; M = np.mean(Ws, 0); log = {}; rep(C, "average of 3 (start)", M, M.T, log)
    for n in (3000, 12000, 45000):
        A, B, sa, sb = dense(a, b, 0, n); A, B = A - mx, B - my
        u = lambda S: np.c_[S[:, :4], 100 * np.sin(S[:, 4]), 100 * np.cos(S[:, 4])]; k = near(u(sa), u(sb)); print(f"n={len(A)}/{len(B)} closest possible partner {gap(sa, sb[k])[0]:.0f}px", flush=True)
        for l in (1, .3, .1, .03, 0):
            for r in (3, 10): W, V, i, j = pullrefit(A, B, M, M.T, l, r); q = gap(sa[i], sb[j]); rep(C, f"n={n} pull {l} rounds {r} ({len(i)} pairs {q[0]:.0f}px {q[1]:.0f}deg)", W, V, log)
    print("END")
