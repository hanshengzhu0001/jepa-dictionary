"""NGMA baseline (2611.11460), ported to torch from github.com/mustass/identifiable-alignment (src/ngma/alignment/gw.py
fgw_entropic_jax, geometry/ldd.py tlb_cost) and the paper's Appendix D. LeWM has no decoder, so distances are Euclidean
in latent space (the paper's stated case for whitened JEPAs). An isometry is then a rotation, so the map step is
Procrustes on the coupling + up to 3 rounds of refitting on mutual nearest neighbours, scored label-free by the mutual-
neighbour rate. Deviations: no residual network, n points a side instead of 2000+, looser solver tolerances."""
from action_dictionary import *
torch.set_num_threads(4); T64 = lambda x: torch.tensor(np.asarray(x), dtype=torch.float64)
def dist(X): return torch.cdist(T64(X), T64(X))
def coupling(Za, Zb, maxit=100, sink=300, tol=1e-5, log=False, ef=1e-3):
    Ca, Cb = dist(Za), dist(Zb); s = (Ca.mean() + Cb.mean()) / 2; Ca, Cb = Ca / s, Cb / s; n = len(Ca); lg = -np.log(n)
    Sa, Sb = Ca.sort(1).values, Cb.sort(1).values; c = ((Sa ** 2).sum(1)[:, None] + (Sb ** 2).sum(1)[None] - 2 * Sa @ Sb.T).clamp(min=0) / n
    e0 = .3 * c.max().item(); P = torch.full((n, n), 1 / n ** 2, dtype=torch.float64); v = torch.zeros(n, dtype=torch.float64); Ca2, Cb2 = Ca ** 2, Cb ** 2
    for be, eps in zip((1, .8, .5, 0), (e0, .1 * e0 ** (2 / 3), .01 * e0 ** (1 / 3), ef)):
        for it in range(1 if be == 1 else maxit):
            L = (Ca2 @ P.sum(1))[:, None] + (Cb2 @ P.sum(0))[None] - 2 * Ca @ P @ Cb; K = -(2 * (1 - be) * L + be * c) / (2 - be) / eps; u0 = 0
            for k in range(sink):
                u = lg - torch.logsumexp(K + v[None], 1); v = lg - torch.logsumexp(K + u[:, None], 0)
                if k and (u - u0).abs().max() < 1e-5: break
                u0 = u
            Q = torch.exp(K + u[:, None] + v[None]); d = ((Q - P).norm() / P.norm()).item(); P = Q
            if d < tol: break
        if log: print(f"   beta {be} eps {eps:.4f} outer {it+1} change {d:.1e} GW {(L*P).sum().item():.4f}", flush=True)
    return P.numpy()
def proc(X, Y, w=None):
    U, _, V = np.linalg.svd(X.T @ Y if w is None else X.T @ w @ Y); return U @ V
def mnn(A, B):
    D2 = torch.cdist(T64(A), T64(B)); i, j = D2.argmin(1).numpy(), D2.argmin(0).numpy(); k = np.arange(len(A)); m = j[i] == k; return k[m], i[m]
def ngma(Xa, Xb, seed, n=1000, rounds=3, log=False, ef=1e-3):
    """Xa, Xb: unmatched pools. Returns rotation R for centred data, label-free score, and the coupling's point choice."""
    r = np.random.default_rng(seed); A, B = Xa - Xa.mean(0), Xb - Xb.mean(0); ia, ib = r.permutation(len(A))[:n], r.permutation(len(B))[:n]
    P = coupling(A[ia], B[ib], log=log, ef=ef); R = proc(A[ia], B[ib], P); best = None
    for q in range(rounds + 1):
        i, j = mnn(A @ R, B); sc = len(i) / len(A)
        if best is None or sc > best[0]: best = (sc, R, q)
        R = proc(A[i], B[j])
    return best[1], best[0], best[2], (ia, ib, P)
if __name__ == "__main__":
    Z = D["released_probe"].astype(float); Z = Z - Z.mean(0); Q = np.linalg.qr(np.random.default_rng(0).standard_normal((192, 192)))[0]; H = Z[4000:]
    r2 = lambda R: 1 - ((H @ R - H @ Q) ** 2).sum() / (H ** 2).sum()
    for nm, (A, B) in {"LeWM latents, same points": (Z[:1000], Z[:1000] @ Q), "LeWM latents, different points": (Z[:2000], Z[2000:4000] @ Q)}.items():
        s0 = time.time(); R, sc, q, (ia, ib, P) = ngma(A, B, 0, log=True); hit = np.mean(ia == ib[P.argmax(1)]) if len(A) == 1000 else float('nan')
        print(f"KNOWN ANSWER {nm}: R2 {r2(R):.2f}, coupling picks the right point {hit:.2f}, mutual-neighbour rate {sc:.2f} (true rotation {len(mnn(A@Q,B)[0])/len(A):.2f}), round {q}, {time.time()-s0:.0f}s", flush=True)
    fw, bw = Pair("ours", "released", "dev"), Pair("released", "ours", "dev"); mx, my = fw.pa.mean(0).astype(float), fw.pb.mean(0).astype(float)
    f = lambda R: (lambda z: (z - mx) @ R + my, lambda z: (z - my) @ R.T + mx)
    for k in range(3):
        s0 = time.time(); R, sc, q, _ = ngma(fw.pa.astype(float), fw.pb.astype(float), k, log=k == 0); a, b = fw.score(f(R)[0]), bw.score(f(R)[1])
        print(f"REAL PAIR 0 matches k={k}: ours->rel {a['facts']:.0f}/{a['future']:.0f} rel->ours {b['facts']:.0f}/{b['future']:.0f} mutual-neighbour rate {sc:.3f} {time.time()-s0:.0f}s", flush=True)
    R = proc(fw.X - fw.X.mean(0), fw.Y - fw.Y.mean(0)); print("reference rotation from all matches: mutual-neighbour rate %.3f" % (len(mnn((fw.pa - mx) @ R, fw.pb - my)[0]) / 3000))
