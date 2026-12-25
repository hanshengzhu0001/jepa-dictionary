"""HGA (2608.28840), second re-implementation following the paper's appendix: fixed 1024 samples a side, full
kernel matrix, sigma 4 -> 0.1, lr 0.1 -> 0.0005 (its Table 2), Riemannian gradient + Adam + SVD retraction,
many restarts, keep the best objective at sigma 0.2. Known-answer tests first. No public code was found."""
from action_dictionary import *
from types import SimpleNamespace as NS
def hga2(A, B, seed, sig=(4, 2, 1, .5, .3, .2, .1), per=60, lr=.1, lr1=.0005, R0=None, anc=None, w=None):
    """rows of A,B: centred points. Returns orthogonal R with A@R ~ B, and the objective at sigma .2"""
    u = lambda M: t(M / np.linalg.norm(M, axis=1, keepdims=True)); A, B = u(A), u(B); d = A.shape[1]
    R = t(np.linalg.qr(np.random.default_rng(seed).standard_normal((d, d)))[0] if R0 is None else R0); m = torch.zeros_like(R); v = torch.zeros_like(R); S = len(sig) * per; s = 0
    def J(Q, sg):
        lk = -torch.arccos((A @ Q @ B.T).clamp(-1 + 1e-5, 1 - 1e-5)) ** 2 / (2 * sg * sg)
        if anc is not None: lk = torch.cat([lk.flatten(), -torch.arccos((anc[0] @ Q * anc[1]).sum(1).clamp(-1 + 1e-5, 1 - 1e-5)) ** 2 / (2 * sg * sg) + np.log(w)])
        return torch.logsumexp(lk.flatten(), 0) - np.log(len(A) * len(B))
    for sg in sig:
        for _ in range(per):
            Q = R.clone().requires_grad_(True); g, = torch.autograd.grad(J(Q, sg), Q); g = g - R @ (R.T @ g + g.T @ R) / 2; s += 1
            m, v = .9 * m + .1 * g, .999 * v + .001 * g * g; eta = lr1 + .5 * (lr - lr1) * (1 + np.cos(np.pi * s / S))
            U, _, V = torch.linalg.svd((R + eta * (m / (1 - .9 ** s)) / ((v / (1 - .999 ** s)).sqrt() + 1e-8)).cpu()); R = (U @ V).to(dev)
    with torch.no_grad(): return R.cpu().numpy().astype(float), J(R, .2).item()
def toy(name, Zs, shared, restarts, **kw):
    Q = np.linalg.qr(np.random.default_rng(0).standard_normal((Zs.shape[1],) * 2))[0]; Z = Zs - Zs.mean(0); perm = np.random.default_rng(1).permutation(1024); s0 = time.time()
    A, B = Z[:1024], (Z[perm] if shared else Z[1024:2048]) @ Q; H = Z[2048:]; out = []
    for k in range(restarts):
        R, o = hga2(A, B, k, **kw); out.append((o, 1 - ((H @ R - H @ Q) ** 2).sum() / (H ** 2).sum()))
    out.sort(reverse=True); oT = None; u = lambda M: M / np.linalg.norm(M, axis=1, keepdims=True); c = np.arccos(np.clip(u(A @ Q) @ u(B).T, -1, 1)); from numpy import log, exp
    e = -c ** 2 / .08; oT = e.max() + log(exp(e - e.max()).mean())
    print(f"{name:34s} shared={shared} restarts={restarts} {kw}: best objective {out[0][0]:.2f} (true rotation {oT:.2f}) -> R2 {out[0][1]:.2f}; best R2 of any restart {max(o[1] for o in out):.2f}  {time.time()-s0:.0f}s", flush=True)
if __name__ == "__main__":
    if sys.platform == "darwin" and "go" not in sys.argv: sys.exit("run on the Jetson")
    r = np.random.default_rng(0); w = r.permutation(10) + 1.
    def clus(d, n=3000): c = r.standard_normal((10, d)) * 3; return c[r.choice(10, n, p=w / w.sum())] + .5 * r.standard_normal((n, d))
    real = D["released_probe"].astype(float)[:4000]
    for nm, Z in (("clusters, 10-d", clus(10)), ("LeWM latents, rotated copy", real)):
        for sh in (True, False):
            for lr in (.1, .01): toy(nm, Z, sh, 10, lr=lr)
    fw, bw = Pair("ours", "released", "dev"), Pair("released", "ours", "dev")
    for nm, Xa, Xb in (("same frames, shuffled", fw.X[:1024], fw.Y[:1024][np.random.default_rng(1).permutation(1024)]), ("different frames", fw.pa.astype(float), fw.pb.astype(float))):
        mx, my = Xa.mean(0), Xb.mean(0); best = None; s0 = time.time()
        for lr in (.1, .01):
            for k in range(10):
                q = np.random.default_rng(k); R, o = hga2((Xa - mx)[q.permutation(len(Xa))[:1024]], (Xb - my)[q.permutation(len(Xb))[:1024]], k, lr=lr)
                if best is None or o > best[0]: best = (o, R, lr)
        R = best[1]; a, b = fw.score(lambda z: (z - mx) @ R + my), bw.score(lambda z: (z - my) @ R.T + mx)
        print(f"REAL PAIR {nm}: best of 20 (lr {best[2]}) objective {best[0]:.2f}: ours->rel {a['facts']:.0f}/{a['future']:.0f} rel->ours {b['facts']:.0f}/{b['future']:.0f} {time.time()-s0:.0f}s", flush=True)
    print("END")
