"""HGA baseline (2608.28840), re-implemented from the paper: rotation R in O(d) maximising a Gaussian
geodesic kernel between R*pool A and pool B on the unit sphere; sigma 4 -> 0.1 in stages; Riemannian
gradient + Adam + SVD retraction; cosine lr; Procrustes start and anchor weight when matches exist.
Uses the same unmatched pools as ours (1024 points a step). CPU SVD. Not the authors' code."""
from action_dictionary import *
def hga(p, idx, seed, sig=(4, 2, 1, .5, .3, .2, .1), per=60, lr=.03, w=1.0):
    rng = np.random.default_rng(seed); mx, my = p.pa.mean(0), p.pb.mean(0); u = lambda A: t(A / np.linalg.norm(A, axis=1, keepdims=True))
    A, B = u(p.pa - mx), u(p.pb - my); n = len(idx); R = np.linalg.qr(rng.standard_normal((192, 192)))[0]
    if n: Xa, Ya = u(p.X[idx] - mx), u(p.Y[idx] - my); U, _, V = np.linalg.svd((Xa.T @ Ya).cpu().numpy() + 1e-6 * R); R = U @ V
    R = t(R); m = v = torch.zeros_like(R); S = len(sig) * per; s = 0
    ker = lambda a, b, sg, pair=False: torch.exp(-torch.arccos(((a * b).sum(1) if pair else a @ b.T).clamp(-1 + 1e-5, 1 - 1e-5)) ** 2 / (2 * sg * sg))
    for sg in sig:
        for _ in range(per):
            i, j = (torch.as_tensor(rng.integers(0, 3000, 1024), device=dev) for _ in "ab"); Q = R.clone().requires_grad_(True)
            J = torch.log(ker(A[i] @ Q, B[j], sg).mean() + (w * ker(Xa @ Q, Ya, sg, True).mean() if n else 0) + 1e-30); g, = torch.autograd.grad(J, Q)
            g = g - R @ (R.T @ g + g.T @ R) / 2; s += 1; m, v = .9 * m + .1 * g, .999 * v + .001 * g * g
            eta = .001 + .5 * (lr - .001) * (1 + np.cos(np.pi * s / S))
            U, _, V = torch.linalg.svd((R + eta * (m / (1 - .9 ** s)) / ((v / (1 - .999 ** s)).sqrt() + 1e-8)).cpu()); R = (U @ V).to(dev)
    with torch.no_grad(): obj = ker(A[:2000] @ R, B[:2000], .2).mean().item()
    Rn = R.cpu().numpy().astype(float); c = np.sqrt(p.pb.var(0).sum() / p.pa.var(0).sum()); f = lambda Q: (Q - mx) @ Rn * c + my; f.obj = obj
    return f
if __name__ == "__main__":
    p = Pair("ours", "released", "dev"); T0 = time.time()
    for n in (64, 16, 4, 0):
        for lr, w in (((.03, 1.), (.003, 1.), (.003, 100.)) if n else ((.03, 1.), (.1, 1.))):
            f = hga(p, anchors(p, n, 0), 0, lr=lr, w=w); s = p.score(f); print(f"HGA n={n} lr={lr} w={w}: facts {s['facts']:.0f} future {s['future']:.0f} obj {f.obj:.3e}  t={time.time()-T0:.0f}s", flush=True)
