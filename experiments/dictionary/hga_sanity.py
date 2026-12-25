"""Validate the HGA re-implementation on problems with a known rotation (0 matches), then ask whether it
stays at the true rotation on the real pair."""
import hga as H; from action_dictionary import *
from types import SimpleNamespace as NS
rng = np.random.default_rng(0); Q = np.linalg.qr(rng.standard_normal((192, 192)))[0]
c = rng.standard_normal((10, 192)) * 3; lab = rng.integers(0, 10, 6000); w = rng.permutation(10) + 1
clus = c[np.searchsorted(np.cumsum(w / w.sum()), rng.random(6000))] + .5 * rng.standard_normal((6000, 192))
real = np.concatenate([D["released_probe"], D["released_anchor"]]).astype(float)[rng.permutation(8048)][:6000]
for name, Z in (("clustered toy data", clus), ("released latents, rotated copy", real)):
    p = NS(pa=Z[:3000], pb=Z[3000:] @ Q, X=Z[:10], Y=Z[:10] @ Q); best = None
    for k in range(6):
        f = H.hga(p, np.array([], int), k, per=100); r = 1 - ((f(Z[3000:]) - Z[3000:] @ Q) ** 2).sum() / ((Z[3000:] - Z[3000:].mean(0)) ** 2).sum()
        if best is None or f.obj > best[0]: best = (f.obj, r)
    print(f"{name}: best of 6 restarts recovers R2={best[1]:.2f} (1 = perfect, -1 = random)", flush=True)
p = Pair("ours", "released", "dev")
for n in (256, 1024):
    for lr in (.003, .0003):
        f = H.hga(p, anchors(p, n, 0), 0, sig=(.3, .2, .1), lr=lr); s = p.score(f); print(f"HGA n={n} lr={lr} {s['facts']:.0f}/{s['future']:.0f}", flush=True)
