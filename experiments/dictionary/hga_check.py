"""Is HGA's failure the optimiser or the objective? (a) known answer: rotated copy of the same latents.
(b) compare HGA's objective at the near-true rotation (Procrustes on 2048 matches) with what it finds."""
import hga as H; from action_dictionary import *
from translators import orthogonal
p = Pair("ours", "released", "dev")
def obj(T, pa, pb, sg):
    A = T(pa.astype(float)) - pb.mean(0); B = pb - pb.mean(0); A, B = (t(v / np.linalg.norm(v, axis=1, keepdims=True)) for v in (A, B))
    return torch.exp(-torch.arccos((A[:2500] @ B[:2500].T).clamp(-1 + 1e-5, 1 - 1e-5)) ** 2 / (2 * sg * sg)).mean().item()
tr = orthogonal(p.X, p.Y); s = p.score(tr); print(f"near-true rotation: facts {s['facts']:.0f} future {s['future']:.0f}")
fs = {"near-true": tr, "HGA n=0": H.hga(p, anchors(p, 0, 0), 0), "HGA n=64": H.hga(p, anchors(p, 64, 0), 0)}
for k, f in fs.items(): print(f"{k:10s}", " ".join(f"J(sigma={g})={obj(f, p.pa, p.pb, g):.3e}" for g in (1, .5, .3, .2)))
for sig in ((.5, .3, .2, .1), (.3, .2, .1)):
    for n in (64, 16): f = H.hga(p, anchors(p, n, 0), 0, sig=sig, lr=.003); s = p.score(f); print(f"HGA n={n} sigma {sig}: {s['facts']:.0f}/{s['future']:.0f} J(.2)={obj(f, p.pa, p.pb, .2):.3e}")
best = max((H.hga(p, anchors(p, 0, 0), k, per=100) for k in range(12)), key=lambda f: obj(f, p.pa, p.pb, .2)); s = p.score(best); print(f"HGA n=0 best of 12 restarts: {s['facts']:.0f}/{s['future']:.0f} J(.2)={obj(best, p.pa, p.pb, .2):.3e}")
