"""Scores of a follow-up folder (constant floor taken from BASE) and paired scene-bootstrap differences in raw forecast skill. usage: fe_pair.py RECEIVER_DIR BASE_TAG MORE_TAG A:NAME B:NAME ...  (pairs tag:name; difference = first - second)"""
import sys, json, numpy as np
D, B, M = sys.argv[1:4]; b, r = [json.load(open(f"{D}/{t}/eval.json")) for t in (B, M)]; m = b["mean"]; K = ["pusher", "F1_16px", "colour", "shape"]
for n, v in r.items():
    f = r["full_latent_32768B"]; s = [100 * (v[k] - m[k]) / (f[k] - m[k]) for k in K]; print(f"{n:20s} {[round(x) for x in s]} Facts {min(s):.1f} Future {100 * v['forecast_skill'] / f['forecast_skill']:.1f} raw {v['forecast_skill']:.3f}")
def items(p): t, n = p.split(":"); z = np.load(f"{D}/{t}/eval_items.npz"); return z["scene"], z["still"], z[n], z["full_latent_32768B"]
rng = np.random.default_rng(0)
for p, q in zip(sys.argv[4::2], sys.argv[5::2]):
    sc, st, x, full = items(p); _, st2, y, _2 = items(q); assert np.allclose(st, st2); u, iv = np.unique(sc, return_inverse=True); S = np.stack([np.bincount(iv, v) for v in (st, x, y, full)]); W = rng.multinomial(len(u), np.ones(len(u)) / len(u), 4000) @ S.T
    d = 100 * (W[:, 2] - W[:, 1]) / W[:, 0]; fx = 100 * (1 - W[:, 1] / W[:, 0]) / (1 - W[:, 3] / W[:, 0]); t = S.sum(1)
    print(f"{p} minus {q}: raw skill points {100 * (t[2] - t[1]) / t[0]:.1f} ({np.quantile(d, .025):.1f}, {np.quantile(d, .975):.1f}) | first's Future 95% ({np.quantile(fx, .025):.0f}, {np.quantile(fx, .975):.0f}) | scenes {len(u)}")
