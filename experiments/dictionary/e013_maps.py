"""E013 step 1: collect the frozen dictionaries for the robot test. Usage: e013_maps.py <a> <b> <split> <zero_match_npz> <out.npz>
f_* maps a->b, g_* maps b->a. Plain dictionaries use true matches from non-test demonstrations only (same draw as twinfree.py)."""
import sys; args = sys.argv[1:]; from twinfree import *
from translators import linear
a, b, s, z, out = args; C = ctx(a, b, int(s)); z = np.load(z); r = np.random.default_rng(int(s)).permutation(len(C[0].X)); m = {}; I = np.eye(192); O = np.zeros((1, 192))
m["f_zero_W"], m["f_zero_b"], m["g_zero_W"], m["g_zero_b"] = z["W"], z["my"] - z["mx"] @ z["W"], z["V"], z["mx"] - z["my"] @ z["V"]
for n in (64, 1024):
    for d_, p in (("f", C[0]), ("g", C[1])): T = linear(p.X[r[:n]], p.Y[r[:n]]); m[f"{d_}_plain{n}_W"], m[f"{d_}_plain{n}_b"] = T(I) - T(O), T(O)[0]
m["f_mean"], m["g_mean"] = C[0].Y.mean(0), C[1].Y.mean(0)            # average receiver latent = "no message"
_, g_ = np.unique(np.round(E_["s0"][:, 2:5], 3), axis=0, return_inverse=True); m["fam"] = FAM; m["test"] = np.random.default_rng(500 + int(s)).permutation(185)[140:]
for d_, p in (("f", C[0]), ("g", C[1])):
    for k in ("zero", "plain64", "plain1024"): q = p.score(lambda Q: Q @ m[f"{d_}_{k}_W"] + m[f"{d_}_{k}_b"]); print(f"{p.snd}->{p.rcv} {k}: {q['facts']:.0f}/{q['future']:.0f}", flush=True)
np.savez(out, **m)
