"""E023: translate changes (later latent minus earlier latent) with the frozen E015 dictionaries. Rules: docs/experiments/E023. Usage: change_test.py OUT.json"""
import sys; OUT_ = sys.argv[1]; sys.argv = sys.argv[:1]
from twinfree import *; from translators import linear
G = {"robot": slice(0, 2), "block": slice(2, 4), "angle": slice(4, 6)}; res = {}
def r2(p, y, mv): return {g: float(1 - ((p - y)[(mv if g != "robot" else slice(None))][:, s] ** 2).sum() / (y[(mv if g != "robot" else slice(None))][:, s] ** 2).sum()) for g, s in G.items()}
cos = lambda u, v: float(np.mean((u * v).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1)))
for a, b, s in (("ours2", "released", 1), ("ours", "ours2", 2), ("ours", "released", 3), ("ours2", "released", 4), ("ours", "ours2", 5), ("ours", "released", 6)):
    C = ctx(a, b, s); z = np.load(f"../../results/e015/final_{a}_{b}_split{s}.npz"); ts = np.random.default_rng(500 + s).permutation(185)[140:]; w = np.isin(fT_, ts); r = np.random.default_rng(s).permutation(len(C[0].X))[:1024]
    for q, W, mi, mo in ((C[0], z["W"], z["mx"], z["my"]), (C[1], z["V"], z["my"], z["mx"])):
        A, B, Y = LW(q.snd)[w].astype(float), LW(q.rcv)[w].astype(float), Yof(WS[w]); P = q.read(np.eye(192)) - q.read(np.zeros((1, 192))); F = linear(q.X[r], q.Y[r]); L = F(np.eye(192)) - F(np.zeros((1, 192)))
        for nm, i, j in (("25 steps", HIST - 1, -1), ("5 steps", HIST - 1, HIST)):
            dA, dB, dY = A[:, j] - A[:, i], B[:, j] - B[:, i], Y[:, j] - Y[:, i]; mv = np.linalg.norm(dY[:, 2:4], axis=1) > (5 if nm == "25 steps" else 1); own = r2(dB @ P, dY, mv); sh = np.random.default_rng(0).permutation(len(dA)); row = dict(own=own, n=len(dA), moved=int(mv.sum()))
            for k, d in (("translated", dA @ W), ("matches1024", dA @ L), ("untranslated", dA), ("other_window", (dA @ W)[sh])): f = r2(d @ P, dY, mv); row[k] = dict(r2=f, score=min(100 * f[g] / own[g] for g in G), cos=cos(d, dB))
            yo = Y[:, i]; one = lambda x: {g: float(1 - ((x - yo)[:, v] ** 2).sum() / ((yo - yo.mean(0))[:, v] ** 2).sum()) for g, v in G.items()}; o1, t1 = one(q.read(B[:, i])), one(q.read((A[:, i] - mi) @ W + mo)); row["single_moment_score"] = min(100 * t1[g] / o1[g] for g in G)
            row["valid"] = min(own.values()) >= .5; res[f"{s}|{q.snd}->{q.rcv}|{nm}"] = row
            print(f"split {s} {q.snd:>8s}->{q.rcv:8s} {nm:8s} own R2 " + " ".join(f"{own[g]:.2f}" for g in G) + " | translated " + " ".join(f"{row['translated']['r2'][g]:.2f}" for g in G) + " | score " + "  ".join(f"{k} {row[k]['score']:.0f}" for k in ("translated", "matches1024", "untranslated", "other_window")) + f" | cos {row['translated']['cos']:.2f} | one moment {row['single_moment_score']:.0f} | valid {row['valid']}", flush=True)
ok = [s for s in range(1, 7) if all(v["valid"] and v["translated"]["score"] >= 80 for k, v in res.items() if k.startswith(f"{s}|") and k.endswith("|25 steps"))]
json.dump(res, open(OUT_, "w")); print("both directions >= 80 at 25 steps:", ok, "PASS" if len(ok) >= 5 else "FAIL"); print("E023 DONE")
