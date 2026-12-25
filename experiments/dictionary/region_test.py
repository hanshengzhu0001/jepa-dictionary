"""E014b: fit a dictionary only on frames with the block on one side, freeze it, use it on test demonstrations with the block on the other side.
Same number of true matches in every condition. Test demonstrations are never used for fitting. Fixed before running: linear map, n=1024 and 256, 3 draws, gap of 40 px between sides."""
from twinfree import *
from translators import linear
res = {}
for a, b, s in (("ours2", "released", 1), ("ours", "ours2", 2), ("ours", "released", 3)):
    for x, y, side in ((a, b, 0), (b, a, 1)):
        p = Split(x, y, s, side); S = ST[p.tr]; full = dict(H=p.H, own=p.own, blocks=p.blocks, now=p.now, fut=p.fut, mv=p.mv, o=p.o, fo=p.fo)
        for ax, nm in ((2, "x"), (3, "y")):
            c = np.median(S[:, ax]); lo, hi = np.nonzero(S[:, ax] < c - 20)[0], np.nonzero(S[:, ax] > c + 20)[0]
            for tside in ("low", "high"):
                w = full["now"][:, ax] < c - 20 if tside == "low" else full["now"][:, ax] > c + 20
                for k, v in full.items(): setattr(p, k, v[torch.as_tensor(w)] if k == "blocks" else v[w])
                same, other = (lo, hi) if tside == "low" else (hi, lo)
                for n in (1024, 256):
                    for cond, pool in (("same side", same), ("other side", other), ("both sides", np.arange(len(S)))):
                        q = []; r2 = []
                        for k in range(3):
                            i = np.random.default_rng(70 + k).permutation(pool)[:n]; assert len(i) == n; T = linear(p.X[i], p.Y[i]); v = p.score(T); q.append((v["facts"], v["future"])); Q, O = T(p.H[:, -1]), p.own[:, -1]; r2.append(100 * (1 - ((Q - O) ** 2).sum() / ((O - O.mean(0)) ** 2).sum()))
                        m = np.mean(q, 0); res[f"{x}>{y}|{nm}|{tside}|{n}|{cond}"] = [float(m[0]), float(m[1]), float(np.mean(r2)), int(w.sum())]
                        print(f"{x}->{y} block {nm} test {tside:4s} ({w.sum()} windows) n={n} fit {cond:10s} facts {m[0]:.0f} future {m[1]:.0f} latent R2 {np.mean(r2):.0f}", flush=True)
os.makedirs("../../results/e014", exist_ok=True); json.dump(res, open("../../results/e014/region.json", "w"))
print("\nMEAN over 6 directions x 4 region tests (worst in brackets)")
for n in (1024, 256):
    for c in ("same side", "both sides", "other side"): v = np.array([r[:3] for k, r in res.items() if k.endswith(f"|{n}|{c}")]); print(f"n={n} {c:10s} facts {v[:,0].mean():.0f} ({v[:,0].min():.0f}) future {v[:,1].mean():.0f} ({v[:,1].min():.0f}) R2 {v[:,2].mean():.0f}; both >=80 in {((v[:,0]>=80)&(v[:,1]>=80)).sum()}/{len(v)}")
