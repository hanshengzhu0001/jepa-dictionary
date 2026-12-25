"""E014b follow-up (exploratory, after seeing region_test): is the one-side failure just weak regularisation, and how many matches from the new side repair it?"""
from twinfree import *
from translators import linear, orthogonal
def ridge_to(X, Y, l, rot):
    mx, my = X.mean(0), Y.mean(0); A, B = X - mx, Y - my; K = 0
    if rot: U, _, V = np.linalg.svd(A.T @ B); K = U @ V
    c = l * np.trace(A.T @ A) / 192; W = np.linalg.solve(A.T @ A + c * np.eye(192), A.T @ B + c * K); return lambda Q: (Q - mx) @ W + my
R = {}
for a, b, s in (("ours2", "released", 1), ("ours", "ours2", 2), ("ours", "released", 3)):
    for x, y, side in ((a, b, 0), (b, a, 1)):
        p = Split(x, y, s, side); S = ST[p.tr]; full = dict(H=p.H, own=p.own, blocks=p.blocks, now=p.now, fut=p.fut, mv=p.mv, o=p.o, fo=p.fo)
        for ax in (2, 3):
            c = np.median(S[:, ax]); lo, hi = np.nonzero(S[:, ax] < c - 20)[0], np.nonzero(S[:, ax] > c + 20)[0]
            for low in (True, False):
                w = full["now"][:, ax] < c - 20 if low else full["now"][:, ax] > c + 20
                for k, v in full.items(): setattr(p, k, v[torch.as_tensor(w)] if k == "blocks" else v[w])
                same, oth = (lo, hi) if low else (hi, lo); g = np.random.default_rng(70); i, j = g.permutation(oth)[:1024], g.permutation(same); C = {}
                for l in (1e-3, 1e-2, .1, 1): C[f"other side, ridge {l}"] = ridge_to(p.X[i], p.Y[i], l, False); C[f"other side, pulled to rotation {l}"] = ridge_to(p.X[i], p.Y[i], l, True)
                C["other side, rotation only"] = orthogonal(p.X[i], p.Y[i])
                for m in (16, 64, 256): k = np.r_[i, j[:m]]; C[f"other side + {m} new-side matches"] = linear(p.X[k], p.Y[k]); C[f"only {m} new-side matches"] = linear(p.X[j[:m]], p.Y[j[:m]])
                for nm, T in C.items(): v = p.score(T); R.setdefault(nm, []).append((v["facts"], v["future"]))
        print("done", x, y, flush=True)
for nm, v in R.items(): v = np.array(v); print(f"{nm:38s} facts mean {v[:,0].mean():6.0f} median {np.median(v[:,0]):5.0f} worst {v[:,0].min():6.0f} | future mean {v[:,1].mean():6.0f} worst {v[:,1].min():6.0f} | both>=80: {((v>=80).all(1)).sum()}/{len(v)}")
json.dump({k: v for k, v in R.items()}, open("../../results/e014/region_why.json", "w"))
