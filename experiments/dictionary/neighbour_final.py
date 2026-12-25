"""E010 frozen final (ridge 1e-3, 3 rounds, chosen on old windows of ours<->released): fresh windows, three pairs, every start + average, controls, second reader."""
import sys; from neighbour_refit import *
from second_reader_lib import mlp, worst
out = {}; L_, R_ = 1e-3, 3
for a, b in (("ours", "released"), ("ours2e4", "released"), ("ours", "ours2e4")):
    S_ = setup(a, b, Fresh); fw, bw, mx, my, A, B = S_; z = np.load(f"../../results/e010/{a}_{b}_right_20.npz")["W"]; rb, ra = mlp(D[f"{b}_probe"]), mlp(D[f"{a}_probe"])
    xa, xb = fw.H[:, -1], bw.H[:, -1]
    def rep(nm, W0, do=True):
        W, V, n = refit(A, B, W0, W0.T, L_, R_) if do else (W0, W0.T, 0); f, g = sc(*S_[:4], W, V); s2 = (worst(rb, (xa - mx) @ W + my, xb), worst(ra, (xb - my) @ V + mx, xa)); q = (f["facts"], f["future"], g["facts"], g["future"], *s2, n)
        out.setdefault(f"{a}|{b}", {})[nm] = q; print(f"{a}->{b} {nm:34s} {fm(f, g)}   second reader facts {s2[0]:.0f} back {s2[1]:.0f}  guessed {n}", flush=True); return W
    for k in range(5): rep(f"start {20+k} + neighbours", z[k])
    rep("average of 5, no neighbours", np.mean(z[:5], 0), False); W = rep("average of 5 + neighbours", np.mean(z[:5], 0))
    i, j = mnn(A @ W, B); SA, SB = D["state_probe"][:3000][i], D["state_probe"][3000:][j]; r = np.random.default_rng(0).permutation(len(j)); wr = lambda u: np.abs((u + np.pi) % (2 * np.pi) - np.pi)
    d = lambda P, Q: (np.median(np.linalg.norm(P[:, 2:4] - Q[:, 2:4], axis=1)), np.degrees(np.median(wr(P[:, 4] - Q[:, 4])))); out[f"{a}|{b}"]["pairs"] = (*d(SA, SB), *d(SA, SB[r]))
    print(f"   guessed matches: median block gap {d(SA,SB)[0]:.0f}px angle {d(SA,SB)[1]:.0f} deg; random pairs {d(SA,SB[r])[0]:.0f}px {d(SA,SB[r])[1]:.0f} deg", flush=True)
    rep("CONTROL random rotation + neighb.", np.linalg.qr(np.random.default_rng(0).standard_normal((192, 192)))[0])
    if (a, b) == ("ours", "released"):
        for k, w in enumerate(np.load("../../results/e010/ours_released_zero_20.npz")["W"]): rep(f"CONTROL zero-action start {20+k} + nb", w)
    json.dump(out, open("../../results/e010/neighbour_final.json", "w"))
print("END")
