"""E011: twin-free test. The PushT dataset is 185 original demonstrations x 101 noisy replays, so 'disjoint episodes' were near-copies.
Here whole demonstration FAMILIES are split: 70 for the sender's frames, 70 for the receiver's, 45 for testing (split seed s).
Nothing about the test families reaches the map or the Facts reader. Recipe frozen from E009/E010 (two-way start, then neighbour refit ridge 1e-3 x3)."""
import sys; from neighbour_refit import *
E_ = np.load(f"{W_}/eps.npz"); _, FAM = np.unique(np.round(E_["s0"][:, 2:5], 3), axis=0, return_inverse=True); FAM = FAM.ravel()
L0 = np.load(f"{W_}/latents.npz"); ln = E_["ln"]; eps = np.random.default_rng(6).permutation(np.nonzero(ln > 40)[0])
assert (eps[:2048] == L0["eA"]).all() and (eps[2048:8048] == L0["eP"]).all()
fF, fT_ = FAM[eps[:8048]], FAM[np.r_[eps[8048:9048], eps[9048:10048]]]           # family of each single frame / each window
ST = np.concatenate([D["state_anchor"], D["state_probe"]]); WS = np.concatenate([D["state_test"], N["state_fresh"]]); WB = np.concatenate([D["blocks"], N["blocks_fresh"]])
LF = lambda m: np.concatenate([D[f"{m}_anchor"], D[f"{m}_probe"]]); LW = lambda m: np.concatenate([D[f"{m}_test"], N[f"{m}_fresh"]])
class Split(Pair):
    """side: which half of the split is the sender's. (a->b: sender side 0; b->a: side 1)"""
    def __init__(s, x, y, seed, side):
        s.snd, s.rcv = x, y; s.A, s.B = Pred(x), Pred(y); p = np.random.default_rng(500 + seed).permutation(185); g = (p[:70], p[70:140]); ts = p[140:]
        s.iS, s.iR = np.nonzero(np.isin(fF, g[side]))[0], np.nonzero(np.isin(fF, g[1 - side]))[0]; s.pa, s.pb = LF(x)[s.iS], LF(y)[s.iR]; s.sa, s.sb = ST[s.iS], ST[s.iR]
        w = np.isin(fT_, ts); s.H, s.own = LW(x)[w][:, :HIST].astype(float), LW(y)[w][:, :HIST].astype(float); s.blocks = t(WB[w]); Yt = Yof(WS[w]); s.now, s.fut = Yt[:, 2], Yt[:, -1]
        s.mv = np.linalg.norm((s.fut - s.now)[:, 2:4], axis=1) > 5; tr = np.nonzero(~np.isin(fF, ts))[0]; s.tr = tr; s.X, s.Y = LF(x)[tr].astype(float), LF(y)[tr].astype(float)
        Yp = Yof(ST[tr]); ux, uy = s.Y.mean(0), Yp.mean(0); Xc = s.Y - ux; P = np.linalg.solve(Xc.T @ Xc + 1e-3 * np.trace(Xc.T @ Xc) / 192 * np.eye(192), Xc.T @ (Yp - uy)); s.read = lambda Q: (Q - ux) @ P + uy
        s.o, s.fo = s.read(s.own[:, -1]), s.read(s.roll(s.own))
def gap(S1, S2): return np.median(np.linalg.norm(S1[:, 2:4] - S2[:, 2:4], axis=1)), np.degrees(np.median(np.abs((S1[:, 4] - S2[:, 4] + np.pi) % (2 * np.pi) - np.pi)))
def ctx(a, b, seed):
    fw, bw = Split(a, b, seed, 0), Split(b, a, seed, 1); n = min(3000, len(fw.pa), len(fw.pb)); r = np.random.default_rng(seed)   # shuffle, equal sizes
    i, j = r.permutation(len(fw.pa))[:n], r.permutation(len(fw.pb))[:n]; fw.pa, fw.sa, fw.pb, fw.sb = fw.pa[i], fw.sa[i], fw.pb[j], fw.sb[j]; bw.pa, bw.pb = fw.pb, fw.pa
    mx, my = fw.pa.mean(0).astype(float), fw.pb.mean(0).astype(float); return fw, bw, mx, my, fw.pa - mx, fw.pb - my
def rep(C, nm, W, V, log):
    f, g = sc(*C[:4], W, V); log[nm] = [float(v) for v in (f["facts"], f["future"], g["facts"], g["future"])]; print(f"{nm:42s} {fm(f, g)}", flush=True)
def nb(C, nm, W0, log):
    W, V, n = refit(C[4], C[5], W0, W0.T, 1e-3, 3); rep(C, nm + f" +nb({n})", W, V, log); i, j = mnn(C[4] @ W, C[5]); q = gap(C[0].sa[i], C[0].sb[j]); print(f"    guessed matches differ by {q[0]:.0f}px {q[1]:.0f}deg", flush=True); return W, V
if __name__ == "__main__":
    a, b, seed, what = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]; C = ctx(a, b, seed); fw, bw, mx, my, A, B = C; log = {}; out = f"../../results/e011/{a}_{b}_split{seed}_{what}"; os.makedirs("../../results/e011", exist_ok=True)
    print(f"### {a}->{b} split {seed} {what}: pools {len(A)}/{len(B)}, test windows {len(fw.H)}", flush=True); r = np.random.default_rng(seed).permutation(len(fw.X))
    if what == "ours":
        from translators import linear, orthogonal
        for nm, fn in (("linear", linear), ("rotation", orthogonal)):
            for n in ((64, 1024) if nm == "linear" else (1024,)): f, g = fw.score(fn(fw.X[r[:n]], fw.Y[r[:n]])), bw.score(fn(bw.X[r[:n]], bw.Y[r[:n]])); log[f"{nm} {n} true matches"] = [float(v) for v in (f["facts"], f["future"], g["facts"], g["future"])]; print(f"{nm} {n} true matches".ljust(42), fm(f, g), flush=True)
        u = lambda S: np.c_[S[:, :4], 100 * np.sin(S[:, 4]), 100 * np.cos(S[:, 4])]; k = torch.cdist(torch.tensor(u(fw.sa)), torch.tensor(u(fw.sb))).argmin(1).numpy(); print("closest possible partner differs by %.0fpx %.0fdeg" % gap(fw.sa, fw.sb[k]))
        from twoway import fit2; Ws = []
        for act in ("right",) + (("zero",) if "zero" in sys.argv else ()):
            for k in range(30, 33 if act == "right" else 31):
                F_, _, o = fit2(fw, bw, np.array([], int), k, act=act); W = F_(np.eye(192)) - F_(np.zeros((1, 192))); Ws.append(W); rep(C, f"{act} actions start {k}", W, W.T, log); nb(C, f"{act} actions start {k}", W, log); json.dump(log, open(out + ".json", "w")); np.savez(out + ".npz", W=np.array(Ws), mx=mx, my=my)
        M = np.mean(Ws[:3], 0); rep(C, "average of 3", M, M.T, log); nb(C, "average of 3", M, log)
    else:
        from ngma import ngma; L = []
        for ef in (3e-4, 2e-4):
            for k in range(3): R, s_, q, _ = ngma(fw.pa.astype(float), fw.pb.astype(float), k, n=min(2500, len(A)), ef=ef); L.append((s_, R)); rep(C, f"NGMA eps {ef} k={k} own score {s_:.3f}", R, R.T, log)
        R = max(L, key=lambda x: x[0])[1]; rep(C, "NGMA best by own score", R, R.T, log); nb(C, "NGMA best by own score", R, log)
    json.dump(log, open(out + ".json", "w")); print("END")
