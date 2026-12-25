"""E015 frozen test. See docs/experiments/E015. Usage: dense_final.py a:b:split:startsdir ... ('new' = fit the 3 starts here; 'zero' = also a zero-actions control)"""
import sys; args = sys.argv[1:]; from dense_dev import *; from twoway import fit2
src = open("twinfree_final.py").read(); exec(src[src.index("def second"):src.index("res = {}")])     # same second reader as E011/E012
OUT = os.environ.get("DENSE_OUT", "../../results/e015"); os.makedirs(OUT, exist_ok=True)
def final(C, a, b, s, M, nm, log, save=None):
    fw, bw, mx, my = C[:4]; A, B, sa, sb = dense(a, b, s, 45000); rep(C, f"{nm} start (average)", M, M.T, log); W, V, i, j = pullrefit(A - mx, B - my, M, M.T, 0, 3); q = gap(sa[i], sb[j])
    rep(C, f"{nm} FINAL ({len(i)} pairs {q[0]:.0f}px {q[1]:.0f}deg)", W, V, log); z = (second(fw, lambda q: (q - mx) @ W + my), second(bw, lambda q: (q - my) @ V + mx)); log[f"{nm} second"] = [float(v) for v in z]; print(f"    second reader Facts {z[0]:.0f} back {z[1]:.0f}", flush=True)
    if save: np.savez(save, W=W, V=V, mx=mx, my=my)
for k in args:
    a, b, s, d = k.split(":")[:4]; s = int(s); C = ctx(a, b, s); log = {}; print(f"### {a}->{b} split {s} ({d})", flush=True)
    def starts(act, ks):
        Ws = []
        for q in ks: F_, _, _ = fit2(C[0], C[1], np.array([], int), q, act=act); Ws.append(F_(np.eye(192)) - F_(np.zeros((1, 192)))); print("  start", act, q, time.strftime("%H:%M"), flush=True)
        return np.array(Ws)
    Ws = starts("right", (30, 31, 32)) if d == "new" else np.load(f"../../results/{d}/{a}_{b}_split{s}_ours.npz")["W"][:3]
    if d == "new": np.savez(f"{OUT}/{a}_{b}_split{s}_ours.npz", W=Ws)
    final(C, a, b, s, Ws.mean(0), "ZERO-MATCH", log, f"{OUT}/final_{a}_{b}_split{s}.npz")
    if k.endswith(":zero"): final(C, a, b, s, starts("zero", (30, 31, 32)).mean(0), "ZERO ACTIONS", log)
    from translators import linear; r = np.random.default_rng(s).permutation(len(C[0].X))[:1024]; f, g = C[0].score(linear(C[0].X[r], C[0].Y[r])), C[1].score(linear(C[1].X[r], C[1].Y[r])); log["linear1024"] = [float(v) for v in (f["facts"], f["future"], g["facts"], g["future"])]; print("1024 true matches".ljust(42), fm(f, g), flush=True)
    json.dump(log, open(f"{OUT}/{a}_{b}_split{s}.json", "w"))
print("E015 DONE")
