"""E010 fresh test. FROZEN before the fresh windows were opened (2026-12-19): E009 two-way recipe, zero matched frames,
average the matrices of 5 independent starts (20-24, replicate 25-29), then refine_avg.refine mode "free"
(separate maps per direction, 800 steps). Both stages reported. Nothing selected on the fresh windows.
Usage: final_avg.py <modelA> <modelB> <first start> <n starts> [zero]   -> results/e010/<A>_<B>_<act>.npz/json"""
from twoway import *
from refine_avg import refine
import action_dictionary as ad
N = np.load(f"{W_}/latents_e010.npz")
for k in N.files:
    if k.startswith("ours2"): D[k] = N[k]
a, b, k0, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); act = "zero" if "zero" in sys.argv else "right"
class Fresh(Pair):
    def __init__(s, x, y):
        super().__init__(x, y, "dev"); s.H, s.own = N[f"{x}_fresh"][:, :HIST].astype(float), N[f"{y}_fresh"][:, :HIST].astype(float); s.blocks = t(N["blocks_fresh"]); Yt = Yof(N["state_fresh"])
        s.now, s.fut = Yt[:, 2], Yt[:, -1]; s.mv = np.linalg.norm((s.fut - s.now)[:, 2:4], axis=1) > 5; s.o, s.fo = s.read(s.own[:, -1]), s.read(s.roll(s.own))
if __name__ == "__main__":
    fw, bw = Fresh(a, b), Fresh(b, a); mx, my = fw.pa.mean(0).astype(float), fw.pb.mean(0).astype(float)
    rec, W = [], []; out = f"../../results/e010/{a}_{b}_{act}_{k0}"
    def show(nm, w, v=None):
        v = w.T if v is None else v
        f, g = fw.score(lambda Q: (Q - mx) @ w + my), bw.score(lambda Q: (Q - my) @ v + mx); rec.append((nm, f, g)); G_ = lambda s: f"{s['facts']:.0f}/{s['future']:.0f} [facts " + " ".join(f"{x:.0f}" for x, _ in s['groups'].values()) + "; future " + " ".join(f"{x:.0f}" for _, x in s['groups'].values()) + "]"
        print(f"{nm:10s} {a}->{b} {G_(f)}   {b}->{a} {G_(g)}", flush=True); json.dump(rec, open(out + ".json", "w"))
    for k in range(k0, k0 + n):
        F_, _, o = fit2(fw, bw, np.array([], int), k, act=act); W.append(F_(np.eye(192)) - F_(np.zeros((1, 192)))); show(f"start {k}", W[-1]); np.savez(out + ".npz", W=np.array(W), mx=mx, my=my)
        if len(W) % 5 == 0:
            w5 = np.mean(W[-5:], 0); show(f"average {k-4}-{k}", w5)
            if act == "right": _, _, w, v = refine(fw, bw, w5, seed=k); show(f"refined {k-4}-{k}", w, v); np.savez(out + f"_refined{k}.npz", W=w, V=v, mx=mx, my=my)
    if len(W) >= 10: show("average all", np.mean(W, 0))
    from translators import linear, orthogonal
    if act == "right":
        for p in (fw, bw):
            for nm, q in (("linear 64", linear(p.X[:64], p.Y[:64])), ("linear 1024", linear(p.X[:1024], p.Y[:1024])), ("rotation 1024", orthogonal(p.X[:1024], p.Y[:1024]))):
                s = p.score(q); rec.append((f"{nm} {p.snd}->{p.rcv}", s, None)); print(f"{nm} {p.snd}->{p.rcv}: {s['facts']:.0f}/{s['future']:.0f}")
        json.dump(rec, open(out + ".json", "w"))
    print("END")
