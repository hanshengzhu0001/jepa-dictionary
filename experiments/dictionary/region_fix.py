"""E017: repair a dictionary in a new region WITHOUT matches there.
Old side of the table: 1024 true matches. New side: only unmatched frames (sender's and receiver's from different demonstrations) and actions.
Methods: frozen | neighbours only | old matches + actions (right / zero), then neighbours | from scratch on the new side (no old matches) | 256 true new-side matches (reference).
Usage: region_fix.py a:b:split:axis(x|y):newside(low|high) ... [starts=3] [only=frozen,neigh,right,zero,scratch,ref] [out=dir]"""
import sys; args = [q for q in sys.argv[1:] if ":" in q]; kv = dict(q.split("=") for q in sys.argv[1:] if "=" in q); from dense_dev import *; from twoway import fit2; from translators import linear
NS, OUT = int(kv.get("starts", 3)), kv.get("out", "../../results/e017"); ONLY = kv.get("only", "frozen,neigh,right,zero,scratch,ref").split(","); os.makedirs(OUT, exist_ok=True); rid_ = float(kv.get("ridge", 1e-3)); STEPS = int(kv.get("steps", 1500))
def aff(P, Q): mp, mq = P.mean(0), Q.mean(0); P, Q = P - mp, Q - mq; W = np.linalg.solve(P.T @ P + rid_ * np.trace(P.T @ P) / 192 * np.eye(192), P.T @ Q); return lambda z: (z - mp) @ W + mq
def region(p, ax, c, low):
    if not hasattr(p, "full"): p.full = dict(H=p.H, own=p.own, blocks=p.blocks, now=p.now, fut=p.fut, mv=p.mv, o=p.o, fo=p.fo)
    w = p.full["now"][:, ax] < c - 20 if low else p.full["now"][:, ax] > c + 20
    for k, v in p.full.items(): setattr(p, k, v[torch.as_tensor(w)] if k == "blocks" else v[w])
def neigh(T, V, A, B, sa, sb, old=None, rounds=3):
    for _ in range(rounds):
        i, j = mutual(T(A), B); P, Q = A[i], B[j]
        if old: P, Q = np.r_[P, old[0]], np.r_[Q, old[1]]
        T, V = aff(P, Q), aff(Q, P)
    return T, V, "%d pairs %.0fpx %.0fdeg" % ((len(i),) + gap(sa[i], sb[j]))
avg = lambda fs: (lambda z: np.mean([f(z) for f in fs], 0))
for key in args:
    a, b, s, axn, side = key.split(":"); s, ax, low = int(s), {"x": 2, "y": 3}[axn], side == "low"; fw, bw = ctx(a, b, s)[:2]; S = ST[fw.tr]; c = np.median(S[:, ax]); assert (fw.tr == bw.tr).all()
    isnew = lambda q: q[:, ax] < c - 20 if low else q[:, ax] > c + 20; isold = lambda q: q[:, ax] > c + 20 if low else q[:, ax] < c - 20
    A, B, sa, sb = dense(a, b, s, 45000); ia, ib = isnew(sa), isnew(sb); A, sa, B, sb = A[ia], sa[ia], B[ib], sb[ib]; g = np.random.default_rng(70)
    io, iN = g.permutation(np.nonzero(isold(S))[0])[:1024], g.permutation(np.nonzero(isnew(S))[0])[:256]; old = (fw.X[io], fw.Y[io]); fw.pa, fw.pb = A, B; log = {}
    print(f"### {key}: {len(A)}/{len(B)} unmatched new-side frames", flush=True)
    def show(nm, T, V, x=""):
        v = []
        for lw in (low, not low):
            for p, f in ((fw, T), (bw, V)): region(p, ax, c, lw); q = p.score(f); v += [q["facts"], q["future"]]
        log[nm] = [float(z) for z in v]; print(f"{nm:34s} NEW side {v[0]:.0f}/{v[1]:.0f} back {v[2]:.0f}/{v[3]:.0f} | old side {v[4]:.0f}/{v[5]:.0f} back {v[6]:.0f}/{v[7]:.0f}  {x} {time.strftime('%H:%M')}", flush=True); json.dump(log, open(f"{OUT}/{key.replace(':', '_')}.json", "w"))
    T0, V0 = linear(*old), linear(old[1], old[0])
    if "frozen" in ONLY: show("frozen old dictionary", T0, V0)
    if "ref" in ONLY: k = np.r_[io, iN]; show("ref: +256 true new matches", linear(fw.X[k], fw.Y[k]), linear(fw.Y[k], fw.X[k]))
    if "neigh" in ONLY: show("neighbours only, no actions", *neigh(T0, V0, A, B, sa, sb, old))
    if "rand" in ONLY:
        Q0 = np.linalg.qr(np.random.default_rng(5).standard_normal((192, 192)))[0]; ma, mb = A.mean(0), B.mean(0); show("control: random start + neighbours", *neigh(lambda z: (z - ma) @ Q0 + mb, lambda z: (z - mb) @ Q0.T + ma, A, B, sa, sb))
    for act, idx, nm in (("right", io, "old matches + actions"), ("zero", io, "old matches + ZERO actions"), ("right", np.array([], int), "actions from scratch")):
        if {"old matches + actions": "right", "old matches + ZERO actions": "zero", "actions from scratch": "scratch"}[nm] not in ONLY: continue
        r = [fit2(fw, bw, idx, q, act=act, steps=STEPS)[:2] for q in range(30, 30 + NS)]; T, V = avg([q[0] for q in r]), avg([q[1] for q in r]); show(nm + " (start)", T, V); show(nm + " + neighbours", *neigh(T, V, A, B, sa, sb, old if len(idx) else None))
print("REGION DONE")
