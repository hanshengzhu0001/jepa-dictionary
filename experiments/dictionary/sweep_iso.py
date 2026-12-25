from diagnose import *
big = {d: linear(p.X, p.Y) for d, p in P.items()}
def go(d, n, k, label, **kw):
    f = fit(P[d], anchors(P[d], n, k), k, 1, 1, **kw); line(f"{d[0][:4]}->{d[1][:4]} n={n} k={k} {label}", P[d], f)
fw, bw = list(P)
for d in (fw, bw):
    for iso in (0.03, 0.3):
        go(d, 4, 0, f"iso {iso}", steps=1500, iso=iso)
go(bw, 4, 0, "iso .3 lr 1e-3", steps=1500, iso=.3, lr=1e-3)
go(bw, 64, 0, "iso .3", steps=1500, iso=.3)
W = big[fw](np.eye(192)) - big[fw](np.zeros((1, 192)))
go(fw, 0, 0, "iso .3 from reference, lr 3e-4", steps=600, iso=.3, lr=3e-4, W_init=W)
for k in range(2): go(fw, 0, k, "iso .3 random orthogonal start", steps=1500, iso=.3, W_init=np.linalg.qr(np.random.default_rng(k).standard_normal((192, 192)))[0])
print("END")
