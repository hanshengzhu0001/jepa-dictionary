"""NGMA, its best chance: 3000 points a side; two draws; plus the easier 'same frames, order unknown' regime."""
from ngma import *
Z = D["released_probe"].astype(float); Z = Z - Z.mean(0); Q = np.linalg.qr(np.random.default_rng(0).standard_normal((192, 192)))[0]; H = Z[3000:]
fw, bw = Pair("ours", "released", "dev"), Pair("released", "ours", "dev")
def show(nm, Xa, Xb, k, n):
    s0 = time.time(); mx, my = Xa.mean(0), Xb.mean(0); R, sc, q, _ = ngma(Xa, Xb, k, n=n); a, b = fw.score(lambda z: (z - mx) @ R + my), bw.score(lambda z: (z - my) @ R.T + mx)
    print(f"REAL PAIR {nm} n={n} k={k}: ours->rel {a['facts']:.0f}/{a['future']:.0f} rel->ours {b['facts']:.0f}/{b['future']:.0f} mutual-neighbour rate {sc:.3f} {time.time()-s0:.0f}s", flush=True)
if "shared" in sys.argv:
    for k in range(3): show("same frames, shuffled", fw.X, fw.Y, k, 2048)
s0 = time.time(); R, sc, q, _ = ngma(Z[:3000], Z[3000:] @ Q, 0, n=3000); print(f"KNOWN ANSWER different points n=3000: R2 {1-((H@R-H@Q)**2).sum()/(H**2).sum():.2f} rate {sc:.3f} {time.time()-s0:.0f}s", flush=True)
for k in range(2): show("different frames (our setting)", fw.pa.astype(float), fw.pb.astype(float), k, 3000)
print("END")
