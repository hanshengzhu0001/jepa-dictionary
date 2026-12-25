"""HGA at 3000 points a side: known answer (different points), then the real pair with different frames. Best of restarts by its own objective."""
from hga2 import *
Z = D["released_probe"].astype(float); Z = Z - Z.mean(0); Q = np.linalg.qr(np.random.default_rng(0).standard_normal((192, 192)))[0]
def best(A, B, nr):
    o = [hga2(A, B, k, lr=lr) + (lr, k) for k in range(nr) for lr in (.1, .01)]; return max(o, key=lambda x: x[1])
s0 = time.time(); R, o, lr, k = best(Z[:3000], Z[3000:] @ Q, 4); print(f"KNOWN ANSWER different points n=3000: best of 8 objective {o:.2f}, R2 {1-((Z@R-Z@Q)**2).sum()/(Z**2).sum():.2f} {time.time()-s0:.0f}s", flush=True)
sys.argv = ["x", "ours", "released", "0", "0"]
from final_avg import *
fw, bw = Fresh(a, b), Fresh(b, a)
Pm = np.random.default_rng(1).permutation(2048)
for nm, Xa, Xb in (("same frames, shuffled", fw.X, fw.Y[Pm]), ("different frames", fw.pa.astype(float), fw.pb.astype(float))):
    s0 = time.time(); mx, my = Xa.mean(0), Xb.mean(0); R, o, lr, k = best(Xa - mx, Xb - my, 4); f, g = fw.score(lambda z: (z - mx) @ R + my), bw.score(lambda z: (z - my) @ R.T + mx)
    print(f"FRESH TEST {nm}: best of 8 objective {o:.2f}: {a}->{b} {f['facts']:.0f}/{f['future']:.0f} back {g['facts']:.0f}/{g['future']:.0f} {time.time()-s0:.0f}s", flush=True)
from ngma import ngma
R, sc, q, _ = ngma(fw.X, fw.Y[Pm], 0, n=2048); mx, my = fw.X.mean(0), fw.Y.mean(0); f, g = fw.score(lambda z: (z - mx) @ R + my), bw.score(lambda z: (z - my) @ R.T + mx)
print(f"FRESH TEST NGMA same frames, shuffled: {a}->{b} {f['facts']:.0f}/{f['future']:.0f} back {g['facts']:.0f}/{g['future']:.0f}\nEND", flush=True)
