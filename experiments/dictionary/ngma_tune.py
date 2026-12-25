"""NGMA on different frames (zero matches), pair given: settings tried = final entropy x 3 draws of 2500; pick by its own label-free score.
Scores on the FRESH windows (final_avg.Fresh); selection never sees them."""
from ngma import *
sys.argv = ["x", sys.argv[1], sys.argv[2], "0", "0"]
from final_avg import *
fw, bw = Fresh(a, b), Fresh(b, a); Xa, Xb = fw.pa.astype(float), fw.pb.astype(float); mx, my = Xa.mean(0), Xb.mean(0); L = []
for ef in (1e-3, 3e-3, 1e-2, 3e-4):
    for k in range(3):
        R, sc, q, _ = ngma(Xa, Xb, k, n=2500, ef=ef); f, g = fw.score(lambda z: (z - mx) @ R + my), bw.score(lambda z: (z - my) @ R.T + mx); L.append((sc, f["facts"], f["future"], g["facts"], g["future"]))
        print(f"eps {ef} k={k} rate {sc:.3f} {a}->{b} {f['facts']:.0f}/{f['future']:.0f} back {g['facts']:.0f}/{g['future']:.0f}", flush=True)
print("CHOSEN by label-free score:", np.round(max(L), 3), "\nEND")
