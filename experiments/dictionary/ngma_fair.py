"""NGMA given the same advantages as ours, zero matches, different frames. Every choice label-free (its own mutual-neighbour rate).
1 lower final entropies; 2 average of the 5 best runs (as ours averages 5); 3 unconstrained linear refit on its mutual neighbours.
Arguments: modelA modelB half(dev|fresh). Saves the maps."""
from ngma import *
half = sys.argv[3]; sys.argv = ["x", sys.argv[1], sys.argv[2], "0", "0"]
from final_avg import *
P_ = Fresh if half == "fresh" else (lambda x, y: Pair(x, y, "dev"))
fw, bw = P_(a, b), P_(b, a); Xa, Xb = fw.pa.astype(float), fw.pb.astype(float); mx, my = Xa.mean(0), Xb.mean(0); A, B = Xa - mx, Xb - my; L = []
def show(nm, W, V, sc=0):
    f, g = fw.score(lambda z: (z - mx) @ W + my), bw.score(lambda z: (z - my) @ V + mx); print(f"{half} {nm} rate {sc:.3f} {a}->{b} {f['facts']:.0f}/{f['future']:.0f} back {g['facts']:.0f}/{g['future']:.0f}", flush=True)
for ef in (5e-4, 3e-4, 2e-4):
    for k in range(4):
        R, sc, q, _ = ngma(Xa, Xb, k, n=2500, ef=ef); L.append((sc, ef, k, R)); show(f"eps {ef} k={k}", R, R.T, sc)
L.sort(key=lambda x: -x[0]); T5 = [x[3] for x in L[:5]]; show("BEST BY OWN SCORE", L[0][3], L[0][3].T, L[0][0]); W = np.mean(T5, 0); show("average of 5 best", W, W.T)
R = L[0][3]
def rid(X, Y, l=1e-2): return np.linalg.solve(X.T @ X + l * np.trace(X.T @ X) / 192 * np.eye(192), X.T @ Y)
for q in range(3): i, j = mnn(A @ R, B); R = proc(A[i], B[j])
show("more neighbour rounds", R, R.T, len(i) / 3000); show("linear refit on neighbours", rid(A[i], B[j]), rid(B[j], A[i]))
np.savez(f"ngma_{a}_{b}.npz", W=np.array([x[3] for x in L]), rate=[x[0] for x in L], mx=mx, my=my); print("END")
