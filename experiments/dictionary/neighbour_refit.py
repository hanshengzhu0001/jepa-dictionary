"""E010 final step: guessed matches. Start from a zero-match map; take frames that are each other's nearest neighbour after
translation (unmatched pools only, no labels, no true matches); refit an unconstrained ridge map per direction; repeat.
'dev' tunes ridge strength/rounds on ours<->released old windows; 'fresh' runs the frozen choice on all pairs."""
import sys; from final_avg_base import *
from ngma import mnn
def rid(X, Y, l): return np.linalg.solve(X.T @ X + l * np.trace(X.T @ X) / 192 * np.eye(192), X.T @ Y)
def refit(Xa, Xb, W, V, l=1e-2, rounds=1):
    """Centred pools. Neighbours are searched after averaging both directions' distances is NOT done: forward map only, mutual test."""
    for _ in range(rounds): i, j = mnn(Xa @ W, Xb); W, V = rid(Xa[i], Xb[j], l), rid(Xb[j], Xa[i], l)
    return W, V, len(i)
class Fresh(Pair):
    def __init__(s, x, y):
        super().__init__(x, y, "dev"); s.H, s.own = N[f"{x}_fresh"][:, :HIST].astype(float), N[f"{y}_fresh"][:, :HIST].astype(float); s.blocks = t(N["blocks_fresh"]); Yt = Yof(N["state_fresh"])
        s.now, s.fut = Yt[:, 2], Yt[:, -1]; s.mv = np.linalg.norm((s.fut - s.now)[:, 2:4], axis=1) > 5; s.o, s.fo = s.read(s.own[:, -1]), s.read(s.roll(s.own))
def setup(a, b, cls): fw, bw = cls(a, b), cls(b, a); mx, my = fw.pa.mean(0).astype(float), fw.pb.mean(0).astype(float); return fw, bw, mx, my, fw.pa - mx, fw.pb - my
def sc(fw, bw, mx, my, W, V): f, g = fw.score(lambda z: (z - mx) @ W + my), bw.score(lambda z: (z - my) @ V + mx); return f, g
fm = lambda f, g: f"{f['facts']:.0f}/{f['future']:.0f}  back {g['facts']:.0f}/{g['future']:.0f}"
if __name__ == "__main__" and sys.argv[1] == "dev":
    S_ = setup("ours", "released", lambda x, y: Pair(x, y, "dev")); z = np.load("../../results/e009/maps_twoway.npz"); Ws = [z[f"f{k}W"] for k in range(10, 15)]
    for nm, W0 in (("average of 5", np.mean(Ws, 0)), ("single start", Ws[0])):
        print(nm, "before", fm(*sc(*S_[:4], W0, W0.T)))
        for l in (1e-1, 1e-2, 1e-3, 1e-4):
            for r in (1, 3, 10): W, V, n = refit(S_[4], S_[5], W0, W0.T, l, r); print(f"{nm} ridge {l} rounds {r} guessed matches {n}: {fm(*sc(*S_[:4], W, V))}", flush=True)
