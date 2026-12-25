"""E011 dev on split 0 ONLY: (1) neighbour refit pulled toward the starting map, (2) action-based refinement with separate directions, (3) both."""
from twinfree import *
from refine_avg import refine
C = ctx("ours", "released", 0); fw, bw, mx, my, A, B = C; Ws = np.load("../../results/e011/ours_released_split0_ours.npz")["W"]; M = np.mean(Ws[:3], 0); log = {}
def pull(W, V, l, rounds=3):
    W0, V0 = W, V
    for _ in range(rounds):
        i, j = mnn(A @ W, B); X, Y = A[i], B[j]; h = lambda P, Q, K0: np.linalg.solve(P.T @ P + l * len(P) * np.eye(192), P.T @ Q + l * len(P) * K0); W, V = h(X, Y, W0), h(Y, X, V0)
    return W, V
if __name__ == "__main__":
    rep(C, "average of 3", M, M.T, log)
    for l in (.03, .1, .3, 1, 3): rep(C, f"neighbours pulled to start {l}", *pull(M, M.T, l), log)
    _, _, w, v = refine(fw, bw, M, seed=0); rep(C, "refined (actions, separate directions)", w, v, log)
    for l in (.1, .3, 1): rep(C, f"refined + pulled neighbours {l}", *pull(w, v, l), log)
    w0, v0 = pull(M, M.T, .3); _, _, w, v = refine(fw, bw, w0, seed=0); rep(C, "pulled .3 then refined", w, v, log)
    _, _, w, v = refine(fw, bw, M, seed=0, K=4); rep(C, "refined K=4", w, v, log)
