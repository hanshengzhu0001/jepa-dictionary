"""Synthetic test of innovation N2: anchor-free alignment from dynamics.

Two "world models" observe the same linear-Gaussian system in latent coords
related by an unknown orthogonal Q (z2 = Q z1). They never see paired states.
Each fits its own (A_i, B_i) from its own unpaired (z, a, z') data.
Realization theory: if (A, B) is controllable, the controllability matrices
C_i = [B_i, A_i B_i, ..., A_i^{d-1} B_i] satisfy C2 = Q C1, so Q = C2 C1^+.
Prediction: error is near 0 on the controllable subspace and large on an
uncontrollable (action-independent "distractor") subspace, where anchors are needed.

Run: python experiments/synthetic/controllability_alignment.py
"""
import numpy as np

def rand_orth(d, rng):
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    return q * np.sign(np.diag(r))

def make_system(d_ctrl, d_unc, m, rng):
    d = d_ctrl + d_unc
    A = np.zeros((d, d))
    A[:d_ctrl, :d_ctrl] = rand_orth(d_ctrl, rng) * 0.95
    if d_unc:
        A[d_ctrl:, d_ctrl:] = rand_orth(d_unc, rng) * 0.9   # driven by noise only
    B = np.zeros((d, m)); B[:d_ctrl] = rng.standard_normal((d_ctrl, m))
    return A, B

def rollout(A, B, n, rng, noise):
    d, m = B.shape
    Z = np.zeros((n + 1, d)); a = rng.standard_normal((n, m))
    Z[0] = rng.standard_normal(d)
    for t in range(n):
        Z[t + 1] = A @ Z[t] + B @ a[t] + noise * rng.standard_normal(d)
    return Z[:-1], a, Z[1:]

def fit_AB(Z, a, Zn):
    X = np.hstack([Z, a]); W, *_ = np.linalg.lstsq(X, Zn, rcond=None)
    d = Z.shape[1]; return W[:d].T, W[d:].T

def ctrb(A, B):
    d = A.shape[0]; cols, M = [], B
    for _ in range(d):
        cols.append(M); M = A @ M
    return np.hstack(cols)

def polar(M):
    u, _, vt = np.linalg.svd(M); return u @ vt

def subspace_err(Qhat, Q, idx):
    return np.linalg.norm((Qhat - Q)[:, idx]) / np.linalg.norm(Q[:, idx])

def trial(d_ctrl, d_unc, m, n, noise, k_anchor, rng):
    A1, B1 = make_system(d_ctrl, d_unc, m, rng)
    d = d_ctrl + d_unc; Q = rand_orth(d, rng)
    A2, B2 = Q @ A1 @ Q.T, Q @ B1
    # independent, unpaired data for each model
    Ah1, Bh1 = fit_AB(*rollout(A1, B1, n, rng, noise))
    Ah2, Bh2 = fit_AB(*rollout(A2, B2, n, rng, noise))
    C1, C2 = ctrb(Ah1, Bh1), ctrb(Ah2, Bh2)
    Q_dyn = polar(C2 @ np.linalg.pinv(C1, rcond=1e-3))
    # paired-anchor Procrustes baseline with k anchors
    Z1 = rng.standard_normal((k_anchor, d)); Z2 = Z1 @ Q.T + noise * rng.standard_normal((k_anchor, d))
    Q_anc = polar(Z2.T @ Z1)
    ic, iu = np.arange(d_ctrl), np.arange(d_ctrl, d)
    r = dict(dyn_ctrl=subspace_err(Q_dyn, Q, ic), anc_ctrl=subspace_err(Q_anc, Q, ic))
    if d_unc:
        r.update(dyn_unc=subspace_err(Q_dyn, Q, iu), anc_unc=subspace_err(Q_anc, Q, iu))
    return r

def main():
    rng = np.random.default_rng(0)
    print("rel. error of recovered Q (0 = perfect, ~1.4 = random); mean over 20 trials")
    for d_ctrl, d_unc, m in [(16, 0, 2), (16, 8, 2), (32, 0, 2)]:
        for n in [2000, 20000]:
            for k in [8, 64]:
                rs = [trial(d_ctrl, d_unc, m, n, 0.05, k, rng) for _ in range(20)]
                avg = {key: np.mean([r[key] for r in rs]) for key in rs[0]}
                print(f"d_ctrl={d_ctrl:2d} d_unc={d_unc} m={m} n={n:5d} anchors={k:2d} | "
                      + "  ".join(f"{kk}={v:.3f}" for kk, v in avg.items()))

if __name__ == "__main__":
    main()
