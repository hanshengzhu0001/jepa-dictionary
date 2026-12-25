"""Cross-model alignment metrics. X, Y: (n, d) embeddings of the SAME n observations."""
import numpy as np

def _center(X):
    return X - X.mean(0, keepdims=True)

def linear_cka(X, Y):
    X, Y = _center(X), _center(Y)
    hsic = np.linalg.norm(X.T @ Y) ** 2
    return hsic / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y))

def mutual_knn(X, Y, k=10):
    """Mean fraction of shared k-nearest neighbours (Huh et al., Platonic Rep. Hypothesis)."""
    def knn(Z):
        Z = Z / np.linalg.norm(Z, axis=1, keepdims=True)
        S = Z @ Z.T; np.fill_diagonal(S, -np.inf)
        return np.argsort(-S, axis=1)[:, :k]
    a, b = knn(X), knn(Y)
    return np.mean([len(set(a[i]) & set(b[i])) / k for i in range(len(X))])

def fit_map(Xa, Ya, kind="orthogonal", ridge=1e-3):
    """Map from X-space to Y-space fitted on anchors. Returns (W, mx, my)."""
    mx, my = Xa.mean(0), Ya.mean(0)
    Xc, Yc = Xa - mx, Ya - my
    if kind == "orthogonal":                      # Procrustes, with isotropic scale
        # semi-orthogonal when dims differ (d_x != d_y)
        u, s, vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
        W = u @ vt * (s.sum() / (Xc ** 2).sum())
    elif kind == "affine":
        d = Xc.shape[1]
        W = np.linalg.solve(Xc.T @ Xc + ridge * len(Xc) * np.eye(d), Xc.T @ Yc)
    else:
        raise ValueError(kind)
    return W, mx, my

def heldout_r2(X, Y, n_anchor, kind="orthogonal", seed=0):
    """R^2 of predicting Y from X on held-out points, map fitted on n_anchor random anchors."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X)); a, h = idx[:n_anchor], idx[n_anchor:]
    W, mx, my = fit_map(X[a], Y[a], kind)
    pred = (X[h] - mx) @ W + my
    return 1 - ((pred - Y[h]) ** 2).sum() / ((Y[h] - Y[h].mean(0)) ** 2).sum()

def anchor_curve(X, Y, anchors=(8, 16, 32, 64, 128, 256, 512, 1024), kinds=("orthogonal", "affine"), seeds=3):
    out = {}
    for kind in kinds:
        for n in anchors:
            if n >= len(X) - 10:
                continue
            out[(kind, n)] = float(np.mean([heldout_r2(X, Y, n, kind, s) for s in range(seeds)]))
    return out
