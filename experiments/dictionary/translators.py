"""Dictionaries: fit(Xa, Ya) on matched frames -> function mapping sender latents to receiver latents."""
import numpy as np, torch

def _ridge(X, Y, lam):                     # dual form, works for n < d
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    W = Xc.T @ np.linalg.solve(Xc @ Xc.T + lam * np.eye(len(X)), Yc)
    return lambda Q: (Q - mx) @ W + my

def linear(X, Y, seed=0):
    """Affine ridge; strength picked by k-fold CV on the anchors only (INTACT/SAPS-style map)."""
    n = len(X); folds = np.array_split(np.random.default_rng(seed).permutation(n), min(n, 5))
    scale = ((X - X.mean(0)) ** 2).sum(1).mean()
    def cv(lam):
        e = 0
        for h in folds:
            tr = np.setdiff1d(np.arange(n), h)
            e += ((_ridge(X[tr], Y[tr], lam)(X[h]) - Y[h]) ** 2).sum()
        return e
    lams = scale * 10.0 ** np.arange(-4, 4.1, 0.5)
    return _ridge(X, Y, min(lams, key=cv))

def orthogonal(X, Y, seed=0):
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    u, s, vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
    r = min(len(X) - 1, X.shape[1])        # directions the anchors never span are not guessed
    W = u[:, :r] @ vt[:r] * (s[:r].sum() / (Xc ** 2).sum())
    return lambda Q: (Q - mx) @ W + my

def _relative(X, Y, rcond):
    mx, my = X.mean(0), Y.mean(0)
    unit = lambda A: A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)
    Xu, Yu = unit(X - mx), unit(Y - my)
    P = np.linalg.pinv(Yu, rcond=rcond); ratio = np.linalg.norm(Y - my, axis=1).mean() / np.linalg.norm(X - mx, axis=1).mean()
    return lambda Q: (unit(Q - mx) @ Xu.T @ P.T) * np.linalg.norm(Q - mx, axis=1, keepdims=True) * ratio + my

def relative(X, Y, seed=0):
    """Relative representation (cosine to anchors) then inverse projection into receiver space.
    The pseudo-inverse cutoff is picked by CV on the anchors: untuned, it blows up near n = 192."""
    n = len(X); folds = np.array_split(np.random.default_rng(seed).permutation(n), min(n, 5))
    def cv(rc):
        e = 0
        for h in folds:
            tr = np.setdiff1d(np.arange(n), h); e += ((_relative(X[tr], Y[tr], rc)(X[h]) - Y[h]) ** 2).sum()
        return e
    return _relative(X, Y, min([0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9], key=cv))

def adapter(X, Y, seed=0, steps=1500):
    """Small trained network on top of the linear map; best step chosen on 20% of the anchors."""
    if len(X) < 16: return linear(X, Y, seed)
    torch.manual_seed(seed); n = len(X); p = np.random.default_rng(seed).permutation(n); k = max(3, n // 5)
    va, tr = p[:k], p[k:]; base = linear(X[tr], Y[tr], seed)
    t = lambda A: torch.tensor(np.asarray(A), dtype=torch.float32)
    mx, sx = X[tr].mean(0), X[tr].std() + 1e-8
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 256), torch.nn.GELU(), torch.nn.Linear(256, Y.shape[1]))
    torch.nn.init.zeros_(net[2].weight); torch.nn.init.zeros_(net[2].bias)
    f = lambda A: t((A - mx) / sx)
    xt, rt, xv, rv = f(X[tr]), t(Y[tr] - base(X[tr])), f(X[va]), t(Y[va] - base(X[va]))
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2); best = (float("inf"), None)
    for s in range(steps):
        b = torch.randint(len(xt), (min(128, len(xt)),))
        opt.zero_grad(); ((net(xt[b]) - rt[b]) ** 2).mean().backward(); opt.step()
        if s % 25 == 0:
            with torch.no_grad(): v = ((net(xv) - rv) ** 2).mean().item()
            if v < best[0]: best = (v, {a: c.clone() for a, c in net.state_dict().items()})
    net.load_state_dict(best[1])
    def g(Q):
        with torch.no_grad(): return base(Q) + net(f(Q)).numpy()
    return g

METHODS = {"linear": linear, "orthogonal": orthogonal, "relative": relative, "adapter": adapter}
