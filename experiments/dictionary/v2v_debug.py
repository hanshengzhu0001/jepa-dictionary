"""Why did the vec2vec known-answer test fail? CPU only.
part 1 (ident): can ANY distribution-matching method tell the true rotation from a wrong one? energy distance between A@Q and A@R.
part 2 (synth N): vec2vec on a clearly lopsided synthetic set (mixture of 64 stretched clusters) under a secret rotation; it should learn there if the code is right."""
import os, sys; os.environ.setdefault("CUDA_VISIBLE_DEVICES", ""); MY = sys.argv[1:]; sys.argv = [sys.argv[0]]; from vec2vec import *
import numpy as np, torch
def edist(X, Y, n=4000, r=0):
    g = np.random.default_rng(r); X = torch.tensor(X[g.choice(len(X), n, 0)]).float(); Y = torch.tensor(Y[g.choice(len(Y), n, 0)]).float(); d = lambda a, b: torch.cdist(a, b).mean().item(); return 2 * d(X, Y) - d(X, X) - d(Y, Y)
Q = np.linalg.qr(np.random.default_rng(1).standard_normal((192, 192)))[0]
if MY[0] == "ident":
    A = lat("ours")[np.random.default_rng(0).permutation(len(MF))[:40000]].astype(float); A -= A.mean(0); ev = np.linalg.eigvalsh(np.cov(A.T))[::-1]
    print(f"latent spectrum: largest/smallest variance {ev[0] / ev[-1]:.1f}; top 10 directions hold {100 * ev[:10].sum() / ev.sum():.0f}%; kurtosis of whitened coordinates {np.mean(((A - A.mean(0)) / A.std(0)) ** 4):.2f} (Gaussian 3)")
    for nm, X in (("LeWM latent", A), ("same, on unit sphere", A / np.linalg.norm(A, axis=1, keepdims=True))):
        T = X @ Q; same = np.mean([edist(T[:20000], T[20000:], r=k) for k in range(3)]); wrong = [edist(T, X @ np.linalg.qr(np.random.default_rng(10 + k).standard_normal((192, 192)))[0], r=k) for k in range(3)]
        near_ = [edist(T, X @ (Q @ __import__("scipy").linalg.expm(e * (lambda S: S - S.T)(np.random.default_rng(20 + k).standard_normal((192, 192)) / 20))), r=k) for k, e in enumerate((.1, .3, 1.))]
        print(f"{nm}: energy distance true vs true (noise) {same:.4f}; true vs random rotation {np.mean(wrong):.4f}; true vs slightly turned (small, mid, large) {', '.join(f'{v:.4f}' for v in near_)}", flush=True)
elif MY[0] == "synth":
    g = np.random.default_rng(0); C = g.standard_normal((64, 192)) * 3; S = [np.diag(np.exp(g.uniform(-2, 1, 192))) @ np.linalg.qr(g.standard_normal((192, 192)))[0] for _ in range(64)]
    k = g.integers(0, 64, 40000); A = C[k] + np.einsum("nd,nde->ne", g.standard_normal((40000, 192)), np.stack(S)[k]) * .5; A -= A.mean(0); B = (A @ Q)[g.permutation(40000)]; te = A[:2000]
    print("synthetic: true vs random rotation", f"{edist(A @ Q, A @ np.linalg.qr(g.standard_normal((192, 192)))[0]):.3f}", "noise", f"{edist((A @ Q)[:20000], (A @ Q)[20000:]):.3f}", flush=True)
    def show(m): P = m.apply(te, 0); print(f"R2 {1 - ((P - te @ Q) ** 2).sum() / (te ** 2).sum():.3f}  top-1 {(near(P, te @ Q) == np.arange(2000)).mean():.3f}", flush=True)
    train(A, B, 0, int(MY[1]), show, 1000)
if MY[0] == "paired":   # plumbing check: same networks, trained with true pairs (no GAN); must learn if the code is right
    A = lat("ours")[np.random.default_rng(0).permutation(len(MF))[:40000]].astype(float); A -= A.mean(0); te = A[:2000]; m = V2V(0); a, b = t(A[2000:]), t(A[2000:] @ Q); op = torch.optim.Adam([p for n in m.nets() for p in n.parameters()], 1e-4)
    for k in range(1, int(MY[1]) + 1):
        for n in m.nets(): n.train()
        j = torch.randint(0, len(a), (256,)); l = cosl(m.tr(unit(a[j]), 0), unit(b[j])); op.zero_grad(); l.backward(); op.step()
        if k % 250 == 0: P = m.apply(te, 0); print(f"paired step {k} loss {l.item():.3f}  R2 {1 - ((P - te @ Q) ** 2).sum() / (te ** 2).sum():.3f}  top-1 {(near(P, te @ Q) == np.arange(2000)).mean():.3f}", flush=True)
