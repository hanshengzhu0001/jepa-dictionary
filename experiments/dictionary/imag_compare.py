"""E033 change B: paired reading of 2-step against 1-step training, from the per-piece errors many_imag.py saved.
imag_compare.py A_items.npz B_items.npz     (same sender -> receiver, same test windows; A = 2-step, B = 1-step control)
'rival' = the RECEIVER's own forecast from its own pictures and the plan, 'old' = translated message, dictionary fitted on real moments.
Prints A - B for each, and inside A the message minus the receiver's own forecast ('not worse' = whole interval above -.05)."""
import sys, numpy as np
A, B = (np.load(p) for p in sys.argv[1:3])
def boot(sc, f):
    U = np.unique(sc); at = [np.nonzero(sc == x)[0] for x in U]; r = np.random.default_rng(0); d = [f(np.concatenate([at[k] for k in r.integers(0, len(U), len(U))])) for _ in range(2000)]
    return f(np.arange(len(sc))), *np.quantile(d, [.025, .975])
for n in ("main", "held"):
    sc = A[f"{n}|scene"]; assert np.array_equal(sc, B[f"{n}|scene"]), "different pieces"; assert np.allclose(A[f"{n}|nothing_moves"], B[f"{n}|nothing_moves"], rtol=.02), "different reference"
    sk = lambda Z, c, j: 1 - Z[f"{n}|{c}"][j].sum() / Z[f"{n}|nothing_moves"][j].sum()
    for c in ("rival", "old", "new"): print(f"{n} {c}: A {sk(A, c, slice(None)):.3f} B {sk(B, c, slice(None)):.3f} | A-B %+.3f (%+.3f, %+.3f)" % boot(sc, lambda j: sk(A, c, j) - sk(B, c, j)))
    for c in ("old", "new"): print(f"{n} inside A, {c} minus rival: %+.3f (%+.3f, %+.3f)" % boot(sc, lambda j: sk(A, c, j) - sk(A, "rival", j)))
