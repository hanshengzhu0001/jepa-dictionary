"""E026 translation between two frozen-encoder world models. usage: fe_translate.py SENDER_DIR RECEIVER_DIR TAG
Writes translated test latents (fe_msg.windows() frames) into RECEIVER_DIR/xl_TAG/; then `FE_DIR=RECEIVER MSG_DIR=that python fe_msg.py eval` scores them with the
receiver's own FROZEN readers and predictor (Facts and Future), next to the receiver's own latent (ceiling).
Dictionaries map sender patch -> receiver patch at the same grid spot, fit on n matched D1 frames (each from a different scene; test_main scenes never used):
linear_nN_dS (ridge, lambda picked on held-out matched frames; the 'is it trivially easy?' baseline), mlp_nN (3x3 patch neighbourhood, nonlinear).
Controls: mean (constant message = floor), untranslated (sender latent as is), wrongpairs (linear fitted on shuffled frame pairs)."""
import os, sys, numpy as np, torch, torch.nn as L, h5py
S, R, TAG = sys.argv[1:4]; OUT = f"{R}/xl_{TAG}"; os.makedirs(OUT, exist_ok=True); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from fe_msg import windows
ms, mr = np.load(f"{S}/d1_meta.npz"), np.load(f"{R}/d1_meta.npz"); D1 = os.path.expanduser("~/jepa_data/datasets/e025v3/D1.h5")
assert np.array_equal(ms["idx"], mr["idx"]) and np.allclose(ms["amu"], mr["amu"]), "matched frames need the same source file (use a shared pool for D2 models)"
zs, zr = np.load(f"{S}/d1.npy", mmap_mode="r"), np.load(f"{R}/d1.npy", mmap_mode="r"); ep = ms["ep"]; fr = windows()[:, :3].ravel()
T = torch.tensor(np.load(f"{S}/test.npy", mmap_mode="r")[fr].astype(np.float32)).cuda(); g = lambda z: torch.tensor(np.asarray(z), dtype=torch.float32).cuda(); P = lambda z: z.view(len(z), -1, 64).transpose(1, 2)   # (n, 64 patches, ch)
save = lambda n, z: np.save(f"{OUT}/{n}.npy", z.half().cpu().numpy()); unP = lambda p: p.transpose(1, 2).reshape(len(p), -1)
def pick(n, d):   # n frames, one per scene
    r = np.random.default_rng(100 + d); e = r.choice(np.unique(ep), n, replace=False); return np.array([r.choice(np.nonzero(ep == k)[0]) for k in e])
def ridge(a, b, lam): ma, mb = a.mean(0), b.mean(0); C = (a - ma).T @ (a - ma); return ma, mb, torch.linalg.solve(C + lam * C.trace() / len(C) * torch.eye(len(C), device="cuda", dtype=C.dtype), (a - ma).T @ (b - mb))
def linear(a, b):
    f = lambda x: x.reshape(-1, x.shape[-1]).double(); h = max(1, len(a) // 4); best = min((float(((f(a[:h]) - m1) @ B + m2 - f(b[:h])).pow(2).mean()), lam) for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1., 10.) for m1, m2, B in [ridge(f(a[h:]), f(b[h:]), lam)])[1]
    m1, m2, B = ridge(f(a), f(b), best); return lambda x: ((x.double() - m1) @ B + m2).float()
save("mean", g(zr[::50]).mean(0, keepdim=True).expand(len(T), -1)); save("untranslated", T)
for n in (4, 16, 64, 256, 1024):
    for d in range(3 if n <= 64 else 1): k = pick(n, d); save(f"linear_n{n:04d}_d{d}", unP(linear(P(g(zs[np.sort(k)])), P(g(zr[np.sort(k)])))(P(T))))
k = np.sort(pick(1024, 0)); save("wrongpairs_n1024", unP(linear(P(g(zs[k])), P(g(zr[np.random.default_rng(0).permutation(k)])))(P(T))))
class M(L.Module):
    def __init__(s): super().__init__(); s.a = L.Conv2d(256, 512, 3, padding=1); s.n = L.Sequential(L.SiLU(), L.Conv2d(512, 512, 1), L.SiLU(), L.Conv2d(512, 256, 1)); s.l = L.Conv2d(256, 256, 1)
    def forward(s, z): z = z.view(len(z), 256, 8, 8); return (s.l(z) + s.n(s.a(z))).reshape(len(z), -1)
for n in (1024, 3600):
    k = np.sort(pick(n, 0)); a, b = g(zs[k]), g(zr[k]); v = torch.arange(n, device="cuda") % 10 == 0; torch.manual_seed(0); net = M().cuda(); op = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2); best = (1e9, None); A, B_ = a[~v], b[~v]
    for it in range(4000):
        j = torch.randint(0, len(A), (128,), device="cuda"); l = ((net(A[j]) - B_[j]) ** 2).mean(); op.zero_grad(); l.backward(); op.step()
        if it % 200 == 199:
            with torch.no_grad(): e = float(((net(a[v]) - b[v]) ** 2).mean())
            if e < best[0]: best = (e, {q: x.clone() for q, x in net.state_dict().items()})
    net.load_state_dict(best[1])
    with torch.no_grad(): save(f"mlp_n{n:04d}", torch.cat([net(x) for x in T.split(500)]))
print("TRANSLATE DONE", OUT, flush=True)
