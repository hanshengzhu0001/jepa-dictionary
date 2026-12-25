"""E024 check 1b (local version): which object is which. Per object: true positions of everything + query position -> colour and shape.
Reader A sees positions only; reader B also sees the input read AT the object's location (8x8 grid, bilinear; pixels: 28x28 crop), reduced to 256 PCs. Gain = acc(B) - acc(A) on held-out scenes. Known answers first."""
import sys, json; DD = sys.argv[1]; sys.argv = [sys.argv[0], DD, "none"]
src = open("many_check.py").read(); exec(src[:src.index('if __name__ == "__main__":')])
S, sc = load("main"); tr, va, te = split(sc); p, O, Zn = parts(S); n = lambda v: v / 256 - 1
o = np.argsort(np.where(O[..., 0] > 0, O[..., 1], 1e4), 1); Os = np.take_along_axis(O, o[..., None], 1); pr = (Os[..., 0] > 0)[..., None]
ctxt = np.concatenate([n(p), pr[..., 0] * 1., (n(Os[..., 1:3]) * pr).reshape(len(S), -1), n(np.sort(Zn[..., :2], 1)).reshape(len(S), -1)], 1).astype(np.float32)   # no colour/shape here
fi, si = np.nonzero(O[..., 0] > 0); q = n(O[fi, si, 1:3]).astype(np.float32); yc, ys = O[fi, si, 5].astype(int), O[fi, si, 4].astype(int)
def acc(X):
    X = torch.tensor(X, device=DEV); m, s = X[tr[fi]].mean(0), X[tr[fi]].std(0) + 1e-4; X = (X - m) / s; best = (-1, None)
    for wd in (1e-2, 1e-1):
        torch.manual_seed(0); L = torch.nn; net = L.Sequential(L.Linear(X.shape[1], 512), L.SiLU(), L.Dropout(.2), L.Linear(512, 512), L.SiLU(), L.Linear(512, 10)).to(DEV); op = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=wd)
        Yc, Ys = torch.tensor(yc, device=DEV), torch.tensor(ys, device=DEV); I = [torch.tensor(np.nonzero(k[fi])[0], device=DEV) for k in (tr, va, te)]
        ev = lambda J: ((net(X[J])[:, :6].argmax(1) == Yc[J]).float().mean().item(), (net(X[J])[:, 6:].argmax(1) == Ys[J]).float().mean().item())
        for k in range(4000):
            j = I[0][torch.randint(0, len(I[0]), (512,), device=DEV)]; z = net(X[j]); l = torch.nn.functional.cross_entropy(z[:, :6], Yc[j]) + torch.nn.functional.cross_entropy(z[:, 6:], Ys[j]); op.zero_grad(); l.backward(); op.step()
            if k % 250 == 249:
                net.eval()
                with torch.no_grad(): v = sum(ev(I[1])); t_ = ev(I[2])
                if v > best[0]: best = (v, t_)
                net.train()
    return best[1]

def pcs(F):
    F = torch.tensor(F, device=DEV, dtype=torch.float32); k = torch.tensor(tr[fi], device=DEV); mu = F[k].mean(0); _, _, V = torch.svd_lowrank(F[k] - mu, 256, niter=4); return ((F - mu) @ V).cpu().numpy()
def local(G):
    """G: (scenes, C, 8, 8) array-like. Bilinear read at each object's position."""
    out = []; g = torch.tensor(np.c_[q[:, 0], q[:, 1]], device=DEV)          # x, y in [-1, 1]; grid_sample wants (x, y)
    for a in range(0, len(fi), 4096):
        f = fi[a:a + 4096]; Z = torch.tensor(np.asarray(G[f]), device=DEV, dtype=torch.float32)
        out.append(torch.nn.functional.grid_sample(Z, g[a:a + 4096, None, None, :], align_corners=False)[:, :, 0, 0].cpu().numpy())
    return np.concatenate(out)
A = acc(np.c_[ctxt[fi], q]); print(f"reader A, positions only: colour {100*A[0]:.0f}%  shape {100*A[1]:.0f}%", flush=True); res = {"positions_only": A}
def run(nm, F, rule):
    B = acc(np.c_[ctxt[fi], q, pcs(F)]); g = (100 * (B[0] - A[0]), 100 * (B[1] - A[1])); res[nm] = dict(acc=B, gain=g); json.dump(res, open(f"{DD}/check_bind.json", "w"))
    print(f"{nm:34s} colour {100*B[0]:.0f}% (gain {g[0]:.0f})  shape {100*B[1]:.0f}% (gain {g[1]:.0f})   {rule(min(g))}", flush=True)
yes, no = (lambda g: "known answer OK" if g >= 15 else "KNOWN ANSWER WRONG"), (lambda g: "known answer OK" if g < 5 else "KNOWN ANSWER WRONG")
with h5py.File(f"{DD}/main.h5") as f:
    px = ((q + 1) / 2 * 224).round().astype(int); C = []
    for a in range(0, len(fi), 4096):
        I = np.pad(f["pixels"][np.unique(fi[a:a + 4096])], ((0, 0), (14, 14), (14, 14), (0, 0))); u = {s: i for i, s in enumerate(np.unique(fi[a:a + 4096]))}
        C += [I[u[s], y:y + 28, x:x + 28].reshape(-1) for s, (x, y) in zip(fi[a:a + 4096], px[a:a + 4096])]
run("KNOWN pixels, 28x28 crop (must gain)", np.array(C, np.float32), yes); del C
g = np.random.default_rng(0); _, O_, Zn_ = parts(S); pr_ = O_[..., 0]
def grid(ws): return np.stack([maps(O_[..., 1:3], w, K=8) for w in ws], 1).reshape(len(S), len(ws), 8, 8)
base = [pr_] + [pr_ * f(k * O_[..., 3]) for k in (1, 3, 4) for f in (np.cos, np.sin)]; look = [pr_ * (O_[..., 4] == s) for s in range(4)] + [pr_ * (O_[..., 5] == c) for c in range(6)]
for nm, ws, r in (("FAKE pos+angles (must not)", base, no), ("FAKE everything (must gain)", base + look, yes)):
    M = grid(ws); R = g.standard_normal((len(ws), 256)) / 4; Z = np.einsum("nchw,cd->ndhw", M, R); Z = (Z + g.standard_normal(Z.shape) * Z.std() * .1).astype(np.float32); run(nm, local(Z), r); del Z, M
for e in ("dinov3", "vjepa21"):
    z = np.load(f"{DD}/{e}_main.npy", mmap_mode="r"); run(e + " 8x8 local", local(z), lambda g: "PASS" if g >= 15 else "fail"); del z
print("BIND DONE")
