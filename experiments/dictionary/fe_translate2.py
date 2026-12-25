"""E027 translation from a shared pool of matched moments (fe_pool.py), for models with different training data or different cameras.
usage: fe_translate2.py SENDER_DIR RECEIVER_DIR TAG [SENDER_CAM RECEIVER_CAM]   (camera: top | tilt) -> RECEIVER_DIR/xl_TAG/*.npy, scored by fe_msg.py eval with FE_DIR / MSG_DIR / FE_CAM of the RECEIVER.
same_*  : per patch, same grid spot (linear, or MLP on 3x3 patches) - cannot move information between spots.
mix_*   : learned 64x64 'which patch looks where' (8 heads, content-free) + per-patch MLP; must DISCOVER the camera change from matches.
attn_*  : small transformer, sender patches -> receiver patches, also free to discover it.
told_*  : same as same_mlp, but the sender grid is first resampled with the TRUE camera geometry (upper reference, not a fair method; skipped if the cameras are equal).
Controls: mean (constant), untranslated, wrongpairs (mix fitted on shuffled moments). 10% of the matches are held out for early stopping; test_main is never used for fitting."""
import os, sys, numpy as np, torch, torch.nn as L, torch.nn.functional as F
S, R, TAG = sys.argv[1:4]; CS, CR = sys.argv[4:6] if len(sys.argv) > 5 else ("top", "top"); OUT = f"{R}/xl_{TAG}"; os.makedirs(OUT, exist_ok=True); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from fe_msg import windows; import fe_view as V
IT = int(os.environ.get("IT", 6000)); a, b = [torch.from_numpy(np.load(f"{d}/pool.npy")).cuda().float() for d in (S, R)]; assert len(a) == len(b); fr = windows()[:, :3].ravel(); T = torch.tensor(np.load(f"{S}/test.npy", mmap_mode="r")[fr].astype(np.float32)).cuda()
save = lambda n, z: np.save(f"{OUT}/{n}.npy", z.half().cpu().numpy()); tok = lambda z: z.view(len(z), -1, 64).transpose(1, 2); unt = lambda p: p.transpose(1, 2).reshape(len(p), -1)
class Same(L.Module):
    def __init__(s): super().__init__(); s.a = L.Conv2d(256, 512, 3, padding=1); s.n = L.Sequential(L.SiLU(), L.Conv2d(512, 512, 1), L.SiLU(), L.Conv2d(512, 256, 1)); s.l = L.Conv2d(256, 256, 1)
    def forward(s, z): z = z.view(len(z), 256, 8, 8); return (s.l(z) + s.n(s.a(z))).reshape(len(z), -1)
def ridge(a, b, lam): ma, mb = a.mean(0), b.mean(0); C = (a - ma).T @ (a - ma); return ma, mb, torch.linalg.solve(C + lam * C.trace() / len(C) * torch.eye(len(C), device="cuda", dtype=C.dtype), (a - ma).T @ (b - mb))
def linear(a, b):   # as in fe_translate.py (E026)
    f = lambda x: x.reshape(-1, x.shape[-1]).double(); h = max(1, len(a) // 4); best = min((float(((f(a[:h]) - m1) @ B + m2 - f(b[:h])).pow(2).mean()), lam) for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1., 10.) for m1, m2, B in [ridge(f(a[h:]), f(b[h:]), lam)])[1]
    m1, m2, B = ridge(f(a), f(b), best); return lambda x: ((x.double() - m1) @ B + m2).float()
class Mix(L.Module):   # content-free: the same spatial wiring for every frame
    def __init__(s, h=8, d=512): super().__init__(); s.w = L.Parameter(torch.randn(h, 64, 64) * .01); s.v = L.Linear(256, d); s.p = L.Parameter(torch.randn(1, 64, d) * .02); s.n = L.Sequential(L.SiLU(), L.Linear(d, d), L.SiLU(), L.Linear(d, 256)); s.l = L.Linear(d, 256); s.h = h
    def forward(s, z): v = s.v(tok(z)); n = len(v); v = v.view(n, 64, s.h, -1); y = torch.einsum("hoi,nihd->nohd", s.w.softmax(-1), v).reshape(n, 64, -1); return unt(s.l(y) + s.n(y + s.p))
class Attn(L.Module):
    def __init__(s, d=384):
        super().__init__(); s.i = L.Linear(256, d); s.pi = L.Parameter(torch.randn(1, 64, d) * .02); s.po = L.Parameter(torch.randn(1, 64, d) * .02); s.t = L.TransformerDecoder(L.TransformerDecoderLayer(d, 6, 4 * d, dropout=.1, activation="gelu", batch_first=True, norm_first=True), 3, norm=L.LayerNorm(d)); s.o = L.Linear(d, 256)
    def forward(s, z): return unt(s.o(s.t(s.po.expand(len(z), -1, -1), s.i(tok(z)) + s.pi)))
def geo(z):   # sender grid resampled at the spot where each receiver cell really looks
    if CS == CR: return None
    c = (np.arange(8) + .5) * 64; xy = np.stack(np.meshgrid(c, c), -1); xy = V._ap(V.Hi, xy) if CR == "tilt" else xy; xy = V._ap(V.H, xy) if CS == "tilt" else xy
    return F.grid_sample(z.view(len(z), 256, 8, 8), torch.tensor(xy / 256 - 1, dtype=torch.float32, device="cuda")[None].expand(len(z), -1, -1, -1), padding_mode="border", align_corners=False).reshape(len(z), -1)
def fit(mk, x, y, t, lr):
    torch.manual_seed(0); net = mk().cuda(); v = torch.arange(len(x), device="cuda") % 10 == 0; X, Y, xv, yv = x[~v], y[~v], x[v], y[v]; op = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(op, lr, total_steps=IT, pct_start=.05); best = (1e9, None)
    for it in range(IT):
        j = torch.randint(0, len(X), (128,), device="cuda")
        with torch.autocast("cuda", torch.bfloat16): l = ((net(X[j]).float() - Y[j]) ** 2).mean()
        op.zero_grad(); l.backward(); L.utils.clip_grad_norm_(net.parameters(), 1.); op.step(); sch.step()
        if it % 200 == 199 or it == IT - 1:
            net.eval()
            with torch.no_grad(): e = float(np.mean([float(((net(p) - q) ** 2).mean()) for p, q in zip(xv.split(500), yv.split(500))]))
            if e < best[0]: best = (e, {k: q.clone() for k, q in net.state_dict().items()})
            net.train()
    net.load_state_dict(best[1]); net.eval(); print(mk.__name__, len(x), f"held-out variance kept {1 - best[0] / float((yv - Y.mean(0)).pow(2).mean()):.3f}", flush=True)
    with torch.no_grad(): return torch.cat([net(p) for p in t.split(500)])
save("mean", b.mean(0, keepdim=True).expand(len(T), -1)); save("untranslated", T); ga, gT = geo(a), geo(T)
for n in (64, 256, 1024, 3600, 14400):
    save(f"same_linear_n{n:05d}", unt(linear(tok(a[:n]), tok(b[:n]))(tok(T)))); save(f"same_mlp_n{n:05d}", fit(Same, a[:n], b[:n], T, 1e-3))
    if ga is not None: save(f"mix_n{n:05d}", fit(Mix, a[:n], b[:n], T, 3e-3)); save(f"told_mlp_n{n:05d}", fit(Same, ga[:n], b[:n], gT, 1e-3))
    if ga is not None and n >= 1024: save(f"attn_n{n:05d}", fit(Attn, a[:n], b[:n], T, 5e-4))
save("wrongpairs_n03600", fit(Same if ga is None else Mix, a[:3600], b[:3600][torch.randperm(3600, generator=torch.Generator().manual_seed(0)).cuda()], T, 1e-3)); print("TRANSLATE2 DONE", OUT, flush=True)
