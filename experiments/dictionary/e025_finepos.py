"""E025 fine object position (2026-12-24): can every object be located to 16 px (frame 512 px) from a spatial latent, now and after a 5-step forecast?
Reader = small conv detector on the 8x8 grid -> 32x32 heatmap (16-px bins) + sub-bin offset; peaks = objects. It is NOT told how many objects there are.
Fit on 3,600 D1 scenes, stop + threshold on 400, scored on all 600 test_main scenes (every 5th frame). Data and latents come from e025_g0v2.py.
Now: F1 (one-to-one match within 16 px), median error of matched objects within 64 px.
Forecast (objects that move > 5 px): squared error with a 64-px cap (missed object = 64 px): skill vs "nothing moves"; true vs shuffled actions; ceiling = reading the real future latent.
RULES FIXED BEFORE MODEL RESULTS. Reader valid only if perfect grid F1 >= .95 and noise F1 <= .30. Model passes if F1 >= .85, forecast skill >= .60, true vs shuffled >= .30.
usage: [E025_FE=1 | E025_KNOWN=grid|noise] python e025_finepos.py CKPT_DIR WEIGHTS OUT_JSON"""
import os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "e025_g0v2.py")).read(); exec(src[:src.index("# ---------- one reader for everything")])
from scipy.optimize import linear_sum_assignment
F_ = torch.nn.functional; B_BIN, HB = 16., 32
if KNOWN == "noise": Z = np.random.default_rng(0).standard_normal((N, 1024)).astype(np.float32); SP = (16, 8)
assert SP, "spatial latents only"
C_ = SP[0]; Zt = torch.tensor(Z, device=DEV); XY = torch.tensor(O[..., 1:3], device=DEV, dtype=torch.float32); PR = torch.tensor(pres, device=DEV)
cx = torch.arange(HB, device=DEV) + .5; gy, gx = torch.meshgrid(cx, cx, indexing="ij"); BIN = torch.stack([gx, gy], -1)           # bin centres, in bins
def target(j):
    d = XY[j][:, :, None, None] / B_BIN - BIN; r = (d ** 2).sum(-1).masked_fill(~PR[j][:, :, None, None], 1e6); v, k = r.min(1)     # nearest object per bin
    return torch.exp(-v / 2), torch.gather(d, 1, k[:, None, :, :, None].expand(-1, 1, -1, -1, 2))[:, 0]
class Det(L.Module):
    def __init__(s):
        super().__init__(); s.n = L.Sequential(L.Conv2d(C_, 256, 1), L.SiLU(), L.Conv2d(256, 256, 3, padding=1), L.SiLU(), L.Dropout(.1), L.Conv2d(256, 256, 3, padding=1), L.SiLU(), L.Conv2d(256, 48, 1), L.PixelShuffle(4))
    def forward(s, z): o = s.n(z.reshape(-1, C_, 8, 8).float()); return o[:, 0], o[:, 1:].permute(0, 2, 3, 1)
def loss(net, j):
    h, d = target(j); p, o = net(Zt[j]); w = (h > .3).float()
    return (F_.binary_cross_entropy_with_logits(p, h, reduction="none") * (1 + 10 * h)).mean() + ((o - d) ** 2).sum(-1).mul(w).sum() / w.sum().clamp_min(1)
@torch.no_grad()
def detect(net, z, thr):
    out = []
    for x in z.split(1024):
        p, o = net(x); p = p.sigmoid(); pk = (p == F_.max_pool2d(p[:, None], 3, 1, 1)[:, 0]) & (p > thr); i, y, x_ = pk.nonzero(as_tuple=True)
        xy = ((BIN[y, x_] + o[i, y, x_]) * B_BIN).cpu().numpy(); i = i.cpu().numpy(); out += [xy[i == k] for k in range(len(p))]
    return out
def match(det, rows):   # per true object: distance to its one-to-one matched detection (inf if none)
    D = np.full((len(rows), 6), np.inf)
    for n, r in enumerate(rows):
        t = np.nonzero(pres[r])[0]
        if len(det[n]) and len(t):
            d = np.linalg.norm(to_table(O[r, t, 1:3])[:, None] - to_table(det[n])[None], axis=-1); a_, b_ = linear_sum_assignment(np.minimum(d, 64)); D[n, t[a_]] = d[a_, b_]
    return D
def f1(det, rows): D = match(det, rows); tp = (D <= 16).sum(); return 2 * tp / max(1, sum(map(len, det)) + pres[rows].sum()), D
tr, va = np.nonzero(TR)[0], np.nonzero(VA)[0]; tr_ = torch.tensor(tr, device=DEV); vs = va[::4]; vs_ = torch.tensor(vs, device=DEV)
torch.manual_seed(0); net = Det().to(DEV); op = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2); IT = 12000; sch = torch.optim.lr_scheduler.OneCycleLR(op, 1e-3, total_steps=IT, pct_start=.05); best = (1e9, None)
for it in range(IT):
    l = loss(net, tr_[torch.randint(0, len(tr_), (256,), device=DEV)]); op.zero_grad(); l.backward(); op.step(); sch.step()
    if it % 500 == 499:
        net.eval()
        with torch.no_grad(): v = float(np.mean([float(loss(net, j)) for j in vs_.split(1024)]))
        if v < best[0]: best = (v, {k: x.clone() for k, x in net.state_dict().items()})
        net.train()
net.load_state_dict(best[1]); net.eval(); thr = max((.2, .3, .4, .5, .6, .7), key=lambda t: f1(detect(net, Zt[vs_], t), vs)[0])
te = np.arange(n1, N, 5); det = detect(net, Zt[torch.tensor(te, device=DEV)], thr); F, D = f1(det, te); near = D[D <= 64]
res = dict(ckpt=CK, weights=WT, known=KNOWN, threshold=thr, F1_16px=float(F), recall_16px=float((D <= 16).sum() / pres[te].sum()), precision_16px=float((D <= 16).sum() / max(1, sum(map(len, det)))), median_err_px=float(np.median(near)) if len(near) else None)
say("NOW", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if k not in ("ckpt", "weights")}); g = dict(now=res["F1_16px"] >= .85)
if m is not None:
    span = FS * (HIST + FUT); st = np.concatenate([off[e] + np.arange(0, ln[e] - span + 1, 10) for e in range(len(off))]); W = st[:, None] + FS * np.arange(HIST + FUT)
    blk = act[st[:, None] + np.arange(span)].reshape(len(st), HIST + FUT, FS * 2); W = W + n1; now, fut = W[:, HIST - 1], W[:, -1]
    @torch.no_grad()
    def roll(B):
        out = []
        for i in range(0, len(W), 256):
            zz, aa = Zt[torch.tensor(W[i:i + 256, :HIST], device=DEV)].float(), m.action_encoder(torch.tensor(B[i:i + 256], device=DEV))
            for s in range(FUT): zz = torch.cat([zz, m.predict(zz[:, -HIST:], aa[:, s:s + HIST])[:, -1:]], 1)
            out.append(zz[:, -1])
        return torch.cat(out)
    mv = (np.linalg.norm(to_table(O[fut, :, 1:3]) - to_table(O[now, :, 1:3]), axis=-1) > 5) & pres[now] & pres[fut]; T_ = lambda r: Zt[torch.tensor(r, device=DEV)]
    E = {k: np.minimum(match(detect(net, z, thr), fut)[mv], 64) for k, z in dict(nothing_moves=T_(now), forecast=roll(blk), shuffled=roll(blk[np.random.default_rng(1).permutation(len(blk))]), ceiling_real_future=T_(fut)).items()}
    ms = {k: float((e ** 2).mean()) for k, e in E.items()}
    res["forecast"] = dict(moving_objects=int(mv.sum()), skill=1 - ms["forecast"] / ms["nothing_moves"], ceiling_skill=1 - ms["ceiling_real_future"] / ms["nothing_moves"], true_vs_shuffled=1 - ms["forecast"] / ms["shuffled"], within_16px={k: float((e <= 16).mean()) for k, e in E.items()}, median_px={k: float(np.median(e)) for k, e in E.items()})
    say("FORECAST", json.dumps(res["forecast"])); g.update(skill=res["forecast"]["skill"] >= .6, actions=res["forecast"]["true_vs_shuffled"] >= .3)
res["gates"] = {k: bool(v) for k, v in g.items()}; json.dump(res, open(OUT, "w"), indent=1); say("FINE gates", res["gates"])
