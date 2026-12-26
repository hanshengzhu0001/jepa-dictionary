"""E031 (2026-12-25/26): two robots on opposite sides of a 3D table with a wall. V-JEPA 2.1 sees the near camera, DINOv3 the far one. Data: world3d_make.py. Rules: docs/decision-log.md 23:55.
fe3d.py enc ENC           : latents of that model's own training scenes, of the matched moments and of the test scenes, from its own camera; and (picture rival) of matched moments and test scenes from the OTHER camera
fe3d.py known ENC         : is the reader fair? true positions put into a clean 8x8 grid (expect F1 near 1), and noise (expect near 0)
fe3d.py see ENC OUT       : only the first part of skill (needs no predictor)
fe3d.py skill ENC OUT     : own skill (pieces seen now, forecast)
fe3d.py msg SENDER RECEIVER OUT : pieces hidden from the receiver, found by the receiver's own reader in the message and in the baselines
The reader is fitted on the receiver's own training latents; pieces whose view is blocked by the wall are left out of its targets. It works in the camera's picture (512 frame); errors are measured on the table, in cm."""
import os, sys, json, h5py, cv2, numpy as np, torch, torch.nn as L, torch.nn.functional as F; from scipy.optimize import linear_sum_assignment
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); mode, enc = sys.argv[1:3]; DS = os.path.expanduser("~/jepa_data/datasets/e031"); FD = lambda e: os.path.expanduser(f"~/jepa_data/fe/{e}_3d"); CAMOF = dict(vjepa21="near", dinov3="far"); SG = dict(near=-1, far=1); FILE = lambda e: f"{DS}/{CAMOF[e]}.h5"; ARG = sys.argv[:]
def pose(cam): s = SG[cam]; x, y = np.array([-s, 0., 0.]), np.array([0, -s * .72, .694]); y /= np.linalg.norm(y); return np.array([0, s * .66, .64]), np.stack([x, y, np.cross(x, y)], 1)   # MuJoCo camera looks along -z
FOC = 256 / np.tan(np.radians(45) / 2)
def to_px(p, cam, z=.03): c, R = pose(cam); q = (np.concatenate([p, np.full((*p.shape[:-1], 1), z)], -1) - c) @ R; return np.stack([256 + FOC * q[..., 0] / -q[..., 2], 256 - FOC * q[..., 1] / -q[..., 2]], -1)
def to_tab(u, cam, z=.03): c, R = pose(cam); d = np.stack([(u[..., 0] - 256) / FOC, (256 - u[..., 1]) / FOC, -np.ones(u.shape[:-1])], -1) @ R.T; return c[:2] + d[..., :2] * ((z - c[2]) / d[..., 2])[..., None]
def wall_of(seed): g = np.random.default_rng(seed); n = int(g.integers(3, 6)); g.permutation(6); g.integers(0, 3, n); return g.uniform(-.1, .1), g.uniform(-.06, .06), g.uniform(-20, 20), g.uniform(.10, .15)   # same draws as World3D
def blocked(p, seed, cam):   # share of 4 points of each piece whose line of sight crosses the wall; p (..., 2)
    c, _ = pose(cam); x, y, a, l = wall_of(seed); a = np.radians(a); u, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)]); o = 0
    for dx, z in ((0, .03), (-.025, .03), (.025, .03), (0, .055)):
        q = np.concatenate([p + [dx, 0], np.full((*p.shape[:-1], 1), z)], -1); d = q - c; den = d[..., :2] @ n; t = (([x, y] - c[:2]) @ n) / np.where(abs(den) < 1e-9, 1e-9, den); h = c + t[..., None] * d; o = o + ((t > 0) & (t < 1) & (abs((h[..., :2] - [x, y]) @ u) < l) & (h[..., 2] < .18))
    return o / 4
if mode == "enc":
    O = FD(enc); os.makedirs(O, exist_ok=True); lib = open(f"{HERE}/libero_encode.py").read(); code = open(f"{HERE}/fe_encode.py").read(); sys.argv = ["x", enc, "/tmp"]; exec(lib[lib.index("import os"):lib.index("@torch.no_grad()")]); exec(code[code.index("@torch.no_grad()\ndef grid"):code.index("def run(")]); torch.set_grad_enabled(False); O = FD(enc); dec = lambda q: np.stack([cv2.imdecode(np.asarray(b), 1)[..., ::-1] for b in q]); own = CAMOF[enc]; oth = dict(near="far", far="near")[own]
    with h5py.File(FILE(enc)) as h:
        X = h["px_" + own]; N = len(X); A = h["act"][:]; n = len(A); a = A.reshape(-1, 2); amu, asd = a.mean(0), a.std(0); blk = ((a - amu) / asd).reshape(n * 24, 10).astype(np.float32); np.savez(f"{O}/d1_meta.npz", ep=np.repeat(np.arange(n), 24), act=blk, amu=amu, asd=asd)
        if not os.path.exists(f"{O}/pca.npz"):
            s = np.sort(np.random.default_rng(0).choice(N, 2000, replace=False)); Y = torch.cat([grid(dec(X[s[i:i + 32]])) for i in range(0, 2000, 32)]); Y = Y.permute(0, 2, 3, 1).reshape(-1, Y.shape[1]).double(); mu = Y.mean(0); ev, V = torch.linalg.eigh(((Y - mu).T @ (Y - mu)) / len(Y)); W = V[:, ev.argsort(descending=True)[:256]]; pr = (Y - mu) @ W; np.savez(f"{O}/pca.npz", mu=mu.float().cpu().numpy(), W=W.float().cpu().numpy(), m=pr.mean(0).float().cpu().numpy(), s=pr.std(0).float().cpu().numpy(), var_kept=float(ev.sort(descending=True).values[:256].sum() / ev.sum())); print("pca var kept", round(float(ev.sort(descending=True).values[:256].sum() / ev.sum()), 3), flush=True)
        P = {k: torch.tensor(v).cuda() for k, v in np.load(f"{O}/pca.npz").items() if k != "var_kept"}; lat = lambda p: ((torch.einsum("nchw,ck->nkhw", grid(p) - P["mu"][None, :, None, None], P["W"]) - P["m"][None, :, None, None]) / P["s"][None, :, None, None]).flatten(1).half().cpu().numpy()
        def run(X, dst):
            if os.path.exists(dst): return
            Z = np.lib.format.open_memmap(dst + ".part", "w+", np.float16, (len(X), 16384))
            for i in range(0, len(X), 32):
                Z[i:i + 32] = lat(dec(X[i:i + 32]))
                if i % 9600 == 0: print(enc, os.path.basename(dst), i, len(X), flush=True)
            Z.flush(); os.replace(dst + ".part", dst)
        for fl in ("pool", "test"):
            with h5py.File(f"{DS}/{fl}.h5") as q: run(q["px_" + own], f"{O}/{fl}.npy"); run(q["px_" + oth], f"{O}/{fl}_othercam.npy")
        run(X, f"{O}/d1.npy")
    print("ENC3D DONE", enc, flush=True); sys.exit()
REC = ARG[3] if mode == "msg" else enc; cam = CAMOF[REC]; torch.manual_seed(0); BB, HB = 16., 32
with h5py.File(FILE(REC)) as h: S = h["S"][:].reshape(-1, 5, 6); s0 = int(h.attrs["seed"])
sc = np.repeat(np.arange(len(S) // 24), 24); PR = S[..., 0] > 0; UV = to_px(S[..., 1:3], cam); BL = np.zeros(PR.shape)
for e in range(sc[-1] + 1):
    if (s0 + e) % 2 == 0: BL[e * 24:(e + 1) * 24] = blocked(S[e * 24:(e + 1) * 24, :, 1:3], s0 + e, cam)
with h5py.File(f"{DS}/test.h5") as h: ST, VIS, AT = h["S"][:].reshape(-1, 5, 6), h["vis"][:].reshape(-1, 5, 2)[..., dict(near=0, far=1)[cam]], h["act"][:]; VO = h["vis"][:].reshape(-1, 5, 2)[..., dict(near=1, far=0)[cam]]
pT = ST[..., 0] > 0; XT = ST[..., 1:3]
if mode == "known":
    def g8(S_, use):   # clean grid: presence, offsets, colour, shape of the nearest cell
        u = to_px(S_[..., 1:3], cam) / 64; c = np.clip(u.astype(int), 0, 7); Z = np.zeros((len(S_), 12, 8, 8), np.float32); n = np.arange(len(S_))
        for i in range(5): k = use[:, i]; Z[n[k], 0, c[k, i, 1], c[k, i, 0]] = 1; Z[n[k], 1, c[k, i, 1], c[k, i, 0]] = u[k, i, 0] - c[k, i, 0] - .5; Z[n[k], 2, c[k, i, 1], c[k, i, 0]] = u[k, i, 1] - c[k, i, 1] - .5; Z[n[k], 3 + S_[k, i, 5].astype(int), c[k, i, 1], c[k, i, 0]] = 1
        return Z.reshape(len(S_), -1)
    KN = dict(grid=(g8(S, PR & (BL <= .5)), g8(ST, pT & (VIS >= .5))), noise=tuple(np.random.default_rng(i).standard_normal((len(x), 768)).astype(np.float32) for i, x in enumerate((S, ST))))
cx = torch.arange(HB, device="cuda") + .5; gy, gx = torch.meshgrid(cx, cx, indexing="ij"); BIN = torch.stack([gx, gy], -1); uv, pr, bl = torch.tensor(UV, device="cuda", dtype=torch.float32), torch.tensor(PR, device="cuda"), torch.tensor(BL, device="cuda")
def target(j):
    d = uv[j][:, :, None, None] / BB - BIN; r = (d ** 2).sum(-1); see = pr[j] & (bl[j] <= .5); un = pr[j] & (bl[j] > .5) & (bl[j] < 1); v, k = r.masked_fill(~see[:, :, None, None], 1e6).min(1); w = (r.masked_fill(~un[:, :, None, None], 1e6).min(1).values > 9).float()   # no judgement near half-hidden pieces
    return torch.exp(-v / 2), torch.gather(d, 1, k[:, None, :, :, None].expand(-1, 1, -1, -1, 2))[:, 0], w
class Det(L.Module):
    def __init__(s, c): super().__init__(); s.c = c; s.n = L.Sequential(L.Conv2d(c, 256, 1), L.SiLU(), L.Conv2d(256, 256, 3, padding=1), L.SiLU(), L.Dropout(.1), L.Conv2d(256, 256, 3, padding=1), L.SiLU(), L.Conv2d(256, 48, 1), L.PixelShuffle(4))
    def forward(s, z): o = s.n(z.reshape(len(z), s.c, 8, 8).float()); return o[:, 0], o[:, 1:].permute(0, 2, 3, 1)
def loss(net, Z, j): h, d, m = target(j); p, o = net(Z[j]); w = (h > .3).float() * m; return (F.binary_cross_entropy_with_logits(p, h, reduction="none") * (1 + 10 * h) * m).mean() + ((o - d) ** 2).sum(-1).mul(w).sum() / w.sum().clamp_min(1)
@torch.no_grad()
def detect(net, z, thr):   # -> table positions, m
    out = []
    for x in z.split(1024): p, o = net(x); p = p.sigmoid(); pk = (p == F.max_pool2d(p[:, None], 3, 1, 1)[:, 0]) & (p > thr); i, y, x_ = pk.nonzero(as_tuple=True); xy = to_tab(((BIN[y, x_] + o[i, y, x_]) * BB).cpu().numpy(), cam); i = i.cpu().numpy(); out += [xy[i == k] for k in range(len(p))]
    return out
def match(det, X, P):   # distance of every present piece to its one-to-one detection (inf: none); number of detections far from every piece
    D = np.full(P.shape, np.inf); fp = 0
    for n in range(len(X)):
        t = np.nonzero(P[n])[0]
        if len(det[n]) and len(t): d = np.linalg.norm(X[n, t][:, None] - det[n][None], axis=-1); a, b = linear_sum_assignment(np.minimum(d, .16)); D[n, t[a]] = d[a, b]; fp += (d.min(0) > .04).sum()
        elif len(det[n]): fp += len(det[n])
    return D, fp
def f1(det, X, P, see): D, fp = match(det, X, P); tp = ((D <= .04) & see).sum(); return 2 * tp / max(1, 2 * tp + fp + (see & (D > .04)).sum()), D
def reader(Z, IT=6000):
    net = Det(Z.shape[1] // 64).cuda(); op = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(op, 1e-3, total_steps=IT, pct_start=.05); tr, va = np.nonzero(sc < 3600)[0], np.nonzero(sc >= 3600)[0][::4]; tr, vt = torch.tensor(tr).cuda(), torch.tensor(va).cuda(); best = (1e9, None)
    for it in range(IT):
        l = loss(net, Z, tr[torch.randint(0, len(tr), (256,), device="cuda")]); op.zero_grad(); l.backward(); op.step(); sch.step()
        if it % 500 == 499:
            net.eval()
            with torch.no_grad(): v = float(np.mean([float(loss(net, Z, j)) for j in vt.split(1024)]))
            if v < best[0]: best = (v, {k: x.clone() for k, x in net.state_dict().items()})
            net.train()
    net.load_state_dict(best[1]); net.eval(); return net, max((.2, .3, .4, .5, .6, .7), key=lambda t: f1(detect(net, Z[vt], t), S[va][..., 1:3], PR[va], PR[va] & (BL[va] <= .5))[0])
SEE = pT & (VIS >= .5)
if mode == "known":
    for k, (a, b) in KN.items(): net, thr = reader(torch.tensor(a).cuda()); print("KNOWN", enc, k, "F1 %.3f" % f1(detect(net, torch.tensor(b).cuda(), thr), XT, pT, SEE)[0], flush=True)
    sys.exit()
Z = torch.from_numpy(np.load(f"{FD(REC)}/d1.npy")).cuda(); T = torch.from_numpy(np.load(f"{FD(REC)}/test.npy")).cuda().float(); net, thr = reader(Z); v, D = f1(detect(net, T, thr), XT, pT, SEE); J = dict(f1_now=float(v), recall_seen=float((D <= .04)[SEE].mean()), median_cm=float(100 * np.median(D[SEE & (D < .16)])), threshold=thr)
if mode == "see": J["gates"] = dict(now=J["f1_now"] >= .85); print("SEE3D", enc, json.dumps({k: round(x, 3) if isinstance(x, float) else x for k, x in J.items()}), flush=True); json.dump(J, open(ARG[3], "w"), indent=1); sys.exit()
if mode == "skill":
    from fe_common import FEPredictor; OUT = ARG[3]; c = torch.load(f"{FD(enc)}/pred.pt", map_location="cpu", weights_only=True); w = FEPredictor(c=c["c"]).cuda().eval(); w.load_state_dict(c["state_dict"]); me = np.load(f"{FD(enc)}/d1_meta.npz"); a = torch.tensor(((AT.reshape(-1, 2) - me["amu"]) / me["asd"]).reshape(len(AT), 24, 10).astype(np.float32)).cuda(); T4 = T.view(len(AT), 24, -1); W = [(e, s) for e in range(len(AT)) for s in (0, 5, 10, 15)]; e_, s_ = map(np.array, zip(*W)); now, fut = e_ * 24 + s_ + 2, e_ * 24 + s_ + 7
    @torch.no_grad()
    def roll(ac):
        o = []
        for i in range(0, len(W), 128):
            z = torch.stack([T4[e, s:s + 3] for e, s in W[i:i + 128]]); b = w.action_encoder(ac[i:i + 128])
            for q in range(5): z = torch.cat([z, w.predict(z, b[:, q:q + 3])[:, -1:]], 1)[:, -3:]
            o.append(z[:, -1])
        return torch.cat(o)
    B = torch.stack([a[e, s:s + 8] for e, s in W]); mv = (np.linalg.norm(XT[fut] - XT[now], axis=-1) > .006) & SEE[now] & SEE[fut]; er = lambda z: np.minimum(match(detect(net, z, thr), XT[fut], pT[fut])[0][mv], .16) ** 2; E = dict(nothing=er(T[now]), forecast=er(roll(B)), shuffled=er(roll(B[torch.randperm(len(B), generator=torch.Generator().manual_seed(1)).cuda()])), real_future=er(T[fut])); M = {k: float(x.mean()) for k, x in E.items()}
    J.update(moving=int(mv.sum()), skill=1 - M["forecast"] / M["nothing"], shuffled=1 - M["forecast"] / M["shuffled"], ceiling=1 - M["real_future"] / M["nothing"]); J["gates"] = dict(now=J["f1_now"] >= .85, skill=J["skill"] >= .6, shuffled=J["shuffled"] >= .3); print("SKILL3D", enc, json.dumps({k: round(x, 3) if isinstance(x, float) else x for k, x in J.items()}), flush=True); json.dump(J, open(OUT, "w"), indent=1)
else:
    SN, OUT = enc, ARG[4]; ld = lambda p: torch.from_numpy(np.load(p)).cuda().float(); G = dict(np=np, torch=torch, L=L, F=F, IT=6000, tok=lambda z: z.view(len(z), -1, 64).transpose(1, 2), unt=lambda p: p.transpose(1, 2).reshape(len(p), -1)); t2, t3 = open(f"{HERE}/fe_translate2.py").read(), open(f"{HERE}/fe_translate3.py").read(); exec(t2[t2.index("class Attn("):t2.index("def geo(")] + t2[t2.index("def fit("):t2.index('save("mean"')] + t3[t3.index("def gridge("):t3.index("for n in (1024")], G)
    a, b, x, ts, tx = ld(f"{FD(SN)}/pool.npy"), ld(f"{FD(REC)}/pool.npy"), ld(f"{FD(REC)}/pool_othercam.npy"), ld(f"{FD(SN)}/test.npy"), ld(f"{FD(REC)}/test_othercam.npy"); pm = torch.randperm(len(b), generator=torch.Generator().manual_seed(0)).cuda()
    C = dict(own_picture=T, message=G["fit"](G["Attn"], a, b, ts, 5e-4), sender_picture=G["fit"](G["Attn"], x, b, tx, 5e-4), whole_linear=G["gridge"](a, b, ts), wrong_pairs=G["fit"](G["Attn"], a, b[pm], ts, 5e-4)); HID = pT & (VIS < .2) & (VO >= .5); e = np.repeat(np.arange(len(ST) // 24), 24); EH = np.nonzero(HID)[0] // 24; rng = np.random.default_rng(0); U = np.arange(len(ST) // 24); H, FP = {}, {}
    for k, z in C.items(): D, fp = match(detect(net, z, thr), XT, pT); H[k] = (D <= .04); FP[k] = int(fp); J[k] = dict(hidden=float(H[k][HID].mean()), seen=float(H[k][SEE].mean()), false_per_picture=fp / len(XT))
    n1, n0 = np.array([HID[e == u].sum() for u in U]), np.array([SEE[e == u].sum() for u in U]); hs = {k: np.array([(H[k] & HID)[e == u].sum() for u in U]) for k in C}; ss = np.array([(H["own_picture"] & SEE)[e == u].sum() for u in U]); BS = rng.integers(0, len(U), (2000, len(U))); r = lambda k, i: hs[k][i].sum(-1) / n1[i].sum(-1); q = lambda v: [float(t) for t in np.quantile(v, [.025, .975])]; fc = lambda k, i: 100 * (r(k, i) - r("own_picture", i)) / (ss[i].sum(-1) / n0[i].sum(-1) - r("own_picture", i)); J["hidden_pieces"] = int(HID.sum())
    for k in C: J[k].update(ci=q(r(k, BS)), facts=float(fc(k, U)), facts_ci=q(fc(k, BS))); print(f"MSG3D {SN}->{REC} {k:15s} hidden pieces found {100 * J[k]['hidden']:.0f}% ({100 * J[k]['ci'][0]:.0f}, {100 * J[k]['ci'][1]:.0f}) | Facts {J[k]['facts']:.0f} ({J[k]['facts_ci'][0]:.0f}, {J[k]['facts_ci'][1]:.0f}) | pieces the receiver sees itself {100 * J[k]['seen']:.0f}% | false finds per picture {J[k]['false_per_picture']:.2f}", flush=True)
    for k in ("sender_picture", "whole_linear", "own_picture"): d = r("message", BS) - r(k, BS); J["message-" + k] = [float(r("message", U) - r(k, U)), *q(d)]; print(f"MSG3D message minus {k}: {100 * J['message-' + k][0]:+.1f} ({100 * J['message-' + k][1]:+.1f}, {100 * J['message-' + k][2]:+.1f})", flush=True)
    json.dump(J, open(OUT, "w"), indent=1); print("MSG3D DONE", flush=True)
