"""E025 G0 v2 (2026-12-24): G0 = the ceiling of the Phase 2 Facts test — the SAME readers the Facts test will use, applied to a model's own latent.
Changes from e025_g0.py (thresholds unchanged): every reader is one small MLP (fit on 3,600 D1 scenes, early-stopped on 400, scored on all test_main scenes; the first version fit on ~70% of test_main and failed its own known answers), for all models;
G0b reads, for a spatial latent (frozen-encoder 8x8 grid), the 3x3 cells around the queried object instead of the whole latent; vector latents use the whole vector.
Known answers (no forecasts): E025_KNOWN=state (true state vector, expect ~1), grid (perfect hand-made 8x8 grid of the state, expect ~1), noise (expect ~0).
usage: [E025_FE=1 | E025_GOLEWM=1 | E025_KNOWN=state|grid|noise] E025_DS=e025v3 python e025_g0v2.py CKPT_DIR WEIGHTS OUT_JSON"""
import os, sys, json, time
import h5py, numpy as np, torch
import torch.nn as L
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.expanduser("~/projects/jepa/le-wm"))
FE, GOLEWM, KNOWN = os.environ.get("E025_FE"), os.environ.get("E025_GOLEWM"), os.environ.get("E025_KNOWN")
if GOLEWM: sys.path.insert(0, os.path.expanduser("~/projects/golewm"))
CK, WT, OUT = sys.argv[1:4]
DS = os.path.expanduser("~/jepa_data/datasets/" + os.environ.get("E025_DS", "e025v3")); DEV = "cuda"; FS, HIST, FUT = 5, 3, 5; t0 = time.time()
say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)

NE = int(os.environ.get("E025_READER_EPS", 4000))   # readers are fit on D1 scenes (same frames as fe_encode.py: every 5th), scored on ALL of test_main (never used for fitting)
TRF = os.environ.get("E025_TRAIN", "D1")   # the training file of this model: readers and action scaling come from the same file (D2 for the different-data model)
with h5py.File(f"{DS}/{TRF}.h5") as f:
    A1 = f["action"][:]; o1, l1 = f["ep_offset"][:NE], f["ep_len"][:NE]; idx1 = np.concatenate([o_ + np.arange(0, l_ - 4, 5) for o_, l_ in zip(o1, l1)]); S1 = f["state"][:][idx1]; ep1 = f["episode_idx"][:][idx1]; n1 = len(idx1)
import arm_ctrl as AC
if AC.ON:   # receiver with different controls (E029)
    with h5py.File(f"{DS}/{TRF}.h5") as f: p_ = f["state"][:, :2]
    k_ = ~np.isnan(A1).any(1); A1 = A1.astype(np.float64); A1[k_] = AC.to_u(p_[k_], A1[k_])
ok = ~np.isnan(A1).any(1); amu, asd = A1[ok].mean(0), A1[ok].std(0)
f = h5py.File(f"{DS}/test_main.h5"); S, act, ep, off, ln = f["state"][:], f["action"][:], f["episode_idx"][:], f["ep_offset"][:], f["ep_len"][:]
act = np.where(np.isnan(act).any(1)[:, None], np.nan, AC.to_u(S[:, :2], np.nan_to_num(act))) if AC.ON else act
act = np.nan_to_num((act - amu) / asd).astype(np.float32); nT = len(S); S = np.concatenate([S1, S]); N = len(S)   # rows 0..n1-1 = D1 (reader fitting), n1.. = test_main
P, O = S[:, :2], S[:, 2:38].reshape(-1, 6, 6); Zn = S[:, 38:].reshape(-1, 2, 3); pres = O[..., 0] > 0; nrm = lambda v: v / 256 - 1
from fe_view import CAM, to_cam, to_table   # FE_CAM=tilt: every position is expressed in the model's own camera (512 frame); distances in e025_finepos / fe_msg are measured back on the table
if CAM: P = to_cam(P).astype(np.float32); O[..., 1:3] = np.where(pres[..., None], to_cam(O[..., 1:3]), 0); Zn[..., :2] = to_cam(Zn[..., :2]); say("camera", CAM)

# ---------- latent of every test frame (Z) and, if any, the model that forecasts it (m) ----------
m, SP = None, None                     # SP = (C, 8) if the latent is a C x 8 x 8 grid
if KNOWN == "state": Z = np.c_[nrm(P), O.reshape(N, -1), Zn.reshape(N, -1)].astype(np.float32)
elif KNOWN == "noise": Z = np.random.default_rng(0).standard_normal((N, 256)).astype(np.float32)
elif KNOWN == "grid":                  # 16 channels per cell: pusher (presence, dx, dy), object (presence, dx, dy, colour one-hot 6, shape one-hot 4)
    Z = np.zeros((N, 16, 8, 8), np.float32); n_ = np.arange(N)
    c = np.clip((P / 64).astype(int), 0, 7); Z[n_, 0, c[:, 1], c[:, 0]] = 1; Z[n_, 1, c[:, 1], c[:, 0]] = P[:, 0] / 64 - c[:, 0] - .5; Z[n_, 2, c[:, 1], c[:, 0]] = P[:, 1] / 64 - c[:, 1] - .5
    for j in range(6):
        k = np.nonzero(pres[:, j])[0]; xy = O[k, j, 1:3]; c = np.clip((xy / 64).astype(int), 0, 7)
        Z[k, 3, c[:, 1], c[:, 0]] += 1; Z[k, 4, c[:, 1], c[:, 0]] += xy[:, 0] / 64 - c[:, 0] - .5; Z[k, 5, c[:, 1], c[:, 0]] += xy[:, 1] / 64 - c[:, 1] - .5
        Z[k, 6 + O[k, j, 5].astype(int), c[:, 1], c[:, 0]] += 1; Z[k, 12 + O[k, j, 4].astype(int), c[:, 1], c[:, 0]] += 1
    SP = (16, 8); Z = Z.reshape(N, -1)
elif FE:
    from fe_common import FEPredictor
    ck = torch.load(f"{CK}/{WT}", map_location="cpu", weights_only=True); m = FEPredictor(c=ck.get("c", 64)).to(DEV).eval(); m.load_state_dict(ck["state_dict"])
    assert np.array_equal(np.load(f"{CK}/d1_meta.npz")["idx"][:n1], idx1); Z = np.concatenate([np.load(f"{CK}/d1.npy", mmap_mode="r")[:n1], np.load(f"{CK}/test.npy", mmap_mode="r")]); SP = (Z.shape[1] // 64, 8)
else:
    import stable_pretraining as spt; from hydra.utils import instantiate; from load_lewm import _remap
    m = instantiate(json.load(open(f"{CK}/config.json"))); sd = torch.load(f"{CK}/{WT}", map_location="cpu", weights_only=False)
    m.load_state_dict(_remap({k: v for k, v in sd.items() if not k.startswith(("idm.", "idm_long.", "pdec.", "cf_adv."))}, m.state_dict().keys()), strict=True); m = m.to(DEV).eval()
    if GOLEWM: m.predict = m.predict_global
    RS = (lambda x: torch.nn.functional.interpolate(x[:, 0], size=192, mode="bilinear", antialias=True)[:, None]) if GOLEWM else (lambda x: x)
    mu = torch.tensor(spt.data.dataset_stats.ImageNet["mean"]).view(3, 1, 1).to(DEV); sd = torch.tensor(spt.data.dataset_stats.ImageNet["std"]).view(3, 1, 1).to(DEV); Z = np.zeros((N, 192), np.float32)
    with torch.no_grad():
        d1 = h5py.File(f"{DS}/{TRF}.h5")
        for i in [*range(0, n1, 256), *range(n1, N, 256)]:
            e_ = min(i + 256, n1 if i < n1 else N); px = np.stack([d1["pixels"][j] for j in idx1[i:e_]]) if i < n1 else f["pixels"][i - n1:e_ - n1]
            x = torch.from_numpy(px).to(DEV).permute(0, 3, 1, 2).float() / 255
            Z[i:e_] = m.encode({"pixels": RS(((x - mu) / sd)[:, None])})["emb"][:, 0].float().cpu().numpy()
assert len(Z) == N; say("latent", Z.shape, "spatial" if SP else "vector", KNOWN or ("FE" if FE else "GOLeWM" if GOLEWM else "LeWM"))

u = np.random.default_rng(0).permutation(np.unique(ep1)); b = int(.9 * len(u)); isv = np.isin(ep1, u[b:]); z_ = np.zeros(nT, bool); TR, VA, TE = np.r_[~isv, z_], np.r_[isv, z_], np.r_[np.zeros(n1, bool), ~z_]
say("reader scenes: fit", b, "stop", len(u) - b, "| test", len(np.unique(ep)))
o = np.argsort(np.where(pres, O[..., 1], 1e4), 1); Os = np.take_along_axis(O, o[..., None], 1); prs = Os[..., 0] > 0
def omap(xy, w, K=8):
    c = (np.arange(K) + .5) * 512 / K; g = np.exp(-((xy[..., 0, None] - c) / (512 / K)) ** 2 / 2)[..., None, :] * np.exp(-((xy[..., 1, None] - c) / (512 / K)) ** 2 / 2)[..., :, None]
    return (g * w[..., None, None]).sum(1).reshape(len(xy), -1)
Ymap = omap(O[..., 1:3], pres * 1.).astype(np.float32)

# ---------- one reader for everything: small MLP, masked MSE, early-stopped on VA ----------
Zt = torch.tensor(Z, device=DEV); _z = Zt[torch.tensor(np.nonzero(TR)[0][::4], device=DEV)].float(); zm, zs = _z.mean(0), _z.std(0) + 1e-4; del _z
def reader(Y, W=None, iters=15000):
    Y = torch.tensor(Y, device=DEV, dtype=torch.float32); W = torch.ones_like(Y) if W is None else torch.tensor(W, device=DEV, dtype=torch.float32)
    ym = (Y * W)[torch.tensor(TR, device=DEV)].sum(0) / W[torch.tensor(TR, device=DEV)].sum(0).clamp_min(1); ys = Y.std(0) + 1e-4
    I = [torch.tensor(np.nonzero(k)[0], device=DEV) for k in (TR, VA)]; torch.manual_seed(0)
    net = L.Sequential(L.Linear(Z.shape[1], 1024), L.SiLU(), L.Dropout(.1), L.Linear(1024, 512), L.SiLU(), L.Linear(512, Y.shape[1])).to(DEV); op = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    f_ = lambda X: net((X - zm) / zs) * ys + ym; best = (1e18, None)
    for it in range(iters):
        j = I[0][torch.randint(0, len(I[0]), (512,), device=DEV)]; l = (((f_(Zt[j]) - Y[j]) / ys) ** 2 * W[j]).mean(); op.zero_grad(); l.backward(); op.step()
        if it % 250 == 249:
            net.eval()
            with torch.no_grad(): e = sum(float((((f_(Zt[J]) - Y[J]) / ys) ** 2 * W[J]).sum()) for J in I[1].split(4096))
            if e < best[0]: best = (e, {k: v.clone() for k, v in net.state_dict().items()})
            net.train()
    net.load_state_dict(best[1]); net.eval()
    def read(X):
        X = torch.as_tensor(X, device=DEV, dtype=torch.float32)
        with torch.no_grad(): return torch.cat([f_(x) for x in X.split(8192)]).cpu().numpy().astype(np.float64)
    return read
def r2(pred, Y, W, k): W = W[k]; my = (Y[k] * W).sum(0) / W.sum(0).clip(1); return float(1 - ((pred[k] - Y[k]) ** 2 * W).sum() / ((Y[k] - my) ** 2 * W).sum())
Yp, Yo = nrm(P), nrm(Os[..., 1:3]).reshape(N, -1); Wo = np.repeat(prs, 2, 1) * 1.
rP, rO, rM = reader(Yp), reader(Yo, Wo), reader(Ymap)
res = dict(ckpt=CK, weights=WT, version="g0v2", known=KNOWN, spatial=bool(SP), read=dict(pusher=r2(rP(Zt), Yp, np.ones_like(Yp), TE), objects_sorted=r2(rO(Zt), Yo, Wo, TE), object_map=r2(rM(Zt), Ymap, np.ones_like(Ymap), TE)))
say("G0a read R2", {k: round(v, 3) for k, v in res["read"].items()})

# ---------- G0b: which object is which (every 5th frame), local cells for spatial latents ----------
k5 = np.r_[np.arange(n1) % 4 == 0, np.arange(nT) % 5 == 0]; fi, si = np.nonzero(pres & k5[:, None])
ctxt = np.concatenate([nrm(P), prs * 1., (nrm(Os[..., 1:3]) * prs[..., None]).reshape(N, -1), nrm(np.sort(Zn[..., :2], 1)).reshape(N, -1)], 1).astype(np.float32)
q = nrm(O[fi, si, 1:3]).astype(np.float32); yc, ys_ = O[fi, si, 5].astype(int), O[fi, si, 4].astype(int)
if SP:
    C_, G_ = SP; g = Z[fi].reshape(len(fi), C_, G_, G_); c = np.clip((O[fi, si, 1:3] / (512 / G_)).astype(int), 0, G_ - 1); n_ = np.arange(len(fi))
    LAT = np.concatenate([g[n_, :, np.clip(c[:, 1] + dy, 0, G_ - 1), np.clip(c[:, 0] + dx, 0, G_ - 1)] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], 1)
else: LAT = Z[fi]
def acc(X):
    X = torch.tensor(X, device=DEV); mx, sx = X[TR[fi]].mean(0), X[TR[fi]].std(0) + 1e-4; X = (X - mx) / sx; best = (-1, None)
    Yc, Ys = torch.tensor(yc, device=DEV), torch.tensor(ys_, device=DEV); I = [torch.tensor(np.nonzero(k[fi])[0], device=DEV) for k in (TR, VA, TE)]
    for wd in (1e-2, 1e-1):
        torch.manual_seed(0); net = L.Sequential(L.Linear(X.shape[1], 512), L.SiLU(), L.Dropout(.2), L.Linear(512, 512), L.SiLU(), L.Linear(512, 10)).to(DEV); op = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=wd)
        ev = lambda J: ((net(X[J])[:, :6].argmax(1) == Yc[J]).float().mean().item(), (net(X[J])[:, 6:].argmax(1) == Ys[J]).float().mean().item())
        for it in range(4000):
            j = I[0][torch.randint(0, len(I[0]), (512,), device=DEV)]; z = net(X[j]); l = L.functional.cross_entropy(z[:, :6], Yc[j]) + L.functional.cross_entropy(z[:, 6:], Ys[j]); op.zero_grad(); l.backward(); op.step()
            if it % 250 == 249:
                net.eval()
                with torch.no_grad(): v = sum(ev(I[1])); t_ = ev(I[2])
                if v > best[0]: best = (v, t_)
                net.train()
    return best[1]
A_ = acc(np.c_[ctxt[fi], q]); B_ = acc(np.c_[ctxt[fi], q, LAT.astype(np.float32)]); res["identity"] = dict(positions_only=A_, with_latent=B_, reader="local 3x3 cells" if SP else "whole latent")
say(f"G0b identity ({res['identity']['reader']}): positions only colour {100*A_[0]:.0f}% shape {100*A_[1]:.0f}% | with latent colour {100*B_[0]:.0f}% shape {100*B_[1]:.0f}%")

# ---------- G0c / G2: 5-step forecasts read by the same readers ----------
g = dict(G0a=min(res["read"]["pusher"], res["read"]["object_map"]) >= .85, G0b=min(B_) >= .9)   # map, not sorted list: perfect state scores only .62-.74 on the list. G0b is a valid gate for spatial latents only (true state as a vector: 64/84%)
if m is not None:
    span = FS * (HIST + FUT); st = np.concatenate([off[e] + np.arange(0, ln[e] - span + 1, 10) for e in range(len(off))]); W = st[:, None] + FS * np.arange(HIST + FUT)
    blk = act[st[:, None] + np.arange(span)].reshape(len(st), HIST + FUT, FS * 2); W = W + n1   # rows of test_main in the joint arrays
    @torch.no_grad()
    def roll(B):
        out = []
        for i in range(0, len(W), 256):
            zz, aa = Zt[torch.tensor(W[i:i + 256, :HIST], device=DEV)].float(), m.action_encoder(torch.tensor(B[i:i + 256], device=DEV))
            for s in range(FUT): zz = torch.cat([zz, m.predict(zz[:, -HIST:], aa[:, s:s + HIST])[:, -1:]], 1)
            out.append(zz[:, -1].float())
        return torch.cat(out)
    now, fut = W[:, HIST - 1], W[:, -1]; mv = (np.linalg.norm(O[fut, :, 1:3] - O[now, :, 1:3], axis=-1) * pres[now]).max(1) > 5; tw = TE[now] & mv
    Rt, Rs = roll(blk), roll(blk[np.random.default_rng(1).permutation(len(blk))])
    def fc(read, Y):
        e = lambda X: ((read(X) - Y[fut]) ** 2).sum(1)[tw].mean(); en, et, es = e(Zt[torch.tensor(now, device=DEV)]), e(Rt), e(Rs)
        return dict(skill=float(1 - et / en), shuffled_skill=float(1 - es / en), true_vs_shuffled=float(1 - et / es))
    res["forecast"] = dict(windows=int(tw.sum()), object_map=fc(rM, Ymap), pusher=fc(rP, Yp), objects_sorted=fc(lambda X: rO(X) * Wo[fut], Yo * Wo))
    say("G0c/G2 forecast", json.dumps({k: ({kk: round(vv, 3) for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in res["forecast"].items()}))
    g.update(G0c=res["forecast"]["object_map"]["skill"] >= .6, G2=res["forecast"]["object_map"]["true_vs_shuffled"] >= .3)
res["gates"] = {k: bool(v) for k, v in g.items()}; json.dump(res, open(OUT, "w"), indent=1); say("gates", res["gates"]); say("G0 DONE")
