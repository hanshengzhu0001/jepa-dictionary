"""E025 gates G0 and G2 for one world model, on test_main (scenes never used for training).
G0a read: ridge from the 192-d latent -> pusher xy and object xy (objects sorted by x; absent slots masked). R^2 on held-out scenes. Gate >= 0.85.
    Also an order-free version: soft 8x8 occupancy map of the objects.
G0b which object is which (E024 check 1b with the model latent as the feature): reader A sees true positions of everything + the query object's
    position; reader B also sees the latent. Gate: B colour and shape accuracy >= 90%.
G0c own 5-step forecast (frameskip 5, history 3, true actions), read out through the same ridge: skill = 1 - err(forecast)/err(nothing moves),
    on windows where an object moved > 5 px. Gate >= 60% for the object map.
G2  same forecast with action blocks shuffled across windows. Gate: true-action error at least 30% below shuffled.
Readers are fit on 70% of the test scenes, chosen on 15%, scored on the last 15% (split by scene).
usage: python e025_g0.py CKPT_DIR WEIGHTS OUT_JSON"""
import os, sys, json, time
import h5py, numpy as np, torch
import stable_pretraining as spt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
sys.path.insert(0, os.path.expanduser("~/projects/jepa/le-wm"))
GOLEWM = bool(os.environ.get("E025_GOLEWM"))   # GOLeWM checkpoint (arXiv 2611.41536): 192-px input, global 192-d latent, global predictor for forecasts
if GOLEWM: sys.path.insert(0, os.path.expanduser("~/projects/golewm"))
RS = (lambda x: torch.nn.functional.interpolate(x[:, 0], size=192, mode="bilinear", antialias=True)[:, None]) if GOLEWM else (lambda x: x)   # GOLeWM trains on 192 px (resize after normalising, as its transform does)
from hydra.utils import instantiate
from load_lewm import _remap

CK, WT, OUT = sys.argv[1:4]
DS = os.path.expanduser("~/jepa_data/datasets/" + os.environ.get("E025_DS", "e025")); DEV = "cuda"; FS, HIST, FUT = 5, 3, 5; t0 = time.time()
say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)

def load(ck, wt):
    m = instantiate(json.load(open(f"{ck}/config.json"))); sd = torch.load(f"{ck}/{wt}", map_location="cpu", weights_only=False)
    sd = {k: v for k, v in sd.items() if not k.startswith(("idm.", "idm_long.", "pdec.", "cf_adv."))}   # the action-guessing head is a training aid only
    m.load_state_dict(_remap(sd, m.state_dict().keys()), strict=True); m = m.to(DEV).eval()
    if GOLEWM: m.predict = m.predict_global   # forecasts in the same global latent the readers use
    return m
FE = os.environ.get("E025_FE")   # route 3: CK = fe_encode/fe_train dir; latents of test_main precomputed by the frozen encoder (test.npy), WT = pred.pt
if FE:
    from fe_common import FEPredictor
    _ck = torch.load(f"{CK}/{WT}", map_location="cpu", weights_only=True); m = FEPredictor(c=_ck.get("c", 64)).to(DEV).eval(); m.load_state_dict(_ck["state_dict"])
else:
    m = load(CK, WT)

with h5py.File(f"{DS}/D1.h5") as f: A1 = f["action"][:]
ok = ~np.isnan(A1).any(1); amu, asd = A1[ok].mean(0), A1[ok].std(0)          # same z-scoring as training data
f = h5py.File(f"{DS}/test_main.h5"); S, act, ep, off, ln = f["state"][:], f["action"][:], f["episode_idx"][:], f["ep_offset"][:], f["ep_len"][:]
act = np.nan_to_num((act - amu) / asd).astype(np.float32); N = len(S)

mu = torch.tensor(spt.data.dataset_stats.ImageNet["mean"]).view(3, 1, 1).to(DEV); sd = torch.tensor(spt.data.dataset_stats.ImageNet["std"]).view(3, 1, 1).to(DEV)
Z = np.load(f"{CK}/test.npy").astype(np.float32) if FE else np.zeros((N, 192), np.float32); assert len(Z) == N
with torch.no_grad():
  if not FE:
    for i in range(0, N, 256):
        x = torch.from_numpy(f["pixels"][i:i + 256]).to(DEV).permute(0, 3, 1, 2).float() / 255
        Z[i:i + 256] = m.encode({"pixels": RS(((x - mu) / sd)[:, None])})["emb"][:, 0].float().cpu().numpy()
say("encoded", N, "frames")

u = np.random.default_rng(0).permutation(np.unique(ep)); a, b = int(.7 * len(u)), int(.85 * len(u)); TR, VA, TE = [np.isin(ep, k) for k in (u[:a], u[a:b], u[b:])]
P, O = S[:, :2], S[:, 2:38].reshape(-1, 6, 6); Zn = S[:, 38:].reshape(-1, 2, 3); pres = O[..., 0] > 0; nrm = lambda v: v / 256 - 1
o = np.argsort(np.where(pres, O[..., 1], 1e4), 1); Os = np.take_along_axis(O, o[..., None], 1); prs = Os[..., 0] > 0
def omap(xy, w, K=8):
    c = (np.arange(K) + .5) * 512 / K; g = np.exp(-((xy[..., 0, None] - c) / (512 / K)) ** 2 / 2)[..., None, :] * np.exp(-((xy[..., 1, None] - c) / (512 / K)) ** 2 / 2)[..., :, None]
    return (g * w[..., None, None]).sum(1).reshape(len(xy), -1)
Ymap = omap(O[..., 1:3], pres * 1.).astype(np.float32)

def ridge(X, Y, W=None):
    """fit on TR, choose lambda on VA (masked squared error), return predictor"""
    W = np.ones_like(Y) if W is None else W; mx, my = X[TR].mean(0), (Y[TR] * W[TR]).sum(0) / W[TR].sum(0).clip(1); Xc = X[TR] - mx; C = Xc.T @ Xc; best = None
    for lam in (1e-4, 1e-3, 1e-2, 1e-1):
        B = np.linalg.solve(C + lam * np.trace(C) / X.shape[1] * np.eye(X.shape[1]), Xc.T @ ((Y[TR] - my) * W[TR]))   # absent slots pulled to the mean
        e = (((X[VA] - mx) @ B + my - Y[VA]) ** 2 * W[VA]).sum()
        if best is None or e < best[0]: best = (e, B)
    return lambda Q: (Q - mx) @ best[1] + my
def r2(pred, Y, W, k): W = W[k]; my = (Y[k] * W).sum(0) / W.sum(0).clip(1); return float(1 - ((pred[k] - Y[k]) ** 2 * W).sum() / ((Y[k] - my) ** 2 * W).sum())
Zd = Z.astype(np.float64)
rP = ridge(Zd, nrm(P)); Yo = nrm(Os[..., 1:3]).reshape(N, -1); Wo = np.repeat(prs, 2, 1) * 1.; rO = ridge(Zd, Yo, Wo); rM = ridge(Zd, Ymap)
res = dict(ckpt=CK, weights=WT, read=dict(pusher=r2(rP(Zd), nrm(P), np.ones((N, 2)), TE), objects_sorted=r2(rO(Zd), Yo, Wo, TE), object_map=r2(rM(Zd), Ymap, np.ones_like(Ymap), TE)))
say("G0a read R2", {k: round(v, 3) for k, v in res["read"].items()})

# G0b: which object is which, every 5th frame
k5 = np.arange(N) % 5 == 0; fi, si = np.nonzero(pres & k5[:, None])
ctxt = np.concatenate([nrm(P), prs * 1., (nrm(Os[..., 1:3]) * prs[..., None]).reshape(N, -1), nrm(np.sort(Zn[..., :2], 1)).reshape(N, -1)], 1).astype(np.float32)
q = nrm(O[fi, si, 1:3]).astype(np.float32); yc, ys = O[fi, si, 5].astype(int), O[fi, si, 4].astype(int)
def acc(X):
    X = torch.tensor(X, device=DEV); mx, sx = X[TR[fi]].mean(0), X[TR[fi]].std(0) + 1e-4; X = (X - mx) / sx; best = (-1, None); L = torch.nn
    Yc, Ys = torch.tensor(yc, device=DEV), torch.tensor(ys, device=DEV); I = [torch.tensor(np.nonzero(k[fi])[0], device=DEV) for k in (TR, VA, TE)]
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
A_ = acc(np.c_[ctxt[fi], q]); B_ = acc(np.c_[ctxt[fi], q, Z[fi]]); res["identity"] = dict(positions_only=A_, with_latent=B_)
say(f"G0b identity: positions only colour {100*A_[0]:.0f}% shape {100*A_[1]:.0f}% | with latent colour {100*B_[0]:.0f}% shape {100*B_[1]:.0f}%")

# G0c / G2: 5-step forecasts. Window = frames s, s+5, ..., s+35 inside one episode; block j = actions of frames s+5j .. s+5j+4
span = FS * (HIST + FUT); st = np.concatenate([off[e] + np.arange(0, ln[e] - span + 1, 10) for e in range(len(off))]); W = st[:, None] + FS * np.arange(HIST + FUT)
blk = act[st[:, None] + np.arange(span)].reshape(len(st), HIST + FUT, FS * 2)
@torch.no_grad()
def roll(B):
    z = torch.tensor(Z[W[:, :HIST]], device=DEV); out = []
    for i in range(0, len(z), 512):
        zz, aa = z[i:i + 512], m.action_encoder(torch.tensor(B[i:i + 512], device=DEV))
        for s in range(FUT): zz = torch.cat([zz, m.predict(zz[:, -HIST:], aa[:, s:s + HIST])[:, -1:]], 1)
        out.append(zz[:, -1].cpu().numpy())
    return np.concatenate(out).astype(np.float64)
now, fut = W[:, HIST - 1], W[:, -1]; mv = (np.linalg.norm(O[fut, :, 1:3] - O[now, :, 1:3], axis=-1) * pres[now]).max(1) > 5; tw = TE[now] & mv
Rt, Rs = roll(blk), roll(blk[np.random.default_rng(1).permutation(len(blk))])
def fc(read, Y):
    e = lambda X: ((read(X) - Y[fut]) ** 2).sum(1)[tw].mean(); en, et, es = e(Zd[now]), e(Rt), e(Rs)
    return dict(skill=float(1 - et / en), shuffled_skill=float(1 - es / en), true_vs_shuffled=float(1 - et / es))
res["forecast"] = dict(windows=int(tw.sum()), of_test=int(TE[now].sum()), object_map=fc(rM, Ymap), pusher=fc(rP, nrm(P)), latent=fc(lambda X: X, Zd))
say("G0c/G2 forecast", json.dumps(res["forecast"]))
g = dict(G0a=min(res["read"]["pusher"], res["read"]["objects_sorted"]) >= .85, G0b=min(B_) >= .9, G0c=res["forecast"]["object_map"]["skill"] >= .6, G2=res["forecast"]["object_map"]["true_vs_shuffled"] >= .3)
res["gates"] = {k: bool(v) for k, v in g.items()}; json.dump(res, open(OUT, "w"), indent=1); say("gates", res["gates"]); say("G0 DONE")
