"""E025 deep diagnostic: WHAT does the latent encode about each scene, and how often do objects move?
usage: E025_DS=e025v3 python e025_diag.py CKPT_DIR WEIGHTS|random OUT_JSON
Reads (ridge, split by scene, 1 frame per 6 of test_main): pusher xy, object xy (sorted), object count, colour counts, shape counts,
zone xy, and a pixel baseline (32x32 grey). Also data stats on D1: how far objects move within windows and within whole episodes."""
import os, sys, json, h5py, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common")); sys.path.insert(0, os.path.expanduser("~/projects/jepa/le-wm"))
import stable_pretraining as spt; GOLEWM = bool(os.environ.get("E025_GOLEWM"))   # GOLeWM checkpoint (arXiv 2611.41536): 192-px input, global 192-d latent, global predictor for forecasts
if GOLEWM: sys.path.insert(0, os.path.expanduser("~/projects/golewm"))
RS = (lambda x: torch.nn.functional.interpolate(x[:, 0], size=192, mode="bilinear", antialias=True)[:, None]) if GOLEWM else (lambda x: x)   # GOLeWM trains on 192 px (resize after normalising, as its transform does)
from hydra.utils import instantiate; from load_lewm import _remap
CK, WT, OUT = sys.argv[1:4]; DS = os.path.expanduser("~/jepa_data/datasets/" + os.environ.get("E025_DS", "e025v3")); DEV = "cuda"
m = instantiate(json.load(open(f"{CK}/config.json")))
if WT != "random":
    sd = {k: v for k, v in torch.load(f"{CK}/{WT}", map_location="cpu", weights_only=False).items() if not k.startswith(("idm.", "idm_long.", "pdec.", "cf_adv."))}
    m.load_state_dict(_remap(sd, m.state_dict().keys()), strict=True)
m = m.to(DEV).eval(); res = {"weights": WT, "golewm": GOLEWM}
f = h5py.File(f"{DS}/test_main.h5"); ep_all = f["episode_idx"][:]; idx = np.arange(0, len(ep_all), 6)
S, ep = f["state"][:][idx], ep_all[idx]; px = np.stack([f["pixels"][i] for i in idx]); N = len(idx)
mu = torch.tensor(spt.data.dataset_stats.ImageNet["mean"]).view(3, 1, 1).to(DEV); sg = torch.tensor(spt.data.dataset_stats.ImageNet["std"]).view(3, 1, 1).to(DEV); Zl = []
VIEW = os.environ.get("E025_VIEW", "emb"); res["view"] = VIEW   # GOLeWM only: "slots" = all slots concatenated (as GOLeWM's own probe.py), not the pooled global latent
with torch.no_grad():
    for i in range(0, N, 128):
        x = torch.from_numpy(px[i:i + 128]).to(DEV).permute(0, 3, 1, 2).float() / 255
        Zl.append(m.encode({"pixels": RS(((x - mu) / sg)[:, None])})[VIEW][:, 0].flatten(1).float().cpu().numpy())
Z = np.concatenate(Zl).astype(np.float64)
G = torch.nn.functional.interpolate(torch.from_numpy(px).permute(0, 3, 1, 2).float().mean(1, keepdim=True), 32, mode="area").reshape(N, -1).numpy() / 255
u = np.random.default_rng(0).permutation(np.unique(ep)); a, b = int(.7 * len(u)), int(.85 * len(u)); TR, VA, TE = [np.isin(ep, k) for k in (u[:a], u[a:b], u[b:])]
def score(X, Y, W=None):
    W = np.ones_like(Y) if W is None else W; mx = X[TR].mean(0); my = (Y[TR] * W[TR]).sum(0) / W[TR].sum(0).clip(1); Xc = X[TR] - mx; C = Xc.T @ Xc; best = None
    for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1):
        B = np.linalg.solve(C + lam * np.trace(C) / X.shape[1] * np.eye(X.shape[1]), Xc.T @ ((Y[TR] - my) * W[TR]))
        e = (((X[VA] - mx) @ B + my - Y[VA]) ** 2 * W[VA]).sum()
        if best is None or e < best[0]: best = (e, B)
    p = (X[TE] - mx) @ best[1] + my; w = W[TE]; yt = Y[TE]; mt = (yt * w).sum(0) / w.sum(0).clip(1)
    return round(float(1 - ((p - yt) ** 2 * w).sum() / ((yt - mt) ** 2 * w).sum()), 3)
O = S[:, 2:38].reshape(-1, 6, 6); pres = O[..., 0] > 0; o = np.argsort(np.where(pres, O[..., 1], 1e4), 1); Os = np.take_along_axis(O, o[..., None], 1)
def omap(xy, w, K=8):   # order-free 8x8 soft occupancy map, as in e025_g0
    c = (np.arange(K) + .5) * 512 / K; g = np.exp(-((xy[..., 0, None] - c) / (512 / K)) ** 2 / 2)[..., None, :] * np.exp(-((xy[..., 1, None] - c) / (512 / K)) ** 2 / 2)[..., :, None]
    return (g * w[..., None, None]).sum(1).reshape(len(xy), -1)
T = {"pusher_xy": (S[:, :2], None), "objects_xy": (Os[..., 1:3].reshape(N, -1), np.repeat(Os[..., 0] > 0, 2, 1) * 1.),
     "object_count": (pres.sum(1, keepdims=True) * 1., None),
     "colour_counts": (np.stack([((O[..., 5] == c) & pres).sum(1) for c in range(int(O[..., 5].max()) + 1)], 1) * 1., None),
     "shape_counts": (np.stack([((O[..., 4] == s) & pres).sum(1) for s in range(int(O[..., 4].max()) + 1)], 1) * 1., None),
     "zones_xy(order-dependent)": (S[:, 38:].reshape(-1, 2, 3)[..., :2].reshape(N, -1), None),
     "object_map": (omap(O[..., 1:3], pres * 1.), None), "zone_map": (omap(S[:, 38:].reshape(-1, 2, 3)[..., :2], np.ones((N, 2))), None)}
for nm, X in (("latent", Z), ("pixels32", G)): res[nm] = {k: score(X, Y, W) for k, (Y, W) in T.items()}
# within-scene vs between-scene share of each target's variance (how "static" each thing is)
def share(Y):
    g = np.array([Y[ep == e].mean(0) for e in ep]); return round(float(((g - Y.mean(0)) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum()), 3)
res["between_scene_share"] = {"pusher_xy": share(S[:, :2]), "objects_xy(slot order)": share(O[..., 1:3].reshape(N, -1)), "latent": share(Z)}
with h5py.File(f"{DS}/D1.h5") as d:   # object motion over a training window (history 3 + 1 target = 4 latents x frameskip 5 = 15 steps apart)
    St, E = d["state"][:200000], d["episode_idx"][:200000]
    Ob = St[:, 2:38].reshape(-1, 6, 6); k = 15; same = E[k:] == E[:-k]; mv = np.linalg.norm(Ob[k:, :, 1:3] - Ob[:-k, :, 1:3], axis=-1) * (Ob[:-k, :, 0] > 0)
    mx = mv.max(1)[same]; res["D1_window_motion_px"] = {"frac_windows_any_object_moves>5px": round(float((mx > 5).mean()), 3), "frac>20px": round(float((mx > 20).mean()), 3), "median_max_move": round(float(np.median(mx)), 2)}
    tot = []
    for e in np.unique(E)[:-1]:
        q = Ob[E == e]; p = q[0, :, 0] > 0; tot.append(np.linalg.norm(q[-1, :, 1:3] - q[0, :, 1:3], axis=-1)[p].mean())
    res["D1_episode_object_displacement_px"] = {"median": round(float(np.median(tot)), 1), "p90": round(float(np.percentile(tot, 90)), 1)}
print(json.dumps(res, indent=1)); json.dump(res, open(OUT, "w"), indent=1)
