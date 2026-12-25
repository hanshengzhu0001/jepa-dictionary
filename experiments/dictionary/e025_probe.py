"""E025: are positions in the latent but not linearly? Linear (ridge) vs small MLP reader, same split as e025_g0.py.
Targets: pusher xy; objects xy sorted by x (absent slots masked); 8x8 object map. R^2 on held-out scenes.
usage: E025_DS=e025v3 python e025_probe.py CKPT_DIR WEIGHTS"""
import os, sys, json
import h5py, numpy as np, torch
import stable_pretraining as spt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
sys.path.insert(0, os.path.expanduser("~/projects/jepa/le-wm"))
from hydra.utils import instantiate
from load_lewm import _remap
CK, WT = sys.argv[1:3]; DEV = "cuda"; DS = os.path.expanduser("~/jepa_data/datasets/" + os.environ.get("E025_DS", "e025v3"))
m = instantiate(json.load(open(f"{CK}/config.json"))); sd = {k: v for k, v in torch.load(f"{CK}/{WT}", map_location="cpu", weights_only=False).items() if not k.startswith(("idm.", "idm_long.", "pdec.", "cf_adv."))}
m.load_state_dict(_remap(sd, m.state_dict().keys()), strict=True); m = m.to(DEV).eval()
f = h5py.File(f"{DS}/test_main.h5"); S, ep = f["state"][:], f["episode_idx"][:]; N = len(S)
mu = torch.tensor(spt.data.dataset_stats.ImageNet["mean"]).view(3, 1, 1).to(DEV); sdv = torch.tensor(spt.data.dataset_stats.ImageNet["std"]).view(3, 1, 1).to(DEV)
Z = np.zeros((N, 192), np.float32)
with torch.no_grad():
    for i in range(0, N, 256):
        x = torch.from_numpy(f["pixels"][i:i + 256]).to(DEV).permute(0, 3, 1, 2).float() / 255
        Z[i:i + 256] = m.encode({"pixels": ((x - mu) / sdv)[:, None]})["emb"][:, 0].float().cpu().numpy()
u = np.random.default_rng(0).permutation(np.unique(ep)); a, b = int(.7 * len(u)), int(.85 * len(u)); TR, VA, TE = [np.isin(ep, k) for k in (u[:a], u[a:b], u[b:])]
O = S[:, 2:38].reshape(-1, 6, 6); pres = O[..., 0] > 0; nrm = lambda v: v / 256 - 1
o = np.argsort(np.where(pres, O[..., 1], 1e4), 1); Os = np.take_along_axis(O, o[..., None], 1); prs = Os[..., 0] > 0
def omap(xy, w, K=8):
    c = (np.arange(K) + .5) * 512 / K; g = np.exp(-((xy[..., 0, None] - c) / (512 / K)) ** 2 / 2)[..., None, :] * np.exp(-((xy[..., 1, None] - c) / (512 / K)) ** 2 / 2)[..., :, None]
    return (g * w[..., None, None]).sum(1).reshape(len(xy), -1)
T = {"pusher": (nrm(S[:, :2]), np.ones((N, 2))), "objects_sorted": (nrm(Os[..., 1:3]).reshape(N, -1), np.repeat(prs, 2, 1) * 1.), "object_map": (omap(O[..., 1:3], pres * 1.), None)}
def r2(p, Y, W, k): W = np.ones_like(Y) if W is None else W; W = W[k]; my = (Y[k] * W).sum(0) / W.sum(0).clip(1); return float(1 - ((p[k] - Y[k]) ** 2 * W).sum() / ((Y[k] - my) ** 2 * W).sum())
X = torch.tensor((Z - Z[TR].mean(0)) / (Z[TR].std(0) + 1e-6), device=DEV); res = {}
for nm, (Y, W) in T.items():
    Yt = torch.tensor(Y, device=DEV, dtype=torch.float32); Wt = torch.ones_like(Yt) if W is None else torch.tensor(W, device=DEV, dtype=torch.float32); out = {}
    for kind in ("linear", "mlp"):
        best = None
        for wd in (1e-4, 1e-2):
            torch.manual_seed(0); L = torch.nn
            net = L.Linear(192, Y.shape[1]) if kind == "linear" else L.Sequential(L.Linear(192, 512), L.SiLU(), L.Linear(512, 512), L.SiLU(), L.Linear(512, Y.shape[1]))
            net = net.to(DEV); op = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=wd); I = torch.tensor(np.nonzero(TR)[0], device=DEV)
            for it in range(6000):
                j = I[torch.randint(0, len(I), (1024,), device=DEV)]; l = ((net(X[j]) - Yt[j]) ** 2 * Wt[j]).mean(); op.zero_grad(); l.backward(); op.step()
            with torch.no_grad(): p = net(X).cpu().numpy()
            v = r2(p, Y, W, VA)
            if best is None or v > best[0]: best = (v, r2(p, Y, W, TE))
        out[kind] = round(best[1], 3)
    res[nm] = out; print(nm, out, flush=True)
json.dump(res, open(os.path.expanduser(f"~/jepa_data/results/e025/probe_{os.path.basename(CK)}.json"), "w"))
