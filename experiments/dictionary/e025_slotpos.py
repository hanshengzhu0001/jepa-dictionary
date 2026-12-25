"""E025 order-free slot reader for GOLeWM: does each slot's attention mask sit on one object?
usage: E025_DS=e025v3 python e025_slotpos.py CKPT_DIR WEIGHTS OUT_JSON
Per frame (1 in 6 of test_main): mask centre of each of K slots -> one-to-one match (Hungarian, by distance) to the
true pusher + present objects. Image->sim coordinate orientation picked on train scenes; an affine calibration is
fitted on train scenes too, then everything is scored on held-out scenes (same 70/15/15 scene split as e025_diag).
Reports R2 of matched positions (objects, pusher), median error in sim px (frame is 512), share of objects 'found'
(matched slot within 40 px) and share of objects that share their nearest slot with another object."""
import os, sys, json, h5py, numpy as np, torch
try: import hdf5plugin   # PushT pixels use a compression filter
except ImportError: pass
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common")); sys.path.insert(0, os.path.expanduser("~/projects/jepa/le-wm")); sys.path.insert(0, os.path.expanduser("~/projects/golewm"))
import stable_pretraining as spt
from hydra.utils import instantiate; from load_lewm import _remap
CK, WT, OUT = sys.argv[1:4]; DS = os.path.expanduser("~/jepa_data/datasets/" + os.environ.get("E025_DS", "e025v3")); DEV = "cuda"
m = instantiate(json.load(open(f"{CK}/config.json")))
m.load_state_dict(_remap(torch.load(f"{CK}/{WT}", map_location="cpu", weights_only=True), m.state_dict().keys()), strict=True); m = m.to(DEV).eval()
PUSHT = bool(os.environ.get("E025_PUSHT"))   # positive control: GOLeWM's published PushT checkpoint on PushT (state: agent xy, block xy, angle)
if PUSHT:
    f = h5py.File(os.path.expanduser("~/jepa_data/datasets/pusht_expert_train.h5")); off, ln = f["ep_offset"][-400:], f["ep_len"][-400:]
    idx = np.concatenate([np.arange(o, o + l, 10) for o, l in zip(off, ln)]); ep = f["episode_idx"][idx]
else:
    f = h5py.File(f"{DS}/test_main.h5"); ep_all = f["episode_idx"][:]; idx = np.arange(0, len(ep_all), 6); ep = ep_all[idx]
S = np.stack([f["state"][i] for i in idx]) if PUSHT else f["state"][:][idx]; px = np.stack([f["pixels"][i] for i in idx]); N = len(idx)
mu = torch.tensor(spt.data.dataset_stats.ImageNet["mean"]).view(3, 1, 1).to(DEV); sg = torch.tensor(spt.data.dataset_stats.ImageNet["std"]).view(3, 1, 1).to(DEV)
C, M = [], []
with torch.no_grad():
    for i in range(0, N, 128):
        x = torch.from_numpy(px[i:i + 128]).to(DEV).permute(0, 3, 1, 2).float() / 255
        x = torch.nn.functional.interpolate((x - mu) / sg, size=192, mode="bilinear", antialias=True)[:, None]
        k0 = m.encode({"pixels": x})["slot_masks"][:, 0, :, 0].float()          # (B, K, h, w) attention over the feature grid
        M.append(k0.mean((-1, -2)).cpu().numpy()); k = k0 / k0.sum((-1, -2), keepdim=True).clamp_min(1e-8); h, w = k.shape[-2:]
        gy, gx = (torch.arange(h, device=DEV) + .5) / h, (torch.arange(w, device=DEV) + .5) / w
        C.append(torch.stack([(k.sum(-2) * gx).sum(-1), (k.sum(-1) * gy).sum(-1)], -1).cpu().numpy())   # (B, K, 2) in [0,1], (u, v)
C, M = np.concatenate(C).astype(np.float64), np.concatenate(M); K = C.shape[1]
u = np.random.default_rng(0).permutation(np.unique(ep)); a, b = int(.7 * len(u)), int(.85 * len(u)); TR, VA, TE = [np.isin(ep, q) for q in (u[:a], u[a:b], u[b:])]
O = np.c_[np.ones((N, 1)), S[:, 2:4], np.zeros((N, 3))].reshape(N, 1, 6) if PUSHT else S[:, 2:38].reshape(-1, 6, 6); pres = O[..., 0] > 0   # PushT: one "object" = the T block
ENT = np.concatenate([S[:, None, :2], O[..., 1:3]], 1); VAL = np.concatenate([np.ones((N, 1), bool), pres], 1)   # entity 0 = pusher
ORI = {"u,v": lambda c: c, "u,1-v": lambda c: np.stack([c[..., 0], 1 - c[..., 1]], -1), "v,u": lambda c: c[..., ::-1], "1-v,u": lambda c: np.stack([1 - c[..., 1], c[..., 0]], -1)}
def match(P):   # P (N, K, 2) slot positions in sim px -> matched slot position per entity (N, 7, 2)
    out = np.full(ENT.shape, np.nan)
    for n in range(N):
        e = np.where(VAL[n])[0]; d = np.linalg.norm(ENT[n, e, None] - P[n, None], axis=-1); r, c = linear_sum_assignment(d); out[n, e[r]] = P[n, c]
    return out
best = None
for nm, fn in ORI.items():
    P = fn(C) * 512; mt = match(P); err = np.nanmedian(np.linalg.norm(mt[TR] - ENT[TR], axis=-1)[VAL[TR]])
    if best is None or err < best[1]: best = (nm, err, P, mt)
ori, _, P, mt = best
A = np.c_[mt[TR][VAL[TR]], np.ones(VAL[TR].sum())]; Wc = np.linalg.lstsq(A, ENT[TR][VAL[TR]], rcond=None)[0]   # affine calibration on train scenes
mtc = match(np.c_[P.reshape(-1, 2), np.ones(N * K)].dot(Wc).reshape(N, K, 2))
def r2(p, y): return round(float(1 - ((p - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()), 3)
res = {"weights": WT, "pusht": PUSHT, "N": int(N), "K": K, "orientation": ori, "slot_mass_sorted_mean": np.sort(M, 1)[:, ::-1].mean(0).round(3).tolist()}
for tag, X in (("raw", mt), ("affine", mtc)):
    for nm, sl in (("pusher", np.s_[:, :1]), ("objects", np.s_[:, 1:])):
        v = VAL[TE][sl]; p, y = X[TE][sl][v], ENT[TE][sl][v]; e = np.linalg.norm(p - y, axis=-1)
        res[f"{tag}_{nm}"] = {"R2": r2(p, y), "median_err_px": round(float(np.median(e)), 1), "found<=40px": round(float((e <= 40).mean()), 3)}
Pc = np.c_[P.reshape(-1, 2), np.ones(N * K)].dot(Wc).reshape(N, K, 2); near = np.linalg.norm(O[..., None, 1:3] - Pc[:, None], axis=-1).argmin(-1)   # nearest slot per object
sh = [(np.sum(near[n, pres[n]] == near[n, j]) > 1) for n in np.where(TE)[0] for j in np.where(pres[n])[0]]
res["objects_sharing_nearest_slot"] = round(float(np.mean(sh)), 3)
print(json.dumps(res, indent=1)); json.dump(res, open(OUT, "w"), indent=1)
