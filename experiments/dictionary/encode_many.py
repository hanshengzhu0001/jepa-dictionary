"""E014: many more UNMATCHED frames (650 per demonstration, all 185), encoded by each brain. Which side may use a frame is decided later by demonstration family.
Usage: encode_many.py <out.npz> name=ckptdir[:file] ..."""
import os, sys, h5py, hdf5plugin, numpy as np, torch
from encode_pair import *
f = h5py.File(f"{ROOT}/datasets/pusht_expert_train.h5", "r"); off, ln = f["ep_offset"][:], f["ep_len"][:]; S = f["state"][:]
_, fam = np.unique(np.round(S[off][:, 2:5], 3), axis=0, return_inverse=True); fam = fam.ravel(); assert fam.max() == 184
rng = np.random.default_rng(1414); idx, fm = [], []
for d in range(185): e = rng.choice(np.nonzero(fam == d)[0], 650); idx.append(off[e] + (rng.random(650) * ln[e]).astype(int)); fm.append(np.full(650, d))
idx, fm = np.concatenate(idx), np.concatenate(fm); u, k = np.unique(idx, return_index=True); idx, fm = u, fm[k]
mu = torch.tensor(spt.data.dataset_stats.ImageNet["mean"]).view(3, 1, 1).cuda(); sd = torch.tensor(spt.data.dataset_stats.ImageNet["std"]).view(3, 1, 1).cuda(); ms = {}
for a in sys.argv[2:]: n, c = a.split("="); c, _, w = c.partition(":"); ms[n] = load_lewm(f"{ROOT}/checkpoints/{c}", *([w] if w else [])).cuda().eval()
Z = {k: np.zeros((len(idx), 192), np.float32) for k in ms}; px = f["pixels"]
with torch.no_grad():
    for i in range(0, len(idx), 64):
        x = torch.from_numpy(np.stack([px[j] for j in idx[i:i + 64]])).cuda().permute(0, 3, 1, 2).float() / 255; x = ((x - mu) / sd)[:, None]
        for k, m in ms.items(): Z[k][i:i + 64] = m.encode({"pixels": x})["emb"][:, 0].float().cpu().numpy()
        if i % 12800 == 0: print(i, len(idx), flush=True)
np.savez(sys.argv[1], state=S[idx], fam=fm, idx=idx, **Z); print("saved", len(idx))
