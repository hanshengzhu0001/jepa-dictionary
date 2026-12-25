"""E010: (1) a never-used test set (1000 windows from episodes outside E006's 9048), for every brain given;
(2) anchor/probe/test latents + predictor weights for a new brain, on the SAME frames as E006.
Usage: encode_fresh.py <out.npz> name=ckptdir[:file] ..."""
import os, sys, h5py, hdf5plugin, numpy as np, torch
from encode_pair import *
f = h5py.File(f"{ROOT}/datasets/pusht_expert_train.h5", "r"); off, ln = f["ep_offset"][:], f["ep_len"][:]
act = f["action"][:]; ok = ~np.isnan(act).any(1); amu, asd = act[ok].mean(0), act[ok].std(0)
rng = np.random.default_rng(6); span = FS * (HIST + FUT); eps = rng.permutation(np.nonzero(ln > span)[0])   # same draw as E006
eA, eP, eT = eps[:NA], eps[NA:NA + NP], eps[NA + NP:NA + NP + NT]; one = lambda E: np.array([off[e] + rng.integers(0, ln[e]) for e in E])
iA, iP = one(eA), one(eP); win = lambda E, r: np.array([off[e] + r.integers(0, ln[e] - span + 1) for e in E])
t0 = win(eT, rng); eF = eps[NA + NP + NT:][:NT]; tF = win(eF, np.random.default_rng(10)); assert len(eF) == NT and not set(eF) & set(eps[:NA + NP + NT])
fr = lambda q: (q[:, None] + FS * np.arange(HIST + FUT)[None]).reshape(-1); idx = np.concatenate([iA, iP, fr(t0), fr(tF)]); S = f["state"][:][idx]
old = np.load(f"{OUT}/latents.npz"); assert np.allclose(old["state_anchor"], S[:NA]) and np.allclose(old["state_test"].reshape(-1, S.shape[1]), S[NA + NP:NA + NP + NT * 8])
blk = np.nan_to_num((act[tF[:, None] + np.arange(span)[None]] - amu) / asd).reshape(NT, HIST + FUT, FS * 2).astype(np.float32)
mu = torch.tensor(spt.data.dataset_stats.ImageNet["mean"]).view(3, 1, 1).cuda(); sd = torch.tensor(spt.data.dataset_stats.ImageNet["std"]).view(3, 1, 1).cuda()
ms = {}
for a in sys.argv[2:]:
    n, c = a.split("="); c, _, w = c.partition(":"); ms[n] = load_lewm(f"{ROOT}/checkpoints/{c}", *([w] if w else [])).cuda().eval()
    torch.save({k: v.cpu() for k, v in ms[n].state_dict().items() if k.split(".")[0] in ("predictor", "action_encoder", "pred_proj")}, f"{os.path.dirname(sys.argv[1])}/pred_{n}.pt")
Z = {k: np.zeros((len(idx), 192), np.float32) for k in ms}; order = np.argsort(idx); px = f["pixels"]
with torch.no_grad():
    for i in range(0, len(order), 64):
        o = order[i:i + 64]; x = torch.from_numpy(np.stack([px[j] for j in idx[o]])).cuda().permute(0, 3, 1, 2).float() / 255; x = ((x - mu) / sd)[:, None]
        for k, m in ms.items(): Z[k][o] = m.encode({"pixels": x})["emb"][:, 0].float().cpu().numpy()
        if i % 6400 == 0: print(i, len(order), flush=True)
out = {"blocks_fresh": blk, "state_fresh": S[-NT * 8:].reshape(NT, 8, -1)}
for k, z in Z.items():
    out |= {f"{k}_anchor": z[:NA], f"{k}_probe": z[NA:NA + NP], f"{k}_test": z[NA + NP:NA + NP + NT * 8].reshape(NT, 8, -1), f"{k}_fresh": z[-NT * 8:].reshape(NT, 8, -1)}
    if f"{k}_anchor" in old: print(k, "max diff vs E006 cache", np.abs(old[f"{k}_anchor"] - z[:NA]).max())
np.savez(sys.argv[1], **out); print("saved")
