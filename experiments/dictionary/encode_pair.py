"""E006 step 1: encode the same PushT frames with both brains and cache the latents.

Three episode-disjoint sets (no episode appears in two sets):
  anchor: 2048 single frames, used only to fit dictionaries
  probe:  6000 single frames, used only to fit each brain's state probe
  test:   1000 windows of 8 frames at stride 5 (3 history + 5 future) with their action blocks
"Held out" refers to dictionary and probes: both brains saw most episodes in their own training.
"""
import os, sys
import h5py, hdf5plugin, numpy as np, torch
import stable_pretraining as spt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
sys.path.insert(0, os.path.expanduser("~/projects/jepa/le-wm"))
from load_lewm import load_lewm

ROOT = os.path.expanduser("~/jepa_data")
OUT = f"{ROOT}/results/e006"; os.makedirs(OUT, exist_ok=True)
FS, HIST, FUT = 5, 3, 5
NA, NP, NT = 2048, 6000, 1000

def brains():
    ck = f"{ROOT}/checkpoints"
    ours = load_lewm(f"{ck}/lewm_seed3072", "weights_epoch_10.pt")
    rel = load_lewm(f"{ck}/models--quentinll--lewm-pusht")
    torch.manual_seed(0)
    untrained = load_lewm(f"{ck}/lewm_seed3072", "weights_epoch_10.pt")
    for m in untrained.modules():
        if hasattr(m, "reset_parameters"): m.reset_parameters()
    return {"ours": ours, "released": rel, "untrained": untrained}

def main():
    f = h5py.File(f"{ROOT}/datasets/pusht_expert_train.h5", "r")
    off, ln = f["ep_offset"][:], f["ep_len"][:]
    act = f["action"][:]; ok = ~np.isnan(act).any(1)
    amu, asd = act[ok].mean(0), act[ok].std(0)          # same z-scoring as training/eval
    rng = np.random.default_rng(6)
    span = FS * (HIST + FUT)
    eps = rng.permutation(np.nonzero(ln > span)[0])
    eA, eP, eT = eps[:NA], eps[NA:NA + NP], eps[NA + NP:NA + NP + NT]
    one = lambda E: np.array([off[e] + rng.integers(0, ln[e]) for e in E])
    iA, iP = one(eA), one(eP)
    t0 = np.array([off[e] + rng.integers(0, ln[e] - span + 1) for e in eT])
    iT = t0[:, None] + FS * np.arange(HIST + FUT)[None]
    idx = np.concatenate([iA, iP, iT.reshape(-1)])
    S = f["state"][:][idx]
    blocks = np.nan_to_num((act[t0[:, None] + np.arange(span)[None]] - amu) / asd)
    blocks = blocks.reshape(NT, HIST + FUT, FS * 2).astype(np.float32)

    ms = {k: m.cuda().eval() for k, m in brains().items()}
    mu = torch.tensor(spt.data.dataset_stats.ImageNet["mean"]).view(3, 1, 1).cuda()
    sd = torch.tensor(spt.data.dataset_stats.ImageNet["std"]).view(3, 1, 1).cuda()
    Z = {k: np.zeros((len(idx), 192), np.float32) for k in ms}
    order = np.argsort(idx); px = f["pixels"]
    with torch.no_grad():
        for i in range(0, len(order), 64):
            o = order[i:i + 64]
            x = torch.from_numpy(np.stack([px[j] for j in idx[o]])).cuda().permute(0, 3, 1, 2).float() / 255
            x = ((x - mu) / sd)[:, None]
            for k, m in ms.items(): Z[k][o] = m.encode({"pixels": x})["emb"][:, 0].float().cpu().numpy()
            if i % 3200 == 0: print(i, len(order), flush=True)
    sp = lambda X: {"anchor": X[:NA], "probe": X[NA:NA + NP], "test": X[NA + NP:].reshape(NT, HIST + FUT, -1)}
    out = {f"{k}_{s}": v for k in Z for s, v in sp(Z[k]).items()}
    out |= {f"state_{s}": v for s, v in sp(S).items()}
    np.savez(f"{OUT}/latents.npz", blocks=blocks, eA=eA, eP=eP, eT=eT, **out)
    print("saved")

if __name__ == "__main__": main()
