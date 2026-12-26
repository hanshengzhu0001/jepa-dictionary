"""Route 3 encoding: frozen encoder -> 8x8x1024 patch grid -> PCA 64 channels (fit once on D1 frames) -> standardised fp16 latents.
usage: fe_encode.py dinov3|vjepa21 OUT_DIR [N_EPISODES_D1] [PCA_CHANNELS=64]
Writes OUT_DIR/pca.npz, d1.npy (every 5th frame of the first N_EPISODES_D1 episodes of D1) + d1_meta.npz (episode, z-scored 5-step action block),
and test.npy (every frame of test_main, as e025_g0.py reads it)."""
import os, sys, numpy as np, torch, h5py
import torch.nn.functional as F
enc, out = sys.argv[1:3]; NE = int(sys.argv[3]) if len(sys.argv) > 3 else 4000; CH = int(sys.argv[4]) if len(sys.argv) > 4 else 64; os.makedirs(out, exist_ok=True)
code = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libero_encode.py")).read(); a = code.index("import os"); b = code.index("@torch.no_grad()")
sys.argv = ["x", enc, "/tmp"]; OUT = out; exec(code[a:b]); out = OUT   # the borrowed code re-reads sys.argv into enc, out               # same encoder loading, input size and normalisation as E021/E024
DS = os.path.expanduser("~/jepa_data/datasets/" + os.environ.get("E025_DS", "e025v3")); C = CH

@torch.no_grad()
def grid(px):   # uint8 (n, 224, 224, 3) -> (n, 1024, 8, 8) float32
    from fe_view import warp   # FE_CAM=tilt: second camera; unset = original view
    x = warp(torch.from_numpy(px).cuda().permute(0, 3, 1, 2).float() / 255)
    with torch.autocast("cuda", torch.bfloat16): t = f((F.interpolate(x, (SZ, SZ), mode="bicubic", antialias=True).clamp(0, 1) - MU) / SD)
    t = t[-1] if isinstance(t, (list, tuple)) else t; g = int(round(t.shape[1] ** .5)); assert g * g == t.shape[1]
    return F.adaptive_avg_pool2d(t.float().transpose(1, 2).reshape(len(t), -1, g, g), 8)

def run(h, idx, dst, P):   # encode frames idx of h5 file h into memmap dst (n, 4096) fp16
    Z = np.lib.format.open_memmap(dst, "w+", np.float16, (len(idx), C * 64))
    for i in range(0, len(idx), 32):
        q = idx[i:i + 32]; g = grid(h["pixels"][q[0]:q[-1] + 1] if q[-1] - q[0] == len(q) - 1 else np.stack([h["pixels"][j] for j in q]))   # contiguous -> one slice
        z = (torch.einsum("nchw,ck->nkhw", g - P["mu"][None, :, None, None], P["W"]) - P["m"][None, :, None, None]) / P["s"][None, :, None, None]
        Z[i:i + len(z)] = z.reshape(len(z), -1).half().cpu().numpy()
        if i % 6400 == 0: print(enc, dst, i, len(idx), flush=True)
    Z.flush()

with h5py.File(f"{DS}/{os.environ.get('E025_TRAIN', 'D1')}.h5") as d:   # D2 = different-data model: its own PCA, action scaling and frames (files keep the d1 names)
    off, ln, A = d["ep_offset"][:], d["ep_len"][:], d["action"][:]
    ok = ~np.isnan(A).any(1); amu, asd = A[ok].mean(0), A[ok].std(0); A = np.nan_to_num((A - amu) / asd).astype(np.float32)   # same z-scoring as e025_g0
    idx = np.concatenate([o + np.arange(0, l - 4, 5) for o, l in zip(off[:NE], ln[:NE])]); epi = np.concatenate([np.full(len(np.arange(0, l - 4, 5)), e) for e, l in enumerate(ln[:NE])])
    if not os.path.exists(f"{out}/pca.npz"):   # PCA on 2,000 frames spread over the D1 subset (128,000 patch vectors)
        s = np.sort(np.random.default_rng(0).choice(idx, 2000, replace=False)); X = torch.cat([grid(np.stack([d["pixels"][j] for j in s[i:i + 32]])) for i in range(0, 2000, 32)])
        X = X.permute(0, 2, 3, 1).reshape(-1, X.shape[1]).double(); mu = X.mean(0); ev, V = torch.linalg.eigh(((X - mu).T @ (X - mu)) / len(X))
        W = V[:, ev.argsort(descending=True)[:C]]; pr = (X - mu) @ W
        np.savez(f"{out}/pca.npz", mu=mu.float().cpu().numpy(), W=W.float().cpu().numpy(), m=pr.mean(0).float().cpu().numpy(), s=pr.std(0).float().cpu().numpy(),
                 var_kept=float(ev.sort(descending=True).values[:C].sum() / ev.sum()))
        print("pca var kept", float(ev.sort(descending=True).values[:C].sum() / ev.sum()), flush=True)
    P = {k: torch.tensor(v).cuda() for k, v in np.load(f"{out}/pca.npz").items() if k != "var_kept"}
    blk = np.stack([A[idx + k] for k in range(5)], 1).reshape(len(idx), 10)      # block j = actions of frames t..t+4, flattened (x0,y0,x1,y1,...) as in e025_g0
    np.savez(f"{out}/d1_meta.npz", idx=idx, ep=epi, act=blk, amu=amu, asd=asd)
    if not os.path.exists(f"{out}/test.npy"):
        with h5py.File(f"{DS}/test_main.h5") as t: run(t, np.arange(len(t["pixels"])), f"{out}/test.npy", P)
    run(d, idx, f"{out}/d1.npy", P)
print("FE ENCODE DONE", enc, flush=True)
