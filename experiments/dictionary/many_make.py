"""E025 data: full episodes of the many-object world (v2) in the PushT h5 layout used by the LeWM loader.
usage: MW_VERSION=2 many_make.py OUT.h5 main|heldout|twins N_EPISODES SEED [workers]
keys: pixels (uint8), action (2), proprio (pusher x, y, vx, vy), state (44), episode_idx, step_idx, ep_len, ep_offset"""
import os, sys, numpy as np, h5py; from multiprocessing import Pool
assert os.environ.get("MW_VERSION") in ("2", "3", "4"), "E025 uses world v2, v3 or v4"
import many_world as M; import cv2; cv2.setNumThreads(1)
out, kind, n, sd = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); W = int(sys.argv[5]) if len(sys.argv) > 5 else 10; L = 120; T = n * L
with Pool(W) as pool, h5py.File(out + ".part", "w") as h:
    px = h.create_dataset("pixels", (T, 224, 224, 3), "u1", chunks=(1, 224, 224, 3), compression="lzf")
    D = {k: h.create_dataset(k, (T, d), "f4") for k, d in (("action", 2), ("proprio", 4), ("state", 44))}
    h["episode_idx"] = np.repeat(np.arange(n), L); h["step_idx"] = np.tile(np.arange(L), n); h["ep_len"] = np.full(n, L, np.int32); h["ep_offset"] = np.arange(n, dtype=np.int64) * L
    h.attrs.update(kind=kind, seed=sd, world_version=int(os.environ["MW_VERSION"]), episode_len=L)
    for i, (F, S, A, R) in enumerate(pool.imap(M.episode, [(sd + k, kind, L) for k in range(n)], 4)):
        a = slice(i * L, (i + 1) * L); px[a] = F; D["state"][a] = S; D["action"][a] = A; D["proprio"][a] = R
        if i % 500 == 499: print(f"{kind} {i + 1}/{n}", flush=True)
os.replace(out + ".part", out); print("saved", out, T, "frames")
