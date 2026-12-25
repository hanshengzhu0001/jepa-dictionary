"""More training scenes for one model: latents of a second training file (same encoder, SAME PCA) appended after the first. usage: fe_merge.py FE_A FE_B OUT
Rows 0..len(A)-1 stay A's (the readers use them). Action blocks of B are rescaled to A's action scaling. pca / test / pool are A's."""
import os, sys, numpy as np
A, B, O = [os.path.abspath(p) for p in sys.argv[1:4]]; os.makedirs(O, exist_ok=True)
pa, pb = np.load(f"{A}/pca.npz"), np.load(f"{B}/pca.npz"); assert np.array_equal(pa["W"], pb["W"]) and np.array_equal(pa["s"], pb["s"]), "different PCA"
a, b = np.load(f"{A}/d1_meta.npz"), np.load(f"{B}/d1_meta.npz"); r = lambda v: np.tile(v, 5)
act = ((b["act"] * r(b["asd"]) + r(b["amu"]) - r(a["amu"])) / r(a["asd"])).astype(np.float32)
np.savez(f"{O}/d1_meta.npz", idx=np.r_[a["idx"], b["idx"]], ep=np.r_[a["ep"], b["ep"] + a["ep"].max() + 1], act=np.r_[a["act"], act], amu=a["amu"], asd=a["asd"])
za, zb = [np.load(f"{d}/d1.npy", mmap_mode="r") for d in (A, B)]; Z = np.lib.format.open_memmap(f"{O}/d1.npy", "w+", np.float16, (len(za) + len(zb), za.shape[1]))
for s, z in ((0, za), (len(za), zb)):
    for i in range(0, len(z), 8000): c = z[i:i + 8000]; Z[s + i:s + i + len(c)] = c
Z.flush()
for n in ("pca.npz", "test.npy", "pool.npy"): os.path.lexists(f"{O}/{n}") or os.symlink(f"{A}/{n}", f"{O}/{n}")
print("MERGED", Z.shape, flush=True)
