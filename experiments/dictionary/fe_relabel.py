"""E029: the same training frames and latents, actions rewritten as the arm's joint commands. usage: fe_relabel.py BASE_DIR OUT_DIR  (latents, PCA, test frames and pool are links)"""
import os, sys, h5py, numpy as np, arm_ctrl as C
B, O = map(os.path.abspath, sys.argv[1:3]); os.makedirs(O, exist_ok=True)
with h5py.File(os.path.expanduser("~/jepa_data/datasets/e025v3/D1.h5")) as f: A, P = f["action"][:], f["state"][:, :2]
ok = ~np.isnan(A).any(1); U = np.full(A.shape, np.nan); U[ok] = C.to_u(P[ok], A[ok]); print("commands inside [-1, 1]: %.4f, largest %.2f" % ((np.abs(U[ok]) <= 1).all(1).mean(), np.abs(U[ok]).max()), "round trip error", np.abs(C.to_a(P[ok], U[ok]) - A[ok])[(np.abs(U[ok]) <= 1).all(1)].max())
print("how much a table action explains a joint command, one fixed linear map: R2 %.3f" % (1 - (np.linalg.lstsq(A[ok], U[ok], rcond=None)[1] / ((U[ok] - U[ok].mean(0)) ** 2).sum(0)).mean()))
m = dict(np.load(f"{B}/d1_meta.npz")); amu, asd = U[ok].mean(0), U[ok].std(0); Z = np.nan_to_num((U - amu) / asd).astype(np.float32); act = np.stack([Z[m["idx"] + k] for k in range(5)], 1).reshape(len(m["idx"]), 10); m.update(act=act, amu=amu, asd=asd); np.savez(f"{O}/d1_meta.npz", **m)
for n in ("d1.npy", "test.npy", "pca.npz", "pool.npy"): os.path.lexists(f"{O}/{n}") or os.symlink(f"{B}/{n}", f"{O}/{n}")
print("RELABEL DONE", act.shape)
