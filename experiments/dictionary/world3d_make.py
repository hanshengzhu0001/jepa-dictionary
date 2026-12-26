"""E031 data (2026-12-25), made on the laptop. world3d_make.py OUT.h5 KIND N SEED [WORKERS]
KIND: near | far (training scenes of one model: only its camera, wall in every second scene) | pool (one moment per wall-free scene, both cameras) | test (all scenes with wall, both cameras, visibility of every piece)
Every 5th of 120 steps is stored (24 frames, PNG): px_near / px_far, S (n, 24, 5, 6: present, x, y m, angle, kind, colour), tool, act (n, 24, 10 = the 5 actions after that frame), vis (n, 24, 5, 2)."""
import sys, time, numpy as np, h5py, cv2, mujoco; from multiprocessing import Pool; from world3d import World3D, visible
def one(q):
    sd, kind = q; g = np.random.default_rng(sd + 10 ** 7); w = World3D(sd, dict(pool=False, test=True).get(kind, sd % 2 == 0)); r = mujoco.Renderer(w.m, 224, 224); cams = dict(near=["near"], far=["far"]).get(kind, ["near", "far"]); v = None
    if kind == "test": v = mujoco.Renderer(w.m, 224, 224); v.enable_segmentation_rendering()
    P, S, T, A, U = {c: [] for c in cams}, [], [], np.zeros((120, 2), np.float32), []; pick = int(g.integers(3, 24)) if kind == "pool" else None; L = 120 if pick is None else pick * 5 + 1
    for t in range(L):
        if t % 5 == 0:
            q_ = w.state(); O = np.zeros((5, 6), np.float32); O[:, 4:] = -1
            for i in range(w.n): O[i] = 1, *q_[3 * i:3 * i + 2], q_[3 * i + 2] % (2 * np.pi), w.kind[i], w.col[i]
            S.append(O); T.append(q_[-2:])
            if pick is None or t == pick * 5:
                for c in cams: r.update_scene(w.d, c); P[c].append(cv2.imencode(".png", r.render()[..., ::-1])[1])
            if v is not None: u = np.zeros((5, 2), np.float32); u[:w.n] = np.stack([visible(w, v, c) for c in ("near", "far")], 1); U.append(u)
        A[t] = w.policy(); w.step(A[t])
    r.close(); v is not None and v.close(); k = slice(None) if pick is None else slice(-1, None)
    return P, np.array(S)[k], np.array(T, np.float32)[k], A.reshape(24, 10), np.array(U, np.float32)
if __name__ == "__main__":
    out, kind, n, s0 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); W = int(sys.argv[5]) if len(sys.argv) > 5 else 5; f = 1 if kind == "pool" else 24; t0 = time.time()
    with Pool(W, maxtasksperchild=100) as p, h5py.File(out + ".part", "w") as h:
        cams = dict(near=["near"], far=["far"]).get(kind, ["near", "far"]); X = {c: h.create_dataset("px_" + c, (n * f,), dtype=h5py.vlen_dtype(np.uint8)) for c in cams}; S = h.create_dataset("S", (n, f, 5, 6), "f4"); T = h.create_dataset("tool", (n, f, 2), "f4"); A = h.create_dataset("act", (n, 24, 10), "f4"); U = h.create_dataset("vis", (n, f, 5, 2), "f4") if kind == "test" else None; h.attrs.update(kind=kind, seed=s0)
        for i, (P, s, t, a, u) in enumerate(p.imap(one, [(s0 + k, kind) for k in range(n)], 4)):
            for c in cams:
                for j, b in enumerate(P[c]): X[c][i * f + j] = b.ravel()
            S[i], T[i], A[i] = s, t, a
            if U is not None: U[i] = np.nan_to_num(u)
            if i % 200 == 199: print(kind, i + 1, n, f"{time.time() - t0:.0f}s", flush=True)
    import os; os.replace(out + ".part", out); print("MADE", out, n, f"{time.time() - t0:.0f}s", f"{os.path.getsize(out) / 1e6:.0f} MB", flush=True)
