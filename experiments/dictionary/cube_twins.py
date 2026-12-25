"""Are Cube episodes near-copies of each other, as in PushT (185 demonstrations x 101 replays)?"""
import h5py, hdf5plugin, numpy as np, os
f = h5py.File(os.path.expanduser("~/jepa_data/datasets/ogbench/cube_single_expert.h5"), "r"); off, ln = f["ep_offset"][:], f["ep_len"][:]; n = len(off)
print("episodes", n, "lengths", ln.min(), ln.max()); q = f["qpos"][:]; blk, eff, act, tgt = f["privileged_block_0_pos"][:], f["proprio_effector_pos"][:], f["action"][:], f["privileged_target_block_pos"][:]; yaw = f["privileged_block_0_yaw"][:, 0]
for nm, v in (("start qpos", q[off]), ("start block", blk[off]), ("start effector", eff[off]), ("start target", tgt[off]), ("start block+target", np.c_[blk[off], tgt[off]])):
    for d in (2, 3, 4): print(f"{nm:20s} rounded {d} digits: {len(np.unique(np.round(v, d), axis=0))} unique of {n}")
T = np.arange(0, ln.min(), 10); tr = np.stack([np.concatenate([blk[off + k], eff[off + k]], 1) for k in T], 1); s = tr.reshape(n, -1) ; r = np.random.default_rng(0); i = r.permutation(n)[:1500]
D = np.sqrt(((s[i, None] - s[None, :].astype(np.float32)) ** 2).sum(-1) / (2 * len(T))) if n * len(i) < 2e6 else np.stack([np.sqrt(((s - s[k]) ** 2).sum(1) / (2 * len(T))) for k in i]); D[np.arange(len(i)), i] = 9
print("trajectory distance (m, rms): nearest other episode percentiles 0/1/5/50/95", np.round(np.percentile(D.min(1), [0, 1, 5, 50, 95]), 4), "typical pair", np.round(np.median(D), 4))
a0 = np.nan_to_num(np.stack([act[off + k] for k in range(40)], 1)).reshape(n, -1); z = (a0 - a0.mean(0)) / (a0.std(0) + 1e-9); C = np.stack([(z @ z[k]) / (np.linalg.norm(z, axis=1) * np.linalg.norm(z[k])) for k in i[:500]]); C[np.arange(500), i[:500]] = -1; print("first 40 actions, best correlation with another episode 50/95/100%", np.round(np.percentile(C.max(1), [50, 95, 100]), 3))
m = np.linalg.norm(blk[off + ln - 1] - blk[off], axis=1); path = np.array([np.linalg.norm(np.diff(blk[o:o + l], axis=0), axis=1).sum() for o, l in zip(off[:2000], ln[:2000])]); print("block moved start->end (m) median", np.round(np.median(m), 3), "episodes where target changes", np.mean([len(np.unique(np.round(tgt[o:o + l], 4), axis=0)) for o, l in zip(off[:300], ln[:300])]))
print("block range", blk.min(0).round(3), blk.max(0).round(3), "effector range", eff.min(0).round(3), eff.max(0).round(3)); d = np.linalg.norm(blk[None, off[:1], :] - blk[off][:, None], axis=-1)
# is an end of one episode the start of the next (one long recording)?
print("episode k end -> k+1 start, block distance median", np.round(np.median(np.linalg.norm(blk[off[1:]] - blk[off[:-1] + ln[:-1] - 1], axis=1)), 4))
