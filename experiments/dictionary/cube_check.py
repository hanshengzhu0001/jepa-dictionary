"""Phase 2 check: how much of the released Cube model's latent do hand-listed positions explain, versus PushT? Split by whole episodes."""
import os, sys, h5py, hdf5plugin, numpy as np, torch
from encode_pair import *
f = h5py.File(f"{ROOT}/datasets/ogbench/cube_single_expert.h5", "r"); off, ln = f["ep_offset"][:], f["ep_len"][:]; r = np.random.default_rng(0); E = r.permutation(len(off))[:8000]; idx = np.repeat(off[E], 5) + r.integers(0, 201, 40000); ep = np.repeat(np.arange(8000), 5); o = np.argsort(idx); idx, ep = idx[o], ep[o]; idx, k = np.unique(idx, return_index=True); ep = ep[k]
m = load_lewm(f"{ROOT}/checkpoints/models--quentinll--lewm-cube").cuda().eval(); mu = torch.tensor(spt.data.dataset_stats.ImageNet["mean"]).view(3, 1, 1).cuda(); sd = torch.tensor(spt.data.dataset_stats.ImageNet["std"]).view(3, 1, 1).cuda(); Z = []
with torch.no_grad():
    for i in range(0, len(idx), 64): x = torch.from_numpy(np.stack([f["pixels"][j] for j in idx[i:i + 64]])).cuda().permute(0, 3, 1, 2).float() / 255; Z.append(m.encode({"pixels": ((x - mu) / sd)[:, None]})["emb"][:, 0].float().cpu())
Z = torch.cat(Z).numpy(); g = lambda k: f[k][:][idx]; yaw = lambda y: np.c_[np.sin(y), np.cos(y)]; b, by, e, ey, go = g("privileged_block_0_pos"), g("privileged_block_0_yaw")[:, 0], g("proprio_effector_pos"), g("proprio_effector_yaw")[:, 0], g("proprio_gripper_opening"); jp = g("proprio_joint_pos"); q = g("privileged_block_0_quat")
np.savez(f"{ROOT}/results/cube_latents.npz", Z=Z, idx=idx, ep=ep); te = ep >= 7000; tr = ep < 6500; va = (ep >= 6500) & ~te
def nl(X, Y, lin=False):
    ms = lambda a: (a[tr].mean(0), a[tr].std(0) + 1e-6); (xm, xs), (ym, ys) = ms(X), ms(Y); T = lambda a, u, v: torch.tensor((a - u) / v, dtype=torch.float32).cuda(); x, y = T(X, xm, xs), T(Y, ym, ys); t_, v_, e_ = map(torch.tensor, (np.nonzero(tr)[0], np.nonzero(va)[0], np.nonzero(te)[0])); torch.manual_seed(0); h = 1024; n = (torch.nn.Linear(x.shape[1], y.shape[1]) if lin else torch.nn.Sequential(torch.nn.Linear(x.shape[1], h), torch.nn.SiLU(), torch.nn.Linear(h, h), torch.nn.SiLU(), torch.nn.Linear(h, y.shape[1]))).cuda(); op = torch.optim.AdamW(n.parameters(), 1e-3, weight_decay=1e-3); best = (9, None); S_ = 8000; sc = torch.optim.lr_scheduler.CosineAnnealingLR(op, S_)
    for k in range(S_):
        j = t_[torch.randint(0, len(t_), (512,))].cuda(); l = ((n(x[j]) - y[j]) ** 2).mean(); op.zero_grad(); l.backward(); op.step(); sc.step()
        if k % 250 == 249:
            with torch.no_grad(): v = ((n(x[v_.cuda()]) - y[v_.cuda()]) ** 2).mean().item()
            if v < best[0]: best = (v, {a: c.clone() for a, c in n.state_dict().items()})
    n.load_state_dict(best[1])
    with torch.no_grad(): P = n(x[e_.cuda()]).cpu().numpy() * ys + ym
    Yt = Y[te]; return 100 * (1 - ((P - Yt) ** 2).sum() / ((Yt - Yt.mean(0)) ** 2).sum())
L = {"block position only (3 numbers)": b, "block + yaw (4)": np.c_[b, yaw(by)], "block, gripper position (6)": np.c_[b, e], "block, gripper, both yaws, opening (9)": np.c_[b, yaw(by), e, yaw(ey), go], "everything: + joints, quaternion": np.c_[b, yaw(by), e, yaw(ey), go, np.sin(jp), np.cos(jp), q]}
for n_, X in L.items(): print(f"latent explained by {n_:42s} {nl(X, Z):.0f}%", flush=True)
for n_, Y in (("block position", b), ("block yaw", yaw(by)), ("gripper position", e), ("gripper yaw", yaw(ey)), ("gripper opening", go)): print(f"readable FROM the latent: {n_:18s} linear {nl(Z, Y, True):.0f}%  nonlinear {nl(Z, Y):.0f}%", flush=True)
