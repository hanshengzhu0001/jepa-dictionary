"""E002b: is the true PushT state readable from the few action-steerable latent directions?

State layout (swm PushT env.py): [agent_x, agent_y, block_x, block_y, block_angle, agent_vx, agent_vy].
The angle is probed as (sin, cos). Steps:
 1. Encode 8000 transitions t -> t+5 with released LeWM. Fit global linear z' = Az + Ba + c (on train split).
 2. Controllable basis U_k = top-k left singular vectors of C = [B, AB, A^2B, ...].
 3. Linear-probe R^2 (held-out, ridge) for each state group from: U_k-projected latents (k = 1..32),
    top-k PCA directions of z (control: "just high-variance directions"), random k-dim subspaces
    (control), and the full 192-d latent (ceiling).
 4. Local version: refit B on transitions where the block moved (contact) vs did not.
CPU only.
"""
import json, os, sys
import h5py, hdf5plugin, numpy as np, torch
import stable_pretraining as spt
from torchvision.transforms import v2 as T

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from load_lewm import load_lewm

torch.set_num_threads(int(os.environ.get("THREADS", 4)))
NT, FS = int(os.environ.get("NT", 8000)), 5
OUT = os.path.expanduser("~/jepa_data/results/e002b"); os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(1)
f = h5py.File(os.path.expanduser("~/jepa_data/datasets/pusht_expert_train.h5"), "r")
ep_off, ep_len = f["ep_offset"][:], f["ep_len"][:]
eps = rng.choice(len(ep_len), NT)
t0 = np.sort(np.array([ep_off[e] + rng.integers(0, ep_len[e] - FS) for e in eps]))
fr0 = np.stack([f["pixels"][i] for i in t0]); fr1 = np.stack([f["pixels"][i + FS] for i in t0])
S0 = np.stack([f["state"][i] for i in t0]); S1 = np.stack([f["state"][i + FS] for i in t0])
Ablk = np.nan_to_num(np.stack([f["action"][i:i + FS].reshape(-1) for i in t0]))

cache = f"{OUT}/latents.npz"
if os.path.exists(cache):
    d = np.load(cache); Z0, Z1 = d["Z0"], d["Z1"]
else:
    m = load_lewm("quentinll/lewm-pusht")
    tf = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True),
                    T.Normalize(**spt.data.dataset_stats.ImageNet), T.Resize(224)])
    @torch.no_grad()
    def enc(X):
        return torch.cat([m.encode({"pixels": torch.stack([tf(x) for x in X[i:i+64]])[:, None]})["emb"][:, 0]
                          for i in range(0, len(X), 64)]).numpy()
    Z0, Z1 = enc(fr0), enc(fr1); np.savez_compressed(cache, Z0=Z0, Z1=Z1, t0=t0)
print("latents", Z0.shape, flush=True)

ntr = int(0.8 * NT); tr, te = slice(0, ntr), slice(ntr, None)
perm = rng.permutation(NT); Z0, Z1, S0, S1, Ablk = Z0[perm], Z1[perm], S0[perm], S1[perm], Ablk[perm]
d = Z0.shape[1]

def fit_dyn(mask):
    X = np.hstack([Z0[mask], Ablk[mask], np.ones((mask.sum(), 1))])
    W, *_ = np.linalg.lstsq(X, Z1[mask], rcond=None)
    return W[:d].T, W[d:d + Ablk.shape[1]].T

def ctrl_basis(A, B, kmax=64):
    C, M = [], B
    for _ in range(d):
        C.append(M); M = A @ M
    U, s, _ = np.linalg.svd(np.hstack(C), full_matrices=False)
    return U[:, :kmax], s / s[0]

def targets(S):
    return {"agent_pos": S[:, 0:2], "block_pos": S[:, 2:4],
            "block_angle": np.stack([np.sin(S[:, 4]), np.cos(S[:, 4])], 1), "agent_vel": S[:, 5:7]}

def probe_r2(F, Y, lam=1e-3):
    mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-8
    Ftr, Fte = (F[tr] - mu) / sd, (F[te] - mu) / sd
    Ftr = np.hstack([Ftr, np.ones((len(Ftr), 1))]); Fte = np.hstack([Fte, np.ones((len(Fte), 1))])
    W = np.linalg.solve(Ftr.T @ Ftr + lam * len(Ftr) * np.eye(Ftr.shape[1]), Ftr.T @ Y[tr])
    P = Fte @ W
    return float(1 - ((P - Y[te]) ** 2).sum() / ((Y[te] - Y[te].mean(0)) ** 2).sum())

all_tr = np.zeros(NT, bool); all_tr[:ntr] = True
A, B = fit_dyn(all_tr)
U, sv = ctrl_basis(A, B)
Zc = Z0 - Z0[tr].mean(0)
_, _, Vt = np.linalg.svd(Zc[tr], full_matrices=False)  # PCA directions
Y = targets(S0)
res = {"ctrl_sv": sv[:20].tolist(), "full": {k: probe_r2(Z0, v) for k, v in Y.items()}, "by_k": {}}
print("full-latent ceiling", {k: round(v, 3) for k, v in res["full"].items()}, flush=True)
for k in [1, 2, 4, 6, 8, 12, 16, 32]:
    row = {}
    for name, basis in [("ctrl", U[:, :k]), ("pca", Vt[:k].T)]:
        F = Zc @ basis
        row[name] = {t: probe_r2(F, v) for t, v in Y.items()}
    rnd = []
    for s in range(5):
        Q, _ = np.linalg.qr(np.random.default_rng(100 + s).standard_normal((d, k)))
        rnd.append({t: probe_r2(Zc @ Q, v) for t, v in Y.items()})
    row["random"] = {t: float(np.mean([r[t] for r in rnd])) for t in Y}
    res["by_k"][k] = row
    print(f"k={k:2d}", " | ".join(f"{n}: " + " ".join(f"{t[:9]}={row[n][t]:.2f}" for t in Y) for n in row), flush=True)

# local / contact-conditioned dynamics: did the block move during the 5-step block?
moved = np.linalg.norm(S1[:, 2:4] - S0[:, 2:4], axis=1) > 1.0
res["frac_contact"] = float(moved.mean())
for name, mask in [("contact", moved & all_tr), ("free", ~moved & all_tr)]:
    Ac, Bc = fit_dyn(mask)
    Uc, svc = ctrl_basis(Ac, Bc)
    res[f"{name}_ctrl_rank@1e-2"] = int((svc > 1e-2).sum())
    res[f"{name}_probe_k8"] = {t: probe_r2(Zc @ Uc[:, :8], v) for t, v in Y.items()}
    print(name, "n=", int(mask.sum()), "rank@1e-2=", res[f"{name}_ctrl_rank@1e-2"],
          {t: round(v, 2) for t, v in res[f"{name}_probe_k8"].items()}, flush=True)
json.dump(res, open(f"{OUT}/results.json", "w"), indent=1); print("saved", OUT)
