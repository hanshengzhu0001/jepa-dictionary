"""Pilot P2' (ADR-0005, revised 2026-12-17): zero-training alignment pilot + E002a.

The released baseline suite (Drive) is 404, so P2' compares encoders we can get for free,
all on the SAME PushT frames:
  lewm      released LeWM PushT encoder (quentinll/lewm-pusht), projector output (192-d)
  lewm_rand same architecture, random init (control: architecture prior alone)
  dinov2_s  facebook/dinov2-small CLS (= DINO-WM's frozen encoder family)
  dinov2_b  facebook/dinov2-base CLS
  pix_pca   raw pixels 64x64 -> PCA 192 (control: no learning)
E002a: linear dynamics z_{t+5} ~ A z_t + B a_{t:t+5} in LeWM latent space; R^2 and the
controllability spectrum (how many latent directions actions can steer).
CPU only, so it never slows the GPU training run.
"""
import json, os, sys, time
import h5py, hdf5plugin, numpy as np, torch
import stable_pretraining as spt, stable_worldmodel as swm
from torchvision.transforms import v2 as T

sys.path.insert(0, os.path.dirname(__file__))
from metrics import linear_cka, mutual_knn, anchor_curve
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from load_lewm import load_lewm

torch.set_num_threads(int(os.environ.get("THREADS", 4)))
N = int(os.environ.get("N", 3000)); NT = int(os.environ.get("NT", 6000)); FS = 5
OUT = os.environ.get("OUT", os.path.expanduser("~/jepa_data/results/p2"))
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)
f = h5py.File(os.path.expanduser("~/jepa_data/datasets/pusht_expert_train.h5"), "r")
px, act, ep_off, ep_len = f["pixels"], f["action"], f["ep_offset"][:], f["ep_len"][:]

# --- sample frames (sorted indices for fast h5 reads) ---
idx = np.sort(rng.choice(len(px), N, replace=False))
frames = np.stack([px[i] for i in idx])
# --- sample transitions t -> t+FS within one episode ---
eps = rng.choice(len(ep_len), NT)
t0 = np.array([ep_off[e] + rng.integers(0, ep_len[e] - FS) for e in eps])
order = np.argsort(t0); t0 = t0[order]
fr0 = np.stack([px[i] for i in t0]); fr1 = np.stack([px[i + FS] for i in t0])
a_blk = np.stack([act[i:i + FS].reshape(-1) for i in t0])           # (NT, 10)
a_blk = np.nan_to_num(a_blk)
print("loaded", frames.shape, fr0.shape, a_blk.shape, flush=True)

norm = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True),
                  T.Normalize(**spt.data.dataset_stats.ImageNet), T.Resize(224)])

@torch.no_grad()
def run(fn, X, bs=64):
    return torch.cat([fn(torch.stack([norm(x) for x in X[i:i + bs]])) for i in range(0, len(X), bs)]).float().numpy()

lewm = load_lewm("quentinll/lewm-pusht")
torch.manual_seed(0)
lewm_rand = load_lewm("quentinll/lewm-pusht")
for m in lewm_rand.modules():
    if hasattr(m, "reset_parameters"): m.reset_parameters()
enc = lambda m: (lambda x: m.encode({"pixels": x[:, None]})["emb"][:, 0])
from transformers import AutoModel
dino = {k: AutoModel.from_pretrained(f"facebook/dinov2-{k}").eval() for k in ["small", "base"]}
dfn = lambda m: (lambda x: m(pixel_values=x).last_hidden_state[:, 0])

cache = f"{OUT}/embeddings.npz"
E = dict(np.load(cache)) if os.path.exists(cache) else {}
E.pop("idx", None)
for name, fn in [("lewm", enc(lewm)), ("lewm_rand", enc(lewm_rand)),
                 ("dinov2_s", dfn(dino["small"])), ("dinov2_b", dfn(dino["base"]))]:
    if name in E: continue
    t = time.time(); E[name] = run(fn, frames); print(name, E[name].shape, f"{time.time()-t:.0f}s", flush=True)
    np.savez_compressed(cache, idx=idx, **E)
small = torch.nn.functional.interpolate(torch.from_numpy(frames).permute(0, 3, 1, 2).float(), 64).reshape(N, -1).numpy()
small -= small.mean(0); u, s, vt = np.linalg.svd(small, full_matrices=False); E["pix_pca"] = small @ vt[:192].T

names = list(E); res = {"N": N, "pairs": {}}
for i, a in enumerate(names):
    for b in names[i + 1:]:
        r = {"cka": float(linear_cka(E[a], E[b])), "mknn10": float(mutual_knn(E[a][:2000], E[b][:2000])),
             **{f"{k}@{n}": v for (k, n), v in anchor_curve(E[a], E[b], anchors=(16, 64, 256, 1024)).items()}}
        res["pairs"][f"{a}|{b}"] = r; print(a, b, {k: round(v, 3) for k, v in r.items()}, flush=True)

# --- E002a: linear dynamics in LeWM latent space ---
Z0, Z1 = run(enc(lewm), fr0), run(enc(lewm), fr1)
n_tr = int(0.8 * NT)
X = np.hstack([Z0, a_blk, np.ones((NT, 1))])
W, *_ = np.linalg.lstsq(X[:n_tr], Z1[:n_tr], rcond=None)
pred = X[n_tr:] @ W
r2 = 1 - ((pred - Z1[n_tr:]) ** 2).sum() / ((Z1[n_tr:] - Z1[n_tr:].mean(0)) ** 2).sum()
r2_copy = 1 - ((Z0[n_tr:] - Z1[n_tr:]) ** 2).sum() / ((Z1[n_tr:] - Z1[n_tr:].mean(0)) ** 2).sum()
d = Z0.shape[1]; A, B = W[:d].T, W[d:d + a_blk.shape[1]].T
C, M = [], B
for _ in range(d):
    C.append(M); M = A @ M
    if np.linalg.norm(M) < 1e-8 * np.linalg.norm(B): break
sv = np.linalg.svd(np.hstack(C), compute_uv=False); sv = sv / sv[0]
res["E002a"] = {"heldout_r2_linear": float(r2), "heldout_r2_copy_last": float(r2_copy),
                "A_spectral_radius": float(np.abs(np.linalg.eigvals(A)).max()),
                "ctrl_rank@1e-2": int((sv > 1e-2).sum()), "ctrl_rank@1e-3": int((sv > 1e-3).sum()),
                "ctrl_sv_head": [float(x) for x in sv[:40]]}
print("E002a", {k: v for k, v in res["E002a"].items() if k != "ctrl_sv_head"}, flush=True)
np.savez_compressed(f"{OUT}/embeddings.npz", idx=idx, **E)
json.dump(res, open(f"{OUT}/results.json", "w"), indent=1)
print("saved", OUT)
