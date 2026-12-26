"""E030: BridgeData V2 frames -> the same 8x8x256 latents as in the simulated world (same encoders, own PCA per model, fitted on that model's own training frames).
usage: bridge_encode.py frames                 : pictures of the shared pool (3,600 moments) and the test windows (8 frames, one every 0.4 s, up to 2 per episode) -> pool.npz, test.npz (CPU)
       bridge_encode.py dinov3|vjepa21         : training frames of that model (every 2nd frame = 0.4 s) -> ~/jepa_data/fe/{enc}_bridge/{d1.npy, d1_meta.npz, pca.npz}, then pool.npy and test.npy
Action block of one step (10 numbers, z-scored): summed xyz and rotation over the 2 frames, both gripper commands, 2 zeros. Labels: robot state (gripper xyz, rotation, opening)."""
import os, sys, cv2, numpy as np, pandas as pd; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); B = os.path.expanduser("~/jepa_data/bridge"); mode = sys.argv[1]
BR2 = bool(os.environ.get("BR2"))   # second attempt (2026-12-25): bridge_more.py files are ADDED. Old latents, PCA and action scaling stay; new test files -> test2.npz; output {enc}_bridge2
def eps():   # old episodes first, so their row numbers stay valid
    q = [pd.read_parquet(f"{B}/episodes.parquet")] + ([pd.read_parquet(f"{B}/more.parquet")] if BR2 else []); d = pd.concat(q, ignore_index=True); return d, len(q[0]) if BR2 else 0
E, N0 = eps(); T = pd.read_parquet(f"{B}/raw/data_000.parquet", columns=["observation.state", "action", "episode_index"])
if E.row.max() + 60 > len(T): T = pd.concat([T, pd.read_parquet(f"{B}/raw/data_001.parquet", columns=T.columns.tolist())], ignore_index=True)
assert (T.episode_index.values[E.row] == E.ep.values).all() and (T.episode_index.values[E.row + E.len - 1] == E.ep.values).all(), "rows and episodes do not match"
def video(c, f, want):   # frames `want` (sorted) of one file, 224 x 224 RGB, in order
    cap = cv2.VideoCapture(f"{B}/raw/v_{c:03d}_{f:03d}.mp4"); i = -1
    for w in want:
        while i < w: assert cap.grab(), (c, f, w); i += 1
        yield cv2.cvtColor(cv2.resize(cap.retrieve()[1], (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
def table(e, t):   # state and action block at episode row e, frame offsets t
    r = E.row.values[e][:, None] + t; S = np.stack(T["observation.state"].values[r.ravel()]).reshape(*r.shape, -1); a, b = [np.stack(T["action"].values[np.minimum(r + k, (E.row + E.len - 1).values[e][:, None]).ravel()]).reshape(*r.shape, 7) for k in (0, 1)]
    return S.astype(np.float32), np.concatenate([a[..., :6] + b[..., :6], a[..., 6:], b[..., 6:], np.zeros((*r.shape, 2))], -1)
def grab(e, t):   # pictures (len(e), t.shape[1], 224, 224, 3)
    out = np.zeros((*t.shape, 224, 224, 3), np.uint8); g = np.round(E.t0.values[e] * 5).astype(int)[:, None] + t
    for (c, f) in sorted(set(zip(E.chunk[e], E.file[e]))): i, j = np.nonzero(np.broadcast_to(((E.chunk.values[e] == c) & (E.file.values[e] == f))[:, None], t.shape)); o = np.argsort(g[i, j], kind="stable"); [out.__setitem__((i[k], j[k]), im) for k, im in zip(o, video(c, f, g[i, j][o]))]
    return out
if mode == "frames":
    if BR2:
        r = np.random.default_rng(33); p = np.nonzero(E.split == "test2")[0]; e, s = map(np.array, zip(*[(i, x) for i, n in zip(p, E.len[p]) for x in (r.choice(n - 15 + 1, min(2, 1 + (n >= 30)), replace=False))])); t = s[:, None] + 2 * np.arange(8); S, A = table(e, t); E.to_parquet(f"{B}/episodes2.parquet"); np.savez(f"{B}/test2.part.npz", px=grab(e, t), e=e, t=t, S=S, A=A.astype(np.float32)); os.replace(f"{B}/test2.part.npz", f"{B}/test2.npz"); print("FRAMES2 DONE: test2", len(e), "windows from", len(set(e)), "episodes", flush=True); sys.exit()
    r = np.random.default_rng(31); p = np.nonzero(E.split == "pool")[0]; q = np.concatenate([np.stack([np.full(n, i), np.arange(n)], 1) for i, n in zip(p, E.len[p])]); q = q[r.permutation(len(q))[:3600]]; np.savez(f"{B}/pool.part.npz", px=grab(q[:, 0], q[:, 1:])[:, 0], e=q[:, 0], t=q[:, 1], S=table(q[:, 0], q[:, 1:])[0][:, 0])
    p = np.nonzero(E.split == "test")[0]; e, s = map(np.array, zip(*[(i, x) for i, n in zip(p, E.len[p]) for x in (r.choice(n - 15 + 1, min(2, 1 + (n >= 30)), replace=False))])); t = s[:, None] + 2 * np.arange(8); S, A = table(e, t); np.savez(f"{B}/test.part.npz", px=grab(e, t), e=e, t=t, S=S, A=A.astype(np.float32)); [os.replace(f"{B}/{x}.part.npz", f"{B}/{x}.npz") for x in ("pool", "test")]; print("FRAMES DONE: pool", len(q), "moments from", len(set(q[:, 0])), "episodes; test", len(e), "windows from", len(set(e)), "episodes", flush=True); sys.exit()
import torch; torch.set_grad_enabled(False); O = os.path.expanduser(f"~/jepa_data/fe/{mode}_bridge"); os.makedirs(O, exist_ok=True); lib = open(f"{HERE}/libero_encode.py").read(); code = open(f"{HERE}/fe_encode.py").read(); enc = mode; sys.argv = ["x", enc, "/tmp"]; exec(lib[lib.index("import os"):lib.index("@torch.no_grad()")]); exec(code[code.index("@torch.no_grad()\ndef grid"):code.index("def run(")]); O = O1 = os.path.expanduser(f"~/jepa_data/fe/{mode}_bridge"); B = os.path.expanduser("~/jepa_data/bridge")
if BR2: O = O1 + "2"; os.makedirs(O, exist_ok=True); [os.path.lexists(f"{O}/{x}") or os.symlink(f"{O1}/{x}", f"{O}/{x}") for x in ("pca.npz", "pool.npy")]
E, N0 = eps()   # the borrowed code overwrote these names
me = E[(E.split == dict(dinov3="D", vjepa21="V")[mode]) & (E.index >= N0)].sort_values(["chunk", "file", "t0"]).index.values; ph = np.random.default_rng(32).integers(0, 2, len(E)); fr = [(i, np.arange(ph[i], E.len[i], 2)) for i in me]; ep = np.concatenate([np.full(len(t), k) for k, (_, t) in enumerate(fr)]); ei, ti = np.concatenate([np.full(len(t), i) for i, t in fr]), np.concatenate([t for _, t in fr])
S, A = table(ei, ti[:, None]); S, A = S[:, 0], A[:, 0]; amu, asd = A.mean(0), A.std(0); asd[asd < 1e-6] = 1; N = len(ep)
if BR2: m1 = dict(np.load(f"{O1}/d1_meta.npz")); amu, asd = m1["amu"], m1["asd"]; new = dict(ep=ep + m1["ep"].max() + 1, act=((A - amu) / asd).astype(np.float32), S=S, e=ei, t=ti); np.savez(f"{O}/d1_meta.npz", amu=amu, asd=asd, **{k: np.concatenate([m1[k], v]) for k, v in new.items()})
else: np.savez(f"{O}/d1_meta.npz", ep=ep, act=((A - amu) / asd).astype(np.float32), amu=amu, asd=asd, S=S, e=ei, t=ti)
print(mode, N, "training frames", len(me), "episodes", flush=True)
def stream(sel):   # yields (positions in sel, pictures) in batches of 32; sel sorted by file and time
    g = np.round(E.t0.values[ei[sel]] * 5).astype(int) + ti[sel]; key = E.chunk.values[ei[sel]] * 1000 + E.file.values[ei[sel]]
    for k in np.unique(key):
        w = np.nonzero(key == k)[0]; buf = []
        for n, im in enumerate(video(k // 1000, k % 1000, g[w])):
            buf.append(im)
            if len(buf) == 32 or n == len(w) - 1: yield w[n + 1 - len(buf):n + 1], np.stack(buf); buf = []
if not os.path.exists(f"{O}/pca.npz"):
    X = torch.cat([grid(p) for _, p in stream(np.sort(np.random.default_rng(0).choice(N, 2000, replace=False)))]); X = X.permute(0, 2, 3, 1).reshape(-1, X.shape[1]).double(); mu = X.mean(0); ev, V = torch.linalg.eigh(((X - mu).T @ (X - mu)) / len(X)); W = V[:, ev.argsort(descending=True)[:256]]; pr = (X - mu) @ W
    kept = float(ev.sort(descending=True).values[:256].sum() / ev.sum()); np.savez(f"{O}/pca.npz", mu=mu.float().cpu().numpy(), W=W.float().cpu().numpy(), m=pr.mean(0).float().cpu().numpy(), s=pr.std(0).float().cpu().numpy(), var_kept=kept); print("pca var kept", kept, flush=True); del X, pr
P = {k: torch.tensor(v).cuda() for k, v in np.load(f"{O}/pca.npz").items() if k != "var_kept"}; lat = lambda p: ((torch.einsum("nchw,ck->nkhw", grid(p) - P["mu"][None, :, None, None], P["W"]) - P["m"][None, :, None, None]) / P["s"][None, :, None, None]).flatten(1).half().cpu().numpy()
for n in (("test",) if BR2 else ("pool", "test")): x = np.load(f"{B}/{n}{'2' if BR2 else ''}.npz")["px"].reshape(-1, 224, 224, 3); np.save(f"{O}/{n}.npy", np.concatenate([lat(x[i:i + 32]) for i in range(0, len(x), 32)])); print(n, len(x), flush=True)
Z = np.lib.format.open_memmap(f"{O}/d1.part", "w+", np.float16, ((len(m1["ep"]) if BR2 else 0) + N, 16384)); n = 0; K0 = len(Z) - N
if BR2: Z[:K0] = np.load(f"{O1}/d1.npy", mmap_mode="r")
for w, p in stream(np.arange(N)):
    Z[K0 + w] = lat(p); n += len(w)
    if n % 6400 < 32: print(mode, n, N, flush=True)
Z.flush(); assert n == N; os.replace(f"{O}/d1.part", f"{O}/d1.npy"); print("BRIDGE ENCODE DONE", mode, flush=True)
