"""Shared matched frames for translation (2026-12-24, E027). usage: [FE_CAM=tilt] fe_pool.py dinov3|vjepa21 FE_DIR
14,400 frames = 4 rounds x 3,600 scenes, one frame per scene and round, from D1 episodes 4000-7999: used by NO model for training (D1 models use 0-3999, D2 models use D2) and not in test_main.
Both robots see the same moments, each through its own camera and encoder. Writes FE_DIR/pool.npy (row k = the same moment for every model)."""
import os, sys, numpy as np, torch, h5py
enc, FE = sys.argv[1:3]; HERE = os.path.dirname(os.path.abspath(__file__)); N = int(os.environ.get("NF", 14400))
def rows():
    with h5py.File(os.path.expanduser("~/jepa_data/datasets/e025v3/D1.h5")) as h: off, ln = h["ep_offset"][:], h["ep_len"][:]
    r = np.random.default_rng(27); e = 4000 + r.permutation(4000)[:3600]; return np.concatenate([off[e] + r.integers(0, 24, 3600) * 5 for _ in range(4)])[:N]
if __name__ == "__main__":
    P = {k: torch.tensor(v).cuda() for k, v in np.load(f"{FE}/pca.npz").items() if k != "var_kept"}; code = open(f"{HERE}/fe_encode.py").read(); lib = open(f"{HERE}/libero_encode.py").read()
    sys.argv = ["x", enc, "/tmp"]; exec(lib[lib.index("import os"):lib.index("@torch.no_grad()")]); exec(code[code.index("@torch.no_grad()\ndef grid"):code.index("def run(")])
    q, Z = rows(), []
    with h5py.File(os.path.expanduser("~/jepa_data/datasets/e025v3/D1.h5")) as h:
        for i in range(0, len(q), 32): g_ = grid(np.stack([h["pixels"][j] for j in q[i:i + 32]])); Z.append(((torch.einsum("nchw,ck->nkhw", g_ - P["mu"][None, :, None, None], P["W"]) - P["m"][None, :, None, None]) / P["s"][None, :, None, None]).reshape(len(g_), -1).half().cpu().numpy())
    np.save(f"{FE}/pool.npy", np.concatenate(Z)); print("POOL DONE", len(q), flush=True)
