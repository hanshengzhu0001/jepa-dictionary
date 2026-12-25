"""Strongest picture baseline across cameras (2026-12-25): the sender's tilted 224-px picture, straightened to the receiver's view with the TRUE table geometry, encoded by the receiver. No translator.
Works only because this world is flat (a homography); needs the geometry. usage: FE_CAM=tilt fe_straight.py RECEIVER_DIR TAG -> RECEIVER_DIR/xl_TAG/straight.npy (score with fe_msg.py eval)"""
import os, sys, numpy as np, torch, h5py; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); R, TAG = sys.argv[1:3]; O = f"{R}/xl_{TAG}"; os.makedirs(O, exist_ok=True); enc = os.path.basename(R.rstrip("/")).split("_")[0]
from fe_msg import windows; import fe_view as V; assert V.CAM == "tilt"
P = {k: torch.tensor(v).cuda() for k, v in np.load(f"{R}/pca.npz").items() if k != "var_kept"}; lib = open(f"{HERE}/libero_encode.py").read(); sys.argv = ["x", enc, "/tmp"]; TO, RD = O, R; exec(lib[lib.index("import os"):lib.index("@torch.no_grad()")])
import torch.nn.functional as F
c = (np.arange(224) + .5) * 512 / 224; G = torch.tensor(V._ap(V.H, np.stack(np.meshgrid(c, c), -1)) / 256 - 1, dtype=torch.float32, device="cuda")[None]
s = open(f"{HERE}/fe_encode.py").read(); s = s[s.index("@torch.no_grad()\ndef grid"):s.index("def run(")]; k = "x = warp(torch.from_numpy(px).cuda().permute(0, 3, 1, 2).float() / 255)"; assert k in s
exec(s.replace(k, k + '; x = (x * 255).round() / 255; x = F.grid_sample(x, G.expand(len(x), -1, -1, -1), mode="bicubic", padding_mode="border", align_corners=False).clamp(0, 1); LAST.append(x[0].cpu())')); LAST = []
fr = windows()[:, :3].ravel(); q, inv = np.unique(fr, return_inverse=True); Z = []
with h5py.File(os.path.expanduser("~/jepa_data/datasets/e025v3/test_main.h5")) as h:
    for i in range(0, len(q), 32):
        px = np.stack([h["pixels"][j] for j in q[i:i + 32]]); g_ = grid(px); Z.append(((torch.einsum("nchw,ck->nkhw", g_ - P["mu"][None, :, None, None], P["W"]) - P["m"][None, :, None, None]) / P["s"][None, :, None, None]).reshape(len(g_), -1).half().cpu().numpy())
        if i == 0: print("straightened vs original picture, mean abs difference", float((LAST[0] - torch.from_numpy(px[0]).permute(2, 0, 1) / 255).abs().mean()), flush=True); 
Z = np.concatenate(Z); np.save(f"{TO}/straight.npy", Z[inv]); np.save(f"{TO}/mean.npy", np.broadcast_to(np.load(f"{RD}/pool.npy").astype(np.float32).mean(0), (len(fr), 16384)).astype(np.float16)); print("STRAIGHT DONE", len(q), flush=True)
