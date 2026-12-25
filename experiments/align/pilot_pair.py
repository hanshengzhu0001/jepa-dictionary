"""Week-1 pilot (ADR-0005): how aligned are two already-trained PushT world models?

Run in Colab from /content/le-wm after the reproduction notebook (needs its env and data):
  python /content/drive/MyDrive/jepa/experiments/align/pilot_pair.py \
      --a quentinll/lewm-pusht --b lewm_seed3072/weights_epoch_100.pt --n 4000

Both names are anything swm.wm.utils.load_pretrained accepts. Embeds the SAME n frames
(sampled from the PushT expert set) with both encoders, then reports CKA, mutual-kNN and
held-out R^2 vs number of anchors. NOT yet run on real data: check the h5 key printout first.
"""
import argparse, json, os, sys
import h5py, numpy as np, torch
import stable_pretraining as spt
import stable_worldmodel as swm
from torchvision.transforms import v2 as T

sys.path.insert(0, os.path.dirname(__file__))
from metrics import linear_cka, mutual_knn, anchor_curve

ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
ap.add_argument("--data", default="/content/swm/datasets/pusht_expert_train.h5")
ap.add_argument("--n", type=int, default=4000); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=None)
args = ap.parse_args()

tf = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True),
                T.Normalize(**spt.data.dataset_stats.ImageNet), T.Resize(224)])

with h5py.File(args.data, "r") as f:
    print("h5 keys:", list(f.keys()))
    px = f["pixels"]
    idx = np.sort(np.random.default_rng(args.seed).choice(len(px), args.n, replace=False))
    frames = px[idx]                                   # (n, H, W, C) uint8 expected
print("frames", frames.shape, frames.dtype)

@torch.no_grad()
def embed(name):
    m = swm.wm.utils.load_pretrained(name).cuda().eval()
    out = []
    for i in range(0, len(frames), 256):
        x = torch.stack([tf(fr) for fr in frames[i:i + 256]]).cuda()
        out.append(m.encode({"pixels": x[:, None]})["emb"][:, 0].float().cpu())
    return torch.cat(out).numpy()

A, B = embed(args.a), embed(args.b)
res = {"a": args.a, "b": args.b, "n": args.n,
       "cka": float(linear_cka(A, B)), "mutual_knn@10": float(mutual_knn(A[:2000], B[:2000])),
       "r2": {f"{k}@{n}": v for (k, n), v in anchor_curve(A, B).items()}}
print(json.dumps(res, indent=1))
if args.out:
    with open(args.out, "w") as f: json.dump(res, f, indent=1)
