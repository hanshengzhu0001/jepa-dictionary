"""Is the timm DINOv3 ViT-L copy used in E021/E022 the same network as Meta's official release (Hugging Face transformers)?
Same 20 LIBERO frames, same preprocessing as libero_encode.py, fp32 on CPU. Pass: pooled 4x4 latents agree to cosine >= 0.999.
usage: dinov3_port_check.py OFFICIAL_DIR"""
import os, sys, glob, h5py, numpy as np, torch, torch.nn.functional as F
try: import hdf5plugin
except ImportError: pass
import timm; from safetensors.torch import load_file; from transformers import AutoModel
torch.set_num_threads(4); R = os.path.expanduser("~/jepa_data"); E = f"{R}/checkpoints/encoders"
t = timm.create_model("vit_large_patch16_dinov3", pretrained=False, num_classes=0); t.load_state_dict(load_file(f"{E}/dinov3_vitl16/model.safetensors")); t.eval()
o = AutoModel.from_pretrained(sys.argv[1], torch_dtype=torch.float32).eval()
ims = []
for p in sorted(glob.glob(f"{R}/datasets/libero/libero_90/KITCHEN_SCENE4_*.hdf5"))[:2]:
    with h5py.File(p, "r") as h:
        for d in ("demo_0", "demo_1"):
            a = h["data"][d]["obs"]["agentview_rgb"]; ims += [a[i] for i in np.linspace(0, len(a) - 1, 5).astype(int)]
x = torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2).float() / 255
MU, SD = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
x = (F.interpolate(x, (256, 256), mode="bicubic", antialias=True).clamp(0, 1) - MU) / SD
with torch.no_grad():
    a = t.forward_features(x)[:, t.num_prefix_tokens:]
    h = o(pixel_values=x).last_hidden_state; b = h[:, h.shape[1] - a.shape[1]:]
pool = lambda z: F.adaptive_avg_pool2d(z.transpose(1, 2).reshape(len(z), -1, 16, 16), 4).flatten(1)
cos = lambda u, v: F.cosine_similarity(u, v, dim=-1)
ct, cp = cos(a, b), cos(pool(a), pool(b))
print(f"frames {len(x)}  tokens timm {tuple(a.shape)} official {tuple(h.shape)}")
print(f"patch-token cosine  min {ct.min():.5f}  mean {ct.mean():.5f}")
print(f"pooled latent cosine min {cp.min():.5f}  mean {cp.mean():.5f}  max abs diff {(pool(a) - pool(b)).abs().max():.2e}")
print("PORT CHECK", "PASS" if cp.min() >= .999 else "FAIL")
