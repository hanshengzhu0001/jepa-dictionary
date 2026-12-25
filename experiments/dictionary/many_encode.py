"""E024: frozen-encoder latents of the many-object frames, 8x8 pooled patch grid (averages to the 4x4 grid of E021). usage: many_encode.py dinov3|vjepa21 IN.h5 OUT.npy [N]"""
import sys; enc, src, dst = sys.argv[1:4]; N = int(sys.argv[4]) if len(sys.argv) > 4 else None
code = open("libero_encode.py").read(); a = code.index("import os"); b = code.index("@torch.no_grad()"); sys.argv = ["x", enc, "/tmp"]
import torch; dev = "cuda" if torch.cuda.is_available() else "cpu"; exec(code[a:b].replace(".cuda()", ".to(dev)"))     # same loading, size and normalisation as E021
with h5py.File(src, "r") as h, torch.no_grad():
    n = N or len(h["pixels"]); Z = None
    for i in range(0, n, 32):
        x = torch.from_numpy(h["pixels"][i:min(i + 32, n)]).to(dev).permute(0, 3, 1, 2).float() / 255
        with torch.autocast(dev, torch.bfloat16): t = f((F.interpolate(x, (SZ, SZ), mode="bicubic", antialias=True).clamp(0, 1) - MU) / SD)
        t = t[-1] if isinstance(t, (list, tuple)) else t; g = int(round(t.shape[1] ** .5)); assert g * g == t.shape[1]
        z = F.adaptive_avg_pool2d(t.float().transpose(1, 2).reshape(len(t), -1, g, g), 8).half().cpu().numpy()
        if Z is None: Z = np.zeros((n, *z.shape[1:]), np.float16)
        Z[i:i + len(z)] = z
        if i % 3200 == 0: print(enc, i, n, flush=True)
np.save(dst, Z); print("saved", dst, Z.shape)
