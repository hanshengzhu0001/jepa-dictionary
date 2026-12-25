"""E021 step 1: frozen-encoder latents (4x4 pooled patch grid) and simulator state, for LIBERO scenes and for Cube (control).
usage: libero_encode.py dinov3|vjepa21 OUTDIR"""
import os, sys, glob, re, h5py, numpy as np, torch
import torch.nn.functional as F, xml.etree.ElementTree as ET
try: import hdf5plugin
except ImportError: pass
enc, out = sys.argv[1:3]; R = os.path.expanduser("~/jepa_data"); E = f"{R}/checkpoints/encoders"; os.makedirs(out, exist_ok=True)
MU, SD = [torch.tensor(v).view(1, 3, 1, 1).cuda() for v in ([.485, .456, .406], [.229, .224, .225])]
if enc == "dinov3":
    import timm; from safetensors.torch import load_file
    m = timm.create_model("vit_large_patch16_dinov3", pretrained=False, num_classes=0); m.load_state_dict(load_file(f"{E}/dinov3_vitl16/model.safetensors")); SZ = 256
    f = lambda x: m.forward_features(x)[:, m.num_prefix_tokens:]
else:
    sys.path.insert(0, f"{E}/vjepa2_repo"); from src.hub import backbones as B
    m, _ = B.vjepa2_1_vit_large_384(pretrained=False); sd = torch.load(f"{E}/vjepa2_1_vitl_dist_vitG_384.pt", map_location="cpu", weights_only=True)
    print(m.load_state_dict({a.replace("module.", "").replace("backbone.", ""): b for a, b in sd["ema_encoder"].items()}, strict=True)); SZ = 384
    f = lambda x: m(x[:, :, None])  # single image through the image tokenizer
m = m.cuda().eval()
@torch.no_grad()
def encode(im):
    Z = []
    for i in range(0, len(im), 32):
        x = torch.from_numpy(np.ascontiguousarray(im[i:i + 32])).cuda().permute(0, 3, 1, 2).float() / 255
        with torch.autocast("cuda", torch.bfloat16): t = f((F.interpolate(x, (SZ, SZ), mode="bicubic", antialias=True).clamp(0, 1) - MU) / SD)
        t = t[-1] if isinstance(t, (list, tuple)) else t; n = int(round(t.shape[1] ** .5)); assert n * n == t.shape[1], t.shape
        Z.append(F.adaptive_avg_pool2d(t.float().transpose(1, 2).reshape(len(t), -1, n, n), 4).flatten(1).half().cpu().numpy())
    return np.concatenate(Z)
def joints(xml):
    """(name, type) of every joint in qpos order"""
    return [(j.get("name"), "free" if j.tag == "freejoint" else j.get("type", "hinge")) for j in ET.fromstring(xml).find("worldbody").iter() if j.tag in ("joint", "freejoint")]
for sc in ("KITCHEN_SCENE4", "LIVING_ROOM_SCENE2", "STUDY_SCENE1"):
    Z, S, O, D, names, ref, n = [], [], [], [], [], None, 0
    for p in sorted(glob.glob(f"{R}/datasets/libero/libero_90/{sc}_*.hdf5")):
        with h5py.File(p, "r") as h:
            for d in sorted(h["data"], key=lambda s: int(s.split("_")[1])):
                g = h["data"][d]; j = joints(g.attrs["model_file"]); ref = ref or j; assert j == ref, (p, d, "joint order differs")
                o = g["obs"]; t = np.arange(0, len(o["agentview_rgb"]), 4); Z.append(encode(o["agentview_rgb"][:][t])); S.append(g["states"][:][t]); O.append(np.c_[o["ee_pos"][:][t], o["ee_ori"][:][t], o["gripper_states"][:][t]]); D.append(np.full(len(t), n)); names.append(os.path.basename(p)); n += 1
    np.savez(f"{out}/{enc}_{sc}.npz", Z=np.concatenate(Z), S=np.concatenate(S), O=np.concatenate(O), demo=np.concatenate(D), task=names, jn=[a for a, _ in ref], jt=[b for _, b in ref]); print(sc, n, "demonstrations", sum(map(len, Z)), "frames", S[0].shape, "state", flush=True)
q = np.load(f"{R}/results/cube_latents.npz"); r = np.random.default_rng(0); e = r.permutation(8000)[:2400]; keep = np.isin(q["ep"], e); idx, ep = q["idx"][keep], q["ep"][keep]
with h5py.File(f"{R}/datasets/ogbench/cube_single_expert.h5", "r") as h:
    im = np.stack([h["pixels"][i] for i in idx]); g = lambda k: h[k][:][idx]; y = lambda a: np.c_[np.sin(a), np.cos(a)]
    b, by, p, py, go = g("privileged_block_0_pos"), y(g("privileged_block_0_yaw")[:, 0]), g("proprio_effector_pos"), y(g("proprio_effector_yaw")[:, 0]), g("proprio_gripper_opening"); jp = g("proprio_joint_pos"); bq = g("privileged_block_0_quat")
np.savez(f"{out}/{enc}_CUBE.npz", Z=encode(im), short=np.c_[b, p, py, go], full=np.c_[b, by, p, py, go, np.sin(jp), np.cos(jp), bq], demo=ep); print("CUBE", len(idx), flush=True)
