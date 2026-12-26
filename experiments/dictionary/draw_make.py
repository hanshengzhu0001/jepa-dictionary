"""E041 hard rival: the experienced sender DRAWS its forecast, squeezes the picture under LIM bytes, the receiver re-encodes it and repairs it with a clean-up network.
usage: draw_make.py SENDER RECEIVER LIM OUT_DIR   Decoder and clean-up network are fitted on the 14,400 normal-world pool frames (the message's dictionary got 3,600), scenes 3400+ held out.
Writes drawn.npy (1200 receiver latents, rows as in many_know.py), drawn_raw.npy (same, picture not squeezed), bytes.npy, look.png"""
import os, sys, time; SN, RN, LIM, OD = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]; HERE = os.path.dirname(os.path.abspath(__file__)); os.makedirs(OD, exist_ok=True); FE_ = os.path.expanduser("~/jepa_data/fe/"); import numpy as np, h5py, io
import multiprocessing as mp; s_ = open(f"{HERE}/fe_msg.py").read(); exec(s_[s_.index("def squeeze(a)"):s_.index("class Fix(")])
def sq(x): b = squeeze((x, LIM)); return (b[1], b[2]) if b else (np.full((224, 224, 3), 245, np.uint8), -1)
PL = mp.get_context("fork").Pool(5)   # before CUDA starts
import torch, torch.nn as L, torch.nn.functional as F; from fe_common import FEPredictor
exec(s_[s_.index("class Fix("):s_.index("def job(a)")]); fp = open(f"{HERE}/fe_pool.py").read(); N = 14400; exec(fp[fp.index("def rows()"):fp.index("if __name__")])
def encoder(enc):
    g = {"__name__": "enc", "os": os, "np": np, "torch": torch, "F": F}; lib = open(f"{HERE}/libero_encode.py").read(); code = open(f"{HERE}/fe_encode.py").read(); old = sys.argv; sys.argv = ["x", enc, "/tmp"]; exec(lib[lib.index("import os"):lib.index("@torch.no_grad()")], g); exec(code[code.index("@torch.no_grad()\ndef grid"):code.index("def run(")], g); sys.argv = old; P = {k: torch.tensor(v).cuda() for k, v in np.load(f"{FE_}{enc}_c256/pca.npz").items() if k != "var_kept"}
    return lambda px: torch.cat([((torch.einsum("nchw,ck->nkhw", g["grid"](np.ascontiguousarray(px[i:i + 32])) - P["mu"][None, :, None, None], P["W"]) - P["m"][None, :, None, None]) / P["s"][None, :, None, None]).flatten(1).half() for i in range(0, len(px), 32)])
class Draw(L.Module):
    def __init__(s, d=256):
        super().__init__(); s.i = L.Linear(256, d); s.pe = L.Parameter(torch.randn(1, 64, d) * .02); s.t = L.TransformerEncoder(L.TransformerEncoderLayer(d, 8, 4 * d, dropout=0., activation="gelu", batch_first=True, norm_first=True), 3); ch = [d, 256, 128, 96, 64, 32]; s.u = L.ModuleList([L.Sequential(L.Conv2d(a, 4 * b, 3, padding=1), L.PixelShuffle(2), L.GroupNorm(8, b), L.SiLU(), L.Conv2d(b, b, 3, padding=1), L.SiLU()) for a, b in zip(ch, ch[1:])]); s.o = L.Conv2d(32, 3, 3, padding=1)
    def forward(s, z):
        h = s.t(s.i(z.view(len(z), 256, 64).transpose(1, 2)) + s.pe).transpose(1, 2).reshape(len(z), -1, 8, 8)
        for u in s.u: h = u(h)
        return F.interpolate(s.o(h).float(), (224, 224), mode="bilinear", antialias=True)
t0 = time.time(); say = lambda *a: print(f"[{time.time() - t00:5.0f}s]", *a, flush=True); t00 = t0
q = rows(); o = np.argsort(q)
with h5py.File(os.path.expanduser("~/jepa_data/datasets/e025v3/D1.h5")) as h: px = np.empty((N, 224, 224, 3), np.uint8); [px.__setitem__(k, h["pixels"][int(q[k])]) for k in o]
ZS, ZR = [torch.from_numpy(np.load(f"{FE_}{e}_c256/pool.npy")).cuda() for e in (SN, RN)]; hold = torch.arange(N).cuda() % 3600 >= 3400; tr, va = hold.logical_not().nonzero()[:, 0], hold.nonzero()[:, 0]; PX = torch.from_numpy(px).cuda(); say("frames", N)
def fit(net, IT, lr, bs, lossf, check, nm):
    op = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-3); sch = torch.optim.lr_scheduler.OneCycleLR(op, lr, total_steps=IT, pct_start=.05)
    for it in range(1, IT + 1):
        with torch.autocast("cuda", torch.bfloat16): l = lossf(tr[torch.randint(0, len(tr), (bs,), device="cuda")])
        op.zero_grad(); l.backward(); L.utils.clip_grad_norm_(net.parameters(), 1.); op.step(); sch.step()
        if it % 1000 == 0:
            with torch.no_grad(): say(nm, it, check())
    return net.eval()
torch.manual_seed(0); G = Draw().cuda(); im = lambda j: PX[j].permute(0, 3, 1, 2).float() / 255
def lg(j): d = G(ZS[j].float()) - im(j); return d.abs().mean() + 4 * (d ** 2).mean()
fit(G, 6000, 5e-4, 32, lg, lambda: f"held-out picture error (0-1) {float(np.mean([float((G(ZS[v].float()) - im(v)).abs().mean()) for v in va.split(64)])):.4f}", "draw")
@torch.no_grad()
def draw(z): return np.concatenate([(G(x.float()).clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy() for x in z.split(128)])
dp = draw(ZS); r = PL.map(sq, list(dp), chunksize=32); by = np.array([b for _, b in r]); say("pool pictures squeezed: mean bytes", by.mean(), "impossible", int((by < 0).sum())); ER = encoder(RN)
with torch.no_grad(): XC, XR = ER(np.stack([p for p, _ in r])), ER(dp)
say("re-encoded"); base = float((ZR[va].float() - ZR[tr[::4]].float().mean(0)).pow(2).mean()); FX = {}
for nm, X in (("squeezed", XC), ("raw", XR)):
    torch.manual_seed(0); net = Fix().cuda(); FX[nm] = fit(net, 5000, 5e-4, 128, lambda j: ((net(X[j].float()).float() - ZR[j].float()) ** 2).mean(), lambda: f"held-out variance kept {1 - float(np.mean([float(((net(X[v].float()) - ZR[v].float()) ** 2).mean()) for v in va.split(400)])) / base:.3f}", "clean-up " + nm)
W_ = s_[s_.index("def windows()"):s_.index("class Comp(")]; H5 = os.path.expanduser("~/jepa_data/datasets/e041"); exec(W_); W = windows(); n = len(W); d_ = f"{FE_}e041/{SN}_c256_slip"
with h5py.File(f"{H5}/test_main.h5") as h: act = h["action"][:]
c = torch.load(f"{d_}/pred.pt", map_location="cpu", weights_only=True); w = FEPredictor(c=c["c"]).cuda().eval(); w.load_state_dict(c["state_dict"]); me = np.load(f"{d_}/d1_meta.npz"); a = torch.tensor(((act[W[:, :1] + np.arange(40)] - me["amu"]) / me["asd"]).reshape(n, 8, 10).astype(np.float32)).cuda(); z = torch.tensor(np.load(f"{d_}/test.npy", mmap_mode="r")[W[:, :3].ravel()].astype(np.float32).reshape(n, 3, -1)).cuda(); out = []
with torch.no_grad():
    for i in range(0, n, 256):
        x, e = z[i:i + 256], w.action_encoder(a[i:i + 256])
        for k in range(5): x = torch.cat([x, w.predict(x, e[:, k:k + 3])[:, -1:]], 1)[:, -3:]
        out.append(x[:, -1])
    dt = draw(torch.cat(out)); r = PL.map(sq, list(dt), chunksize=32); by = np.array([b for _, b in r]); assert (by > 0).all(); say("TEST bytes mean", by.mean(), "max", by.max()); sqz = np.stack([p for p, _ in r])
    for nm, src, f in (("squeezed", sqz, "drawn"), ("raw", dt, "drawn_raw")): np.save(f"{OD}/{f}.npy", torch.cat([FX[nm](x.float()) for x in ER(src).split(200)]).half().cpu().numpy())
np.save(f"{OD}/bytes.npy", by); from PIL import Image
with h5py.File(f"{H5}/test_main.h5") as h: Image.fromarray(np.concatenate([np.concatenate([h["pixels"][int(W[i, 7])], dt[i], sqz[i]], 1) for i in range(0, 1200, 240)], 0)).save(f"{OD}/look.png")
PL.close(); say("DRAW DONE")
