"""E028 step 2: the messages (2026-12-24).
many_msgs.py enc TASKS.npz FE_DIR OUT.npz          : one model's view of the SENDER's situation (FE_CAM = its camera): real goal latents, and goals it IMAGINES by rolling its own predictor from the sender's 3 frames with the sender's planned actions.
many_msgs.py xl SENDER.npz SENDER_DIR RECEIVER_DIR OUT_DIR [linear,mlp|mix|attn] : sender latents -> receiver latents, dictionary fitted on the shared pool (3,600 moments).
Baseline 'image + plan' = the RECEIVER's own enc file, key imag: it gets the sender's full-quality pictures and actions and imagines the goal itself (generous to the picture: no compression)."""
import os, sys, numpy as np, torch; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
if sys.argv[1] == "enc":
    from fe_common import FEPredictor; TK, FE, OUTF = sys.argv[2:5]; enc = os.path.basename(FE.rstrip("/")).split("_")[0]; K = np.load(TK); N = len(K["seed"]); P_ = {k: torch.tensor(v).cuda() for k, v in np.load(f"{FE}/pca.npz").items() if k != "var_kept"}; me = np.load(f"{FE}/d1_meta.npz")
    code = open(f"{HERE}/fe_encode.py").read(); lib = open(f"{HERE}/libero_encode.py").read(); sys.argv = ["x", enc, "/tmp"]; exec(lib[lib.index("import os"):lib.index("@torch.no_grad()")]); exec(code[code.index("@torch.no_grad()\ndef grid"):code.index("def run(")]); torch.set_grad_enabled(False)
    encode = lambda px: torch.cat([((torch.einsum("nchw,ck->nkhw", grid(np.ascontiguousarray(px[i:i + 32])) - P_["mu"][None, :, None, None], P_["W"]) - P_["m"][None, :, None, None]) / P_["s"][None, :, None, None]).flatten(1) for i in range(0, len(px), 32)])
    ck = torch.load(f"{FE}/pred.pt", map_location="cpu", weights_only=True); wm = FEPredictor(c=ck["c"]).cuda().eval(); wm.load_state_dict(ck["state_dict"]); norm = lambda a: torch.tensor(((a - me["amu"]) / me["asd"]).astype(np.float32)).cuda()
    hist = encode(K["s_hist"].reshape(-1, 224, 224, 3)).view(N, 3, -1); real = encode(K["gpx"].reshape(-1, 224, 224, 3)).view(N, 2, -1); im = []
    for q in range(2):
        act = wm.action_encoder(torch.cat([norm(K["s_hact"]).view(N, 2, 10), norm(K["gact"][:, q]).view(N, 5, 10)], 1)); z = hist
        for t in range(5): z = torch.cat([z, wm.predict(z, act[:, t:t + 3])[:, -1:]], 1)[:, -3:]
        im.append(z[:, -1])
    im = torch.stack(im, 1); np.savez(OUTF, real=real.cpu().numpy(), imag=im.cpu().numpy()); e = lambda a, b: float(((a - b) ** 2).mean()); print(FE, "imagined vs real goal", round(e(im, real), 3), "| start vs real goal", round(e(hist[:, 2:], real), 3), "| other goal vs real goal", round(e(real[:, :1], real[:, 1:]), 3), flush=True)
else:
    import torch.nn as L, torch.nn.functional as F, fe_view as V; EN, S, R, OUT = sys.argv[2:6]; KIND = (sys.argv[6] if len(sys.argv) > 6 else "linear,mlp").split(","); os.makedirs(OUT, exist_ok=True); IT, CS, CR = 6000, "top", "top"; src = open(f"{HERE}/fe_translate2.py").read()
    tok = lambda z: z.view(len(z), -1, 64).transpose(1, 2); unt = lambda p: p.transpose(1, 2).reshape(len(p), -1); exec(src[src.index("class Same("):src.index('save("mean"')]); a, b = [torch.from_numpy(np.load(f"{d}/pool.npy")[:3600]).cuda().float() for d in (S, R)]; Z = np.load(EN); n = len(Z["real"]); T = torch.tensor(np.concatenate([Z["real"][:, 0], Z["real"][:, 1], Z["imag"][:, 0], Z["imag"][:, 1]])).cuda()
    for k in KIND:
        y = unt(linear(tok(a), tok(b))(tok(T))) if k == "linear" else fit(dict(mlp=Same, mix=Mix, attn=Attn)[k], a, b, T, dict(mlp=1e-3, mix=3e-3, attn=5e-4)[k])
        for i, nm in enumerate(("real1", "real2", "imag1", "imag2")): np.save(f"{OUT}/{nm}_{k}.npy", y[i * n:(i + 1) * n].cpu().numpy())
    print("MESSAGES DONE", OUT, flush=True)
