"""E040 (2026-12-26): the receiver plans, an experienced sender forecasts the outcome of each candidate plan, translated into the receiver's latent. Rules: docs/decision-log.md 06:25.
glide_advise.py TASKS.npz SENDER RECEIVER OUT.json COND[,COND]   COND: advised (sender that lived in the gliding world) | unknowing (same sender without it) | alone (receiver's own forecasts; must reproduce many_robot.py 'own')"""
import os, sys, json, time; T_, SN, RN, OUT, CONDS = sys.argv[1:6]; import many_robot as MR; from many_robot import *; import torch, torch.nn as L, torch.nn.functional as F; from fe_common import FEPredictor; torch.set_grad_enabled(False)
D = os.path.expanduser("~/jepa_data/fe/"); K = np.load(T_); K = {k: K[k][:int(os.environ.get("NT", 10 ** 6))] for k in K.files}; N = len(K["seed"]); H, RE, FS, BUD = MR.H, MR.RE, MR.FS, MR.BUD; assert os.environ.get("MW_SLIP") == "1" and not AC.ON
def encoder(enc):
    g = {"__name__": "enc", "os": os, "np": np, "torch": torch, "F": F}; lib = open(f"{HERE}/libero_encode.py").read(); code = open(f"{HERE}/fe_encode.py").read(); old = sys.argv; sys.argv = ["x", enc, "/tmp"]; exec(lib[lib.index("import os"):lib.index("@torch.no_grad()")], g); exec(code[code.index("@torch.no_grad()\ndef grid"):code.index("def run(")], g); sys.argv = old; P = {k: torch.tensor(v).cuda() for k, v in np.load(f"{D}{enc}_c256/pca.npz").items() if k != "var_kept"}
    return lambda px: torch.cat([((torch.einsum("nchw,ck->nkhw", g["grid"](np.ascontiguousarray(px[i:i + 32])) - P["mu"][None, :, None, None], P["W"]) - P["m"][None, :, None, None]) / P["s"][None, :, None, None]).flatten(1) for i in range(0, len(px), 32)])
def world(d): c = torch.load(f"{d}/pred.pt", map_location="cpu", weights_only=True); w = FEPredictor(c=c["c"]).cuda().eval(); w.load_state_dict(c["state_dict"]); m = np.load(f"{d}/d1_meta.npz"); return w, lambda a: ((a - m["amu"]) / m["asd"]).astype(np.float32)
def dictionary():
    s = open(f"{HERE}/fe_translate2.py").read(); G = dict(np=np, torch=torch, L=L, F=F, IT=6000, tok=lambda z: z.view(len(z), -1, 64).transpose(1, 2), unt=lambda p: p.transpose(1, 2).reshape(len(p), -1)); f = s[s.index("def fit("):s.index('save("mean"')]; a = "    with torch.no_grad(): return torch.cat([net(p) for p in t.split(500)])"; assert a in f; exec(s[s.index("class Attn("):s.index("def geo(")] + f.replace(a, "    return net"), G); x, y = [torch.from_numpy(np.load(f"{D}{e}_c256/pool.npy")[:3600]).cuda().float() for e in (SN, RN)]
    with torch.enable_grad(): return G["fit"](G["Attn"], x, y, None, 5e-4)
ER = encoder(RN); own = ER(K["gpx"][:, 0]); R = json.load(open(OUT)) if os.path.exists(OUT) else {}; ES = X = None; px0 = K["hist"].reshape(-1, 224, 224, 3)
for c in CONDS.split(","):
    if c in R: continue
    sender = c != "alone"
    if sender and ES is None: ES, X = encoder(SN), dictionary()
    enc = ES if sender else ER; w, norm = world(f"{D}{SN}_c256" + ("_slip" if c == "advised" else "") if sender else f"{D}{RN}_c256"); tr = X if sender else (lambda z: z); t0 = time.time(); W = [start_at(int(s), K["pp"][i])[0] for i, s in enumerate(K["seed"])]; g = np.random.default_rng(0); assert max(np.abs(a.state() - s).max() for a, s in zip(W, K["s0"])) < 1e-3
    hz, ha = enc(px0).view(N, 3, -1), torch.tensor(norm(K["hact"]).reshape(N, 2, 10)).cuda(); warm, b1 = None, np.full(N, 1e9)
    def cost(a):
        E, n = a.shape[:2]; blk = torch.tensor(norm(np.repeat(a[..., None, :], FS, 3)).reshape(E, n, H, 10)).cuda(); out = []
        for e in range(0, E, 8):
            k = min(8, E - e); z = hz[e:e + k, None].expand(-1, n, -1, -1).flatten(0, 1); act = w.action_encoder(torch.cat([ha[e:e + k, None].expand(-1, n, -1, -1), blk[e:e + k]], 2).flatten(0, 1))
            with torch.autocast("cuda", torch.bfloat16):
                for q in range(H): z = torch.cat([z, w.predict(z, act[:, q:q + 3])[:, -1:].to(z.dtype)], 1)[:, -3:]
                y = tr(z[:, -1].float())
            out.append(((y.float().view(k, n, -1) - own[e:e + k, None]) ** 2).mean(2))
        return torch.cat(out).cpu().numpy()
    for b in range(0, BUD // FS, RE):
        warm = MR.cem(cost, N, g, warm); A = np.repeat(warm[:, :RE], FS, 1)
        for q in range(RE):
            bl = torch.tensor(norm(A[:, q * FS:(q + 1) * FS]).reshape(N, 1, 10)).cuda()
            for u in range(FS):
                for i, x in enumerate(W): x.step(A[i, q * FS + u]); b1[i] = min(b1[i], far(x.state(), K["goal"][i, 0]))
            hz = torch.cat([hz[:, 1:], enc(np.stack([x.render() for x in W]))[:, None]], 1); ha = torch.cat([ha[:, 1:], bl], 1)
    R[c] = dict(best=b1.tolist(), end=[float(far(x.state(), G[0])) for x, G in zip(W, K["goal"])], minutes=(time.time() - t0) / 60); json.dump(R, open(OUT, "w")); print(f"ADVISE {c}: {summary(b1)} | {R[c]['minutes']:.1f} min", flush=True)
