"""E029: the picture rival when the receiver has different controls. It gets the sender's full-quality pictures and the sender's plan in the SENDER's controls, and must learn what those controls do.
many_rival.py windows ENC OUT.npz                : 3,600 four-frame windows (one per shared-pool scene) in the receiver's own latent, with the sender's actions (table directions). More than our dictionary gets: it sees single moments, the rival sees four frames in a row and the actions.
many_rival.py fit WIN.npz ARM_DIR BASE_DIR N OUT.pt : the receiver's predictor learns the sender's controls from N windows, two ways (only a new action reader; the whole predictor); the one better on held-out windows is kept
many_rival.py imagine TASKS.npz ARM_DIR BASE_DIR OUT_PREFIX [NAME=FIT.pt ..] : goals the receiver imagines from the sender's pictures + plan -> OUT_PREFIX_{raw,true,NAME}.npy
   raw = the plan read as if it were joint commands; true = converted with the arm's exact geometry (best case, not a fair rival)"""
import os, sys, copy, h5py, numpy as np, torch; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); from fe_common import FEPredictor; mode = sys.argv[1]
def encoder(enc, pca):
    P = {k: torch.tensor(v).cuda() for k, v in np.load(pca).items() if k != "var_kept"}; lib = open(f"{HERE}/libero_encode.py").read(); code = open(f"{HERE}/fe_encode.py").read(); old = sys.argv; sys.argv = ["x", enc, "/tmp"]; G = dict(__name__="enc", __file__=f"{HERE}/fe_encode.py"); exec("import os, sys, numpy as np, torch\nimport torch.nn.functional as F\nenc=%r\n" % enc + lib[lib.index("import os"):lib.index("@torch.no_grad()")] + "\n" + code[code.index("@torch.no_grad()\ndef grid"):code.index("def run(")], G); sys.argv = old
    @torch.no_grad()
    def f(px): return torch.cat([((torch.einsum("nchw,ck->nkhw", G["grid"](np.ascontiguousarray(px[i:i + 32])) - P["mu"][None, :, None, None], P["W"]) - P["m"][None, :, None, None]) / P["s"][None, :, None, None]).flatten(1) for i in range(0, len(px), 32)])
    return f
def model(d, w="pred.pt"): c = torch.load(w if os.path.isabs(w) else f"{d}/{w}", map_location="cpu", weights_only=True); m = FEPredictor(c=c["c"]).cuda(); m.load_state_dict(c["state_dict"]); return m
if mode == "windows":
    enc, out = sys.argv[2:4]; f = encoder(enc, os.path.expanduser(f"~/jepa_data/fe/{enc}_c256/pca.npz")); Z, A = [], []
    with h5py.File(os.path.expanduser("~/jepa_data/datasets/e025v3/D1.h5")) as h:
        off, r = h["ep_offset"][:], np.random.default_rng(27); e = 4000 + r.permutation(4000)[:3600]; s = off[e] + r.integers(0, 21, 3600) * 5
        for i in range(0, 3600, 8): q = s[i:i + 8]; Z.append(f(np.concatenate([h["pixels"][x:x + 16:5] for x in q])).half().cpu().numpy()); A += [h["action"][x:x + 20] for x in q]
    np.savez(out, z=np.concatenate(Z).reshape(3600, 4, -1), a=np.nan_to_num(np.array(A)).astype(np.float32)); print("WINDOWS DONE", flush=True)
elif mode == "fit":
    W, ARM, BASE, N, OUT = np.load(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6]; me = np.load(f"{BASE}/d1_meta.npz"); Z = torch.tensor(W["z"][:N]).cuda(); A = torch.tensor(((W["a"][:N] - me["amu"]) / me["asd"]).astype(np.float32)).cuda().reshape(N, 4, 10); hv = torch.arange(N, device="cuda") % 10 == 0; tr, va = (~hv).nonzero()[:, 0], hv.nonzero()[:, 0]; best = (1e9,)
    def loss(m, j): z = Z[j].float(); return ((m.predict(z[:, :3], m.action_encoder(A[j][:, :3])) - z[:, 1:]) ** 2).mean()
    ev = lambda m: float(torch.stack([loss(m, j) for j in va.split(64)]).mean()); still = float(((Z[va][:, 1:].float() - Z[va][:, :3].float()) ** 2).mean())
    with torch.no_grad(): print(f"the arm model reading the sender's numbers as they are: {ev(model(ARM).eval()):.4f}", flush=True)
    for how, lrs in (("reader", (1e-3, 3e-4)), ("whole", (3e-4, 1e-4, 3e-5)), ("own", (3e-4, 1e-4))):   # own = whole predictor, starting from its own action reader
        for lr in lrs:
            torch.manual_seed(0); m = model(ARM); m.action_encoder = m.action_encoder if how == "own" else FEPredictor(c=256).cuda().action_encoder; P = m.action_encoder.parameters() if how == "reader" else m.parameters(); op = torch.optim.AdamW([dict(params=list(m.action_encoder.parameters()), lr=max(lr, 1e-3))] + ([dict(params=[p for n, p in m.named_parameters() if "action_encoder" not in n], lr=lr)] if how != "reader" else []), weight_decay=1e-2); IT = int(os.environ.get('ITS', 1200)); sch = torch.optim.lr_scheduler.LambdaLR(op, lambda i: min(1, i / 50) * .5 * (1 + np.cos(np.pi * i / IT))); b = 1e9
            for it in range(1, IT + 1):
                m.train()
                with torch.autocast("cuda", torch.bfloat16): l = loss(m, tr[torch.randint(0, len(tr), (min(64, len(tr)),), device="cuda")])
                op.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); op.step(); sch.step()
                if it % (IT // 10) == 0:
                    m.eval()
                    with torch.no_grad(): v = ev(m)
                    b = min(b, v)
                    if v < best[0]: best = (v, how, lr, it, {k: x.cpu().clone() for k, x in m.state_dict().items()})
            print(f"N {N} {how} lr {lr}: held-out {b:.4f} (nothing moves {still:.4f})", flush=True)
    torch.save(dict(state_dict=best[4], c=256), OUT); print(f"RIVAL N {N}: {best[1]} lr {best[2]} step {best[3]} held-out {best[0]:.4f}", flush=True)
else:
    os.environ["MW_VERSION"] = "3"; import arm_ctrl as C; from many_robot import far; TK, ARM, BASE, OUT = sys.argv[2:6]; K = np.load(TK); N = min(len(K["seed"]), int(os.environ.get("NT", 10 ** 6))); f = encoder(os.path.basename(BASE.rstrip("/")).split("_")[0], f"{BASE}/pca.npz"); H = f(K["s_hist"][:N].reshape(-1, 224, 224, 3)).view(N, 3, -1); real = f(K["gpx"][:N, 0]); a = np.concatenate([K["s_hact"][:N], K["gact"][:N, 0]], 1); U = np.zeros_like(a, dtype=np.float64)
    for i in range(N):
        from many_world import World; w = World(int(K["seed"][i])); [w.step(w.policy()) for _ in range(20)]
        for t in range(35): U[i, t] = C.to_u(np.array(w.pusher.position), a[i, t]); w.step(a[i, t])
        assert far(w.state(), K["goal"][i, 0]) < 1, "replay does not end in the goal"
    mb, ma = np.load(f"{BASE}/d1_meta.npz"), np.load(f"{ARM}/d1_meta.npz"); n = lambda x, m: torch.tensor(((x - m["amu"]) / m["asd"]).astype(np.float32)).cuda().reshape(N, 7, 10)
    @torch.no_grad()
    def im(m, act):
        m.eval(); e, z = m.action_encoder(act), H
        for t in range(5): z = torch.cat([z, m.predict(z, e[:, t:t + 3])[:, -1:]], 1)[:, -3:]
        return z[:, -1]
    R = dict(raw=im(model(ARM), n(a, ma)), true=im(model(ARM), n(U, ma))); R.update({q.split("=")[0]: im(model(ARM, os.path.abspath(q.split("=")[1])), n(a, mb)) for q in sys.argv[6:]}); print("distance to the real goal: nothing moves %.3f" % float(((H[:, 2] - real) ** 2).mean()), {k: round(float(((v - real) ** 2).mean()), 3) for k, v in R.items()}, flush=True); [np.save(f"{OUT}_{k}.npy", v.cpu().numpy()) for k, v in R.items()]
