"""Small messages (2026-12-24): how few bytes per frame keep model D's facts and forecasts?
fe_msg.py train K [SEED] : learned compressor, 64 patches x 256 -> K tokens x 32 numbers x 8 bits (= 32*K bytes) -> back to the full latent. Fit on 3,600 D1 scenes.
fe_msg.py webp      : same frames as WebP images of <= 512 / 1024 / 1536 bytes (best resolution + quality under the limit), re-encoded by the frozen encoder.
fe_msg.py webptrain LIM : the 96k D1 frames as WebP <= LIM bytes, re-encoded by the frozen encoder -> d1_webp_{LIM}B.npy (input for the clean-up network).
fe_msg.py fix LIM [SEED] : clean-up network for the image route: re-encoded WebP latent -> full latent. Same frames, layers, steps, batch and learning rate as the compressor.
fe_msg.py eval      : reads every variant with readers and predictor FROZEN from the full latent.
Test frames: 2 windows x 3 history frames in each of the 600 test_main scenes. FE dir = env FE_DIR (default dinov3_c256)."""
import os, sys, io, json, time, glob, numpy as np, torch, torch.nn as L, h5py
FEB = os.environ.get("FE_DIR", os.path.expanduser("~/jepa_data/fe/dinov3_c256")); MD = os.environ.get("MSG_DIR", f"{FEB}/msg"); os.makedirs(MD, exist_ok=True); H5 = os.path.expanduser("~/jepa_data/datasets/e025v3"); HERE = os.path.dirname(os.path.abspath(__file__)); t00 = time.time()
def windows():
    with h5py.File(f"{H5}/test_main.h5") as h: off, ln = h["ep_offset"][:], h["ep_len"][:]
    return np.concatenate([o + np.linspace(0, l - 40, 4)[1:3].astype(int) for o, l in zip(off, ln)])[:, None] + 5 * np.arange(8)      # (1200, 8) rows of test_main; first 3 = history
class Comp(L.Module):
    def __init__(s, K, c=256, d=256, w=32):
        super().__init__(); lay = lambda: L.TransformerEncoderLayer(d, 8, 4 * d, dropout=0., activation="gelu", batch_first=True, norm_first=True)
        s.K = K; s.i = L.Linear(c, d); s.pe = L.Parameter(torch.randn(1, 64, d) * .02); s.q = L.Parameter(torch.randn(1, K, d) * .02); s.enc = L.TransformerEncoder(lay(), 4); s.dn = L.Linear(d, w)
        s.up = L.Linear(w, d); s.pk = L.Parameter(torch.randn(1, K, d) * .02); s.pd = L.Parameter(torch.randn(1, 64, d) * .02); s.dec = L.TransformerEncoder(lay(), 4); s.o = L.Linear(d, c)
    def code(s, z): x = s.i(z.view(len(z), -1, 64).transpose(1, 2)) + s.pe; h = s.enc(torch.cat([s.q.expand(len(z), -1, -1), x], 1))[:, :s.K]; return torch.tanh(s.dn(h)) * 127
    def back(s, q): n = len(q); h = s.dec(torch.cat([s.up(q / 127) + s.pk, s.pd.expand(n, -1, -1)], 1))[:, s.K:]; return s.o(h).transpose(1, 2).reshape(n, -1)
    def forward(s, z): q = s.code(z); return s.back(q + (q.round() - q).detach())
if __name__ == "__main__" and sys.argv[1] == "train":
    K = int(sys.argv[2]); SD = int(sys.argv[3]) if len(sys.argv) > 3 else 0; sfx = f"_s{SD}" if SD else ""; IT = int(os.environ.get("IT", 15000)); Z = torch.from_numpy(np.load(f"{FEB}/d1.npy")).cuda(); ep = np.load(f"{FEB}/d1_meta.npz")["ep"]; u = np.random.default_rng(0).permutation(np.unique(ep)); iv = np.isin(ep, u[3600:])
    tr, va = torch.from_numpy(np.nonzero(~iv)[0]).cuda(), torch.from_numpy(np.nonzero(iv)[0][::5]).cuda(); torch.manual_seed(SD); net = Comp(K).cuda(); op = torch.optim.AdamW(net.parameters(), 5e-4, weight_decay=1e-3); sch = torch.optim.lr_scheduler.OneCycleLR(op, 5e-4, total_steps=IT, pct_start=.05); base = float(Z[va].float().sub(Z[tr[::20]].float().mean(0)).pow(2).mean())
    for it in range(1, IT + 1):
        z = Z[tr[torch.randint(0, len(tr), (256,), device="cuda")]].float()
        with torch.autocast("cuda", torch.bfloat16): l = ((net(z).float() - z) ** 2).mean()
        op.zero_grad(); l.backward(); L.utils.clip_grad_norm_(net.parameters(), 1.); op.step(); sch.step()
        if it % 1000 == 0:
            with torch.no_grad(): v = float(np.mean([float(((net(x.float()) - x.float()) ** 2).mean()) for x in Z[va].split(1000)]))
            print(f"K{K} step {it} heldout variance kept {1 - v / base:.3f} ({(time.time() - t00) / it:.3f}s/it)", flush=True)
    T = np.load(f"{FEB}/test.npy", mmap_mode="r")[windows()[:, :3].ravel()]; net.eval()
    with torch.no_grad(): R, Q = zip(*[(net.back(q), q) for x in torch.from_numpy(np.array(T)).cuda().float().split(500) for q in [net.code(x).round().to(torch.int8).float()]])
    np.save(f"{MD}/learned_{K * 32}B{sfx}.npy", torch.cat(R).half().cpu().numpy()); torch.save(net.state_dict(), f"{MD}/comp_{K}{sfx}.pt"); print("bytes per frame", torch.cat(Q)[0].numel(), "MSG TRAIN DONE", flush=True)
def squeeze(a):   # best (lowest error) WebP under the byte limit over a few resolutions; returns the 224-px picture the receiver sees and its size
    from PIL import Image
    p, lim = a; im = Image.fromarray(p); best = None
    for r in (224, 160, 112, 80):
        s = im if r == 224 else im.resize((r, r), Image.LANCZOS); lo, hi, ok = 0, 100, None
        while lo <= hi:
            q = (lo + hi) // 2; b = io.BytesIO(); s.save(b, "WEBP", quality=q, method=6)
            if b.tell() <= lim: ok = b; lo = q + 1
            else: hi = q - 1
        if ok is not None:
            x = np.asarray(Image.open(io.BytesIO(ok.getvalue())).convert("RGB").resize((224, 224), Image.BICUBIC)); e = ((x.astype(float) - p) ** 2).mean()
            if best is None or e < best[0]: best = (e, x, ok.tell(), r)
    return best
class Fix(L.Module):   # the compressor's two 4-layer halves without the narrow middle; starts as "no change"
    def __init__(s, c=256, d=256):
        super().__init__(); lay = lambda: L.TransformerEncoderLayer(d, 8, 4 * d, dropout=0., activation="gelu", batch_first=True, norm_first=True)
        s.i = L.Linear(c, d); s.pe = L.Parameter(torch.randn(1, 64, d) * .02); s.net = L.TransformerEncoder(lay(), 8); s.o = L.Linear(d, c); L.init.zeros_(s.o.weight); L.init.zeros_(s.o.bias)
    def forward(s, x): h = x.view(len(x), -1, 64).transpose(1, 2); return (h + s.o(s.net(s.i(h) + s.pe))).transpose(1, 2).reshape(len(x), -1)
def job(a):
    i, lim = a
    if not hasattr(job, "h"): job.h = h5py.File(f"{H5}/D1.h5")
    b = squeeze((job.h["pixels"][i], lim)); return (b[1], b[2]) if b else (np.full((224, 224, 3), 245, np.uint8), -1)
if __name__ == "__main__" and sys.argv[1] == "webptrain":
    from multiprocessing import get_context
    lim = int(sys.argv[2]); idx = np.load(f"{FEB}/d1_meta.npz")["idx"][:int(os.environ.get("NF", 10 ** 9))]; pool = get_context("fork").Pool(int(os.environ.get("NW", 8)))   # forked before CUDA starts
    enc = os.path.basename(FEB).split("_")[0]; P = {k: torch.tensor(v).cuda() for k, v in np.load(f"{FEB}/pca.npz").items() if k != "var_kept"}
    code = open(f"{HERE}/fe_encode.py").read(); lib = open(f"{HERE}/libero_encode.py").read(); sys.argv = ["x", enc, "/tmp"]; exec(lib[lib.index("import os"):lib.index("@torch.no_grad()")]); exec(code[code.index("@torch.no_grad()\ndef grid"):code.index("def run(")])
    dst = f"{MD}/../d1_webp_{lim}B.npy"; Z = np.lib.format.open_memmap(dst + ".part", "w+", np.float16, (len(idx), 16384)); it_ = pool.imap(job, [(int(i), lim) for i in idx], chunksize=16); by = []
    for i in range(0, len(idx), 32):
        q = [next(it_) for _ in range(min(32, len(idx) - i))]; by += [x[1] for x in q]; g_ = grid(np.stack([x[0] for x in q]))
        Z[i:i + len(q)] = ((torch.einsum("nchw,ck->nkhw", g_ - P["mu"][None, :, None, None], P["W"]) - P["m"][None, :, None, None]) / P["s"][None, :, None, None]).reshape(len(q), -1).half().cpu().numpy()
        if i % 6400 == 0: print(lim, i, len(idx), f"{time.time() - t00:.0f}s", flush=True)
    pool.close(); pool.join(); Z.flush(); os.replace(dst + ".part", dst); by = np.array(by); C_ = np.load(f"{FEB}/d1.npy", mmap_mode="r")[:len(idx)][::50].astype(np.float32); X_ = np.asarray(Z[::50], np.float32)
    print("median bytes", np.median(by), "max", by.max(), "impossible", int((by < 0).sum()), "corr with clean latents", np.corrcoef(C_.ravel(), X_.ravel())[0, 1], "WEBPTRAIN DONE", flush=True)
if __name__ == "__main__" and sys.argv[1] == "fix":
    lim = int(sys.argv[2]); SD = int(sys.argv[3]) if len(sys.argv) > 3 else 0; sfx = f"_s{SD}" if SD else ""; IT = int(os.environ.get("IT", 15000)); Z, X = [torch.from_numpy(np.load(f"{FEB}/{n}.npy")).cuda() for n in ("d1", f"d1_webp_{lim}B")]; ep = np.load(f"{FEB}/d1_meta.npz")["ep"][:len(X)]; u = np.random.default_rng(0).permutation(np.unique(np.load(f"{FEB}/d1_meta.npz")["ep"])); iv = np.isin(ep, u[3600:])
    tr, va = torch.from_numpy(np.nonzero(~iv)[0]).cuda(), torch.from_numpy(np.nonzero(iv)[0][::5]).cuda(); torch.manual_seed(SD); net = Fix().cuda(); op = torch.optim.AdamW(net.parameters(), 5e-4, weight_decay=1e-3); sch = torch.optim.lr_scheduler.OneCycleLR(op, 5e-4, total_steps=IT, pct_start=.05); base = float(Z[va].float().sub(Z[tr[::20]].float().mean(0)).pow(2).mean())
    kept = lambda g: 1 - float(np.mean([float(((g(X[v].float()) - Z[v].float()) ** 2).mean()) for v in va.split(1000)])) / base
    print("params", sum(p.numel() for p in net.parameters()), "compressor", sum(p.numel() for p in Comp(16).parameters()), f"variance kept before clean-up {kept(lambda x: x):.3f}", flush=True)
    for it in range(1, IT + 1):
        j = tr[torch.randint(0, len(tr), (256,), device="cuda")]; z, x = Z[j].float(), X[j].float()
        with torch.autocast("cuda", torch.bfloat16): l = ((net(x).float() - z) ** 2).mean()
        op.zero_grad(); l.backward(); L.utils.clip_grad_norm_(net.parameters(), 1.); op.step(); sch.step()
        if it % 1000 == 0 or it == IT:
            with torch.no_grad(): print(f"fix{lim} step {it} heldout variance kept {kept(net):.3f} ({(time.time() - t00) / it:.3f}s/it)", flush=True)
    net.eval()
    with torch.no_grad(): R = torch.cat([net(x) for x in torch.from_numpy(np.load(f"{MD}/webp_{lim}B.npy")).cuda().float().split(500)])
    np.save(f"{MD}/webpfix_{lim}B{sfx}.npy", R.half().cpu().numpy()); torch.save(net.state_dict(), f"{MD}/fix_{lim}{sfx}.pt"); print("FIX DONE", flush=True)
if __name__ == "__main__" and sys.argv[1] == "webp":
    from multiprocessing import get_context
    fr = windows()[:, :3].ravel()
    with h5py.File(f"{H5}/test_main.h5") as h: px = np.stack([h["pixels"][i] for i in fr])
    V = {"original": px}
    with get_context("fork").Pool(6) as pool:
        for lim in (512, 1024, 1536):
            b = pool.map(squeeze, [(p, lim) for p in px], chunksize=50); none = sum(x is None for x in b); V[f"webp_{lim}B"] = np.stack([x[1] if x else np.full((224, 224, 3), 245, np.uint8) for x in b])
            print(lim, "median bytes", np.median([x[2] for x in b if x]), "impossible", none, "resolutions", np.unique([x[3] for x in b if x], return_counts=True), flush=True)
    enc = os.path.basename(FEB).split("_")[0]; P = {k: torch.tensor(v).cuda() for k, v in np.load(f"{FEB}/pca.npz").items() if k != "var_kept"}
    code = open(f"{HERE}/fe_encode.py").read(); lib = open(f"{HERE}/libero_encode.py").read(); sys.argv = ["x", enc, "/tmp"]; exec(lib[lib.index("import os"):lib.index("@torch.no_grad()")]); exec(code[code.index("@torch.no_grad()\ndef grid"):code.index("def run(")])
    for n, p in V.items():
        out_ = []
        for i in range(0, len(p), 32): g_ = grid(p[i:i + 32]); out_.append(((torch.einsum("nchw,ck->nkhw", g_ - P["mu"][None, :, None, None], P["W"]) - P["m"][None, :, None, None]) / P["s"][None, :, None, None]).reshape(len(g_), -1).half().cpu().numpy())
        X = np.concatenate(out_); np.save(f"{MD}/{n}.npy", X); print("encoded", n, flush=True)
        if n == "original": T = np.load(f"{FEB}/test.npy", mmap_mode="r")[fr].astype(np.float32); print("same as stored latents: corr", np.corrcoef(T[::50].ravel(), X[::50].astype(np.float32).ravel())[0, 1], flush=True)
    print("WEBP DONE", flush=True)
if __name__ == "__main__" and sys.argv[1] == "eval":
    os.environ["E025_FE"] = "1"; sys.argv = ["x", FEB, "pred.pt", f"{MD}/eval.json"]; __file__ = f"{HERE}/fe_msg.py"
    s = open(f"{HERE}/e025_finepos.py").read(); exec(s[:s.index("te = np.arange(n1, N, 5)")])                                  # data, full latents, detector (trained on D1 latents)
    s = open(f"{HERE}/e025_g0v2.py").read(); a = s.index("# ---------- one reader for everything"); exec(s[a:s.index("rP, rO, rM =")]); rP = reader(Yp, iters=6000); say("readers ready")
    def loc(Zx, rows):   # 3x3 cells around every present object
        i, j = np.nonzero(pres[rows]); xy = O[rows][i, j, 1:3]; c = np.clip((xy / 64).astype(int), 0, 7); g = Zx.reshape(len(Zx), -1, 8, 8)
        return np.concatenate([g[i, :, np.clip(c[:, 1] + dy, 0, 7), np.clip(c[:, 0] + dx, 0, 7)] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], 1).astype(np.float32), O[rows][i, j, 5].astype(int), O[rows][i, j, 4].astype(int)
    k = np.nonzero(TR)[0][::4]; X, yc, ys = loc(Z[k], k); X, yc, ys = torch.tensor(X, device=DEV), torch.tensor(yc, device=DEV), torch.tensor(ys, device=DEV); torch.manual_seed(0)
    idn = L.Sequential(L.Linear(X.shape[1], 512), L.SiLU(), L.Dropout(.2), L.Linear(512, 512), L.SiLU(), L.Linear(512, 10)).to(DEV); op = torch.optim.AdamW(idn.parameters(), 1e-3, weight_decay=1e-2)
    for it in range(4000): j = torch.randint(0, len(X), (512,), device=DEV); o_ = idn(X[j]); l = F_.cross_entropy(o_[:, :6], yc[j]) + F_.cross_entropy(o_[:, 6:], ys[j]); op.zero_grad(); l.backward(); op.step()
    idn.eval(); W = windows(); hr = W[:, :3].ravel() + n1; now, fut = W[:, 2] + n1, W[:, 7] + n1; blk = act[W[:, :1] + np.arange(40)].reshape(len(W), 8, 10); full = Z[hr].astype(np.float32); mv = (np.linalg.norm(to_table(O[fut, :, 1:3]) - to_table(O[now, :, 1:3]), axis=-1) > 5) & pres[now] & pres[fut]
    @torch.no_grad()
    def roll(H, B):
        out = []
        for i in range(0, len(W), 256):
            zz, aa = torch.tensor(H.reshape(-1, 3, H.shape[1])[i:i + 256], device=DEV), m.action_encoder(torch.tensor(B[i:i + 256], device=DEV))
            for q_ in range(5): zz = torch.cat([zz, m.predict(zz[:, -3:], aa[:, q_:q_ + 3])[:, -1:]], 1)
            out.append(zz[:, -1])
        return torch.cat(out)
    er = lambda z: np.minimum(match(detect(net, z, thr), fut)[mv], 64) ** 2; e0_ = er(torch.tensor(full[2::3], device=DEV)); e0 = float(e0_.mean()); R = {}; PO = dict(scene=np.nonzero(mv)[0] // 2, still=e0_); perm = np.random.default_rng(1).permutation(len(W))
    for name, H in [("full_latent_32768B", full)] + [(os.path.basename(p)[:-4], np.load(p).astype(np.float32)) for p in sorted(glob.glob(f"{MD}/*.npy"))]:
        T = torch.tensor(H, device=DEV); x, c1, s1 = loc(H, hr)
        with torch.no_grad(): o_ = idn(torch.tensor(x, device=DEV)).cpu().numpy()
        F, D = f1(detect(net, T, thr), hr); near = D[D <= 64]; ef_ = er(roll(H, blk)); PO[name] = ef_; PO[name + "|colour"] = o_[:, :6].argmax(1) == c1; PO["scene_id"] = np.nonzero(pres[hr])[0] // 6; ef, es = float(ef_.mean()), float(er(roll(H, blk[perm])).mean()); pp = rP(T); yy = Yp[hr]
        r = dict(pusher=float(1 - ((pp - yy) ** 2).sum() / ((yy - yy.mean(0)) ** 2).sum()), F1_16px=float(F), median_px=float(np.median(near)) if len(near) else None, colour=float((o_[:, :6].argmax(1) == c1).mean()), shape=float((o_[:, 6:].argmax(1) == s1).mean()), forecast_skill=1 - ef / e0, true_vs_shuffled=1 - ef / es)
        r["pass"] = bool(min(r["pusher"], r["F1_16px"]) >= .85 and min(r["colour"], r["shape"]) >= .9 and r["forecast_skill"] >= .6 and r["true_vs_shuffled"] >= .3); R[name] = r; say(name, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in r.items()})
    json.dump(R, open(f"{MD}/eval.json", "w"), indent=1); np.savez(f"{MD}/eval_items.npz", **PO); say("MSG EVAL DONE")
