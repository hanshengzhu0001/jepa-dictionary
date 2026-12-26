"""E033 change A: fit the dictionary on the sender's IMAGINED latents instead of real ones. Offline check: forecast of moving pieces, on test_main and on test_heldout (colour-shape pairs never seen in training).
many_imag.py enc ENC         : 8-frame windows (3 past, 5 future) of the 3,600 dictionary scenes and of both test sets, one model's latents -> {FE}/imag_{pool,main,held}.npz
E025_FE=1 many_imag.py eval SENDER RECEIVER OUT.json
Conditions: old (dictionary fitted on real moments), new (fitted on imagined -> receiver's real latent of the same moment), rival (pictures + plan, imagined by the receiver), rival_fixed (the rival's imagination corrected by the same network on the same moments: change A also repairs forecasts, so the rival gets the same repair), real (translated real future)."""
import os, sys, json, h5py, numpy as np, torch; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); from fe_common import FEPredictor; H5 = os.path.expanduser("~/jepa_data/datasets/e025v3"); mode = sys.argv[1]; FD = lambda e: os.path.expanduser(f"~/jepa_data/fe/{e}_c256{os.environ.get('SFX', '')}")
def model(d): c = torch.load(f"{d}/pred.pt", map_location="cpu", weights_only=True); w = FEPredictor(c=c["c"]).cuda().eval(); w.load_state_dict(c["state_dict"]); return w
if mode == "enc":
    enc = sys.argv[2]; s = open(f"{HERE}/many_rival.py").read(); exec(s[s.index("def encoder("):s.index("def model(")]); f = encoder(enc, f"{FD(enc)}/pca.npz"); w, me = model(FD(enc)), np.load(f"{FD(enc)}/d1_meta.npz")
    for nm, fl in (("pool", "D1"), ("main", "test_main"), ("held", "test_heldout")):
        out = f"{FD(enc)}/imag_{nm}.npz"
        if os.path.exists(out): continue
        with h5py.File(f"{H5}/{fl}.h5") as h, torch.no_grad():
            off, ln = h["ep_offset"][:], h["ep_len"][:]; r = np.random.default_rng(27)
            if nm == "pool": e = 4000 + r.permutation(4000)[:3600]; st = off[e] + r.integers(0, 17, 3600) * 5
            else: st = np.concatenate([o + np.linspace(0, l - 40, 4)[1:3].astype(int) for o, l in zip(off, ln)])
            H, R, I = [], [], []
            for i in range(0, len(st), 32):
                q = st[i:i + 32]; z = f(np.concatenate([np.stack([h["pixels"][int(x) + t] for t in (0, 5, 10, 35)]) for x in q])).view(len(q), 4, -1); a = np.nan_to_num((np.stack([h["action"][x:x + 40] for x in q]) - me["amu"]) / me["asd"]).astype(np.float32).reshape(len(q), 8, 10); ac = w.action_encoder(torch.tensor(a).cuda()); y = z[:, :3]
                for t in range(5): y = torch.cat([y, w.predict(y, ac[:, t:t + 3])[:, -1:]], 1)[:, -3:]
                H.append(z[:, 2].half().cpu().numpy()); R.append(z[:, 3].half().cpu().numpy()); I.append(y[:, -1].half().cpu().numpy())
            S = h["state"][:]; np.savez(out + ".part.npz", now=np.concatenate(H), real=np.concatenate(R), imag=np.concatenate(I), S0=S[st + 10], S1=S[st + 35]); os.replace(out + ".part.npz", out); print("IMAG", enc, nm, len(st), flush=True)
else:
    SN, RN, OUTJ = sys.argv[2:5]; sys.argv = ["x", FD(RN), "pred.pt", OUTJ]; s = open(f"{HERE}/e025_finepos.py").read(); exec(s[:s.index("te = np.arange(n1, N, 5)")]); FD = lambda e: os.path.expanduser(f"~/jepa_data/fe/{e}_c256{os.environ.get('SFX', '')}")
    G = dict(np=np, torch=torch, L=torch.nn, F=torch.nn.functional, IT=6000, tok=lambda z: z.view(len(z), -1, 64).transpose(1, 2), unt=lambda p: p.transpose(1, 2).reshape(len(p), -1)); t2 = open(f"{HERE}/fe_translate2.py").read(); exec(t2[t2.index("class Same("):t2.index("class Mix(")] + t2[t2.index("def fit("):t2.index('save("mean"')], G)
    ld = lambda e, n: {k: (torch.from_numpy(v).cuda().float() if k in ("now", "real", "imag") else v) for k, v in np.load(f"{FD(e)}/imag_{n}.npz").items()}; ps, pr = ld(SN, "pool"), ld(RN, "pool"); T = {n: (ld(SN, n), ld(RN, n)) for n in ("main", "held")}; cat = lambda who, k: torch.cat([T[n][who][k] for n in T]); m_ = len(T["main"][0]["now"])
    a, b = [torch.from_numpy(np.load(f"{FD(e)}/pool.npy")[:3600]).cuda().float() for e in (SN, RN)]; o = G["fit"](G["Same"], a, b, torch.cat([cat(0, "imag"), cat(0, "real")]), 1e-3); k_ = len(o) // 2; C = dict(nothing_moves=cat(1, "now"), old=o[:k_], new=G["fit"](G["Same"], ps["imag"], pr["real"], cat(0, "imag"), 1e-3), rival=cat(1, "imag"), rival_fixed=G["fit"](G["Same"], pr["imag"], pr["real"], cat(1, "imag"), 1e-3), real=o[k_:], receiver_sees_future=cat(1, "real")); J, SAVE = {}, {}
    for n, sl in (("main", slice(0, m_)), ("held", slice(m_, None))):
        s0, s1 = T[n][1]["S0"], T[n][1]["S1"]; O = s1[:, 2:38].reshape(-1, 6, 6); O0 = s0[:, 2:38].reshape(-1, 6, 6); pres = O[..., 0] > 0; mv = (np.linalg.norm(to_table(O[..., 1:3]) - to_table(O0[..., 1:3]), axis=-1) > 5) & pres; E = {k: np.minimum(match(detect(net, z[sl], thr), np.arange(len(O)))[mv], 64) ** 2 for k, z in C.items()}   # match() reads the globals O and pres
        sc = np.nonzero(mv)[0] // 2; rng = np.random.default_rng(0); U = np.unique(sc); at = [np.nonzero(sc == x)[0] for x in U]; BS = [np.concatenate([at[k] for k in rng.integers(0, len(U), len(U))]) for _ in range(2000)]; al = np.arange(len(sc)); SAVE.update({f"{n}|{k}": v for k, v in E.items()}, **{f"{n}|scene": sc}); sk = lambda c, j: 1 - E[c][j].sum() / E["nothing_moves"][j].sum(); J[n] = {c: float(sk(c, al)) for c in E}; print(f"IMAGFIT {SN}->{RN} {n} ({len(sc)} pieces)", {c: round(v, 3) for c, v in J[n].items()}, flush=True)
        for x, y in (("new", "old"), ("new", "rival"), ("new", "rival_fixed")): d = [sk(x, j) - sk(y, j) for j in BS]; ci = np.quantile(d, [.025, .975]); J[n][f"{x}-{y}"] = [float(sk(x, al) - sk(y, al)), *map(float, ci)]; print(f"IMAGFIT {n}: {x} minus {y} {J[n][f'{x}-{y}'][0]:+.3f} ({ci[0]:+.3f}, {ci[1]:+.3f})", flush=True)
    np.savez(OUTJ[:-5] + "_items.npz", **SAVE); json.dump(J, open(OUTJ, "w"), indent=1); print("IMAGFIT DONE", flush=True)
