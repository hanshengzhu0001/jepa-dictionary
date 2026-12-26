"""E032: does the imagined future of a sender that KNOWS the place beat the sender's pictures + plan imagined by a receiver that has never been there?
usage: E025_FE=1 E025_DS=e032 many_know.py SENDER_BASE_DIR RECEIVER_BASE_DIR OUT.json   (…_slip next to each = the model that has lived in the gliding world, and its latents of the test scenes)
All futures are read by the receiver's own piece detector (fitted on receiver latents). Error: squared px, capped at 64, pieces that move > 5 px. skill = 1 - error / error of 'nothing moves'."""
import os, sys, json, numpy as np, torch, torch.nn as nn_; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); SB, RB, OUTJ = [x.rstrip("/") for x in sys.argv[1:4]]; SS, RS = SB + "_slip", RB + "_slip"
os.environ["FE_DIR"] = RS; os.environ["MSG_DIR"] = "/tmp/know_unused"; from fe_msg import windows; from fe_common import FEPredictor
sys.argv = ["x", RS, "pred.pt", OUTJ]; s = open(f"{HERE}/e025_finepos.py").read(); exec(s[:s.index("te = np.arange(n1, N, 5)")])   # data of the gliding world, receiver latents, detector `net`
G_ = dict(np=np, torch=torch, L=nn_, F=torch.nn.functional, IT=6000, tok=lambda z: z.view(len(z), -1, 64).transpose(1, 2), unt=lambda p: p.transpose(1, 2).reshape(len(p), -1)); t2 = open(f"{HERE}/fe_translate2.py").read(); exec(t2[t2.index("class Same("):t2.index("class Mix(")] + t2[t2.index("def fit("):t2.index('save("mean"')], G_)
W = windows(); n = len(W); rows = W + n1; now, fut = rows[:, 2], rows[:, 7]; raw = act[rows[:, :1] + np.arange(40) - (0 if len(act) == N else n1)] * asd + amu; hs = np.load(f"{SS}/test.npy", mmap_mode="r")[W.ravel()].astype(np.float32).reshape(n, 8, -1); hr = Z[rows.ravel()].astype(np.float32).reshape(n, 8, -1)
@torch.no_grad()
def roll(d, h, wt="pred.pt"):   # model of directory d, 5 steps ahead from 3 frames
    c = torch.load(f"{d}/{wt}", map_location="cpu", weights_only=True); w = FEPredictor(c=c["c"]).cuda().eval(); w.load_state_dict(c["state_dict"]); me = np.load(f"{d}/d1_meta.npz"); b = torch.tensor(((raw - me["amu"]) / me["asd"]).reshape(n, 8, 10).astype(np.float32)).cuda(); o = []
    for i in range(0, n, 256):
        z, a = torch.tensor(h[i:i + 256, :3]).cuda(), w.action_encoder(b[i:i + 256])
        for q in range(5): z = torch.cat([z, w.predict(z, a[:, q:q + 3])[:, -1:]], 1)[:, -3:]
        o.append(z[:, -1])
    return torch.cat(o)
T = [roll(SS, hs), roll(SB, hs), torch.tensor(hs[:, 7]).cuda(), torch.tensor(hs[:, 2]).cuda()]; a, b = [torch.from_numpy(np.load(f"{d}/pool.npy")[:3600]).cuda().float() for d in (SB, RB)]; msg = G_["fit"](G_["Same"], a, b, torch.cat(T), 1e-3).view(4, n, -1)
mv = (np.linalg.norm(to_table(O[fut][:, :, 1:3]) - to_table(O[now][:, :, 1:3]), axis=-1) > 5) & pres[now] & pres[fut]; gl = mv & np.isin(O[now][:, :, 5], (0, 2, 4)); sc = np.nonzero(mv)[0] // 2; er = lambda z: np.minimum(match(detect(net, z, thr), fut)[mv], 64) ** 2
C = dict(nothing_moves=torch.tensor(hr[:, 2]).cuda(), message=msg[0], rival_pictures_plan=roll(RB, hr), message_unknowing_sender=msg[1], receiver_been_there=roll(RS, hr), real_future=torch.tensor(hr[:, 7]).cuda(), message_real_future=msg[2]); FEW = [n for n in os.environ.get("FEW", "").split(",") if n]; C.update({f"receiver_{n}_scenes": roll(RS, hr, f"pred_n{n}.pt") for n in FEW}); E = {k: er(z) for k, z in C.items()}; g = gl[mv]; rng = np.random.default_rng(0); S_ = np.unique(sc); at = [np.nonzero(sc == x)[0] for x in S_]; BS = [np.concatenate([at[k] for k in rng.integers(0, len(S_), len(S_))]) for _ in range(2000)]
J = {}
for nm, k in (("all moving", np.ones(len(sc), bool)), ("gliding colours", g), ("other colours", ~g)):
    sk = lambda c, j: 1 - (E[c][j] * k[j]).sum() / (E["nothing_moves"][j] * k[j]).sum(); al = np.arange(len(sc)); J[nm] = {c: float(sk(c, al)) for c in E}; print(f"KNOW {nm} ({k.sum()} pieces):", {c: round(v, 3) for c, v in J[nm].items()}, flush=True)
    for x, y in (("message", "rival_pictures_plan"), ("message", "message_unknowing_sender"), ("receiver_been_there", "message"), *[("message", f"receiver_{n}_scenes") for n in FEW]): d = [sk(x, j) - sk(y, j) for j in BS]; J[nm][f"{x}-{y}"] = [float(sk(x, al) - sk(y, al)), *map(float, np.quantile(d, [.025, .975]))]; print(f"KNOW {nm}: {x} minus {y}: {J[nm][f'{x}-{y}'][0]:+.3f} ({np.quantile(d, .025):+.3f}, {np.quantile(d, .975):+.3f})", flush=True)
json.dump(J, open(OUTJ, "w"), indent=1); print("KNOW DONE")
