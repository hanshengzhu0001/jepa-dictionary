"""E030 gate and scores on real footage. usage: bridge_eval.py RECEIVER_DIR OUT.json [MESSAGE.npy ...]   (message = all 8 frames of every test window in the receiver's latent, (n*8, 16384))
Readers are fitted once on the receiver's OWN training latents and then frozen. Test = files neither model has seen.
open   : gripper open or closed, balanced accuracy           motion : how far the gripper moves in 2 s (xyz), read from the pictures' latents of the two moments, R2
words  : which objects the instruction names (common object words), mean average precision
future : the receiver's predictor rolls 5 steps (2 s) from 3 frames with the actions; skill = 1 - |predicted change - real change|^2 / |real change|^2 on the quarter of patches that really change most; and the same with another window's actions
Facts of a message = lowest of open / motion / words as 100 x (message - constant) / (own - constant); Future = 100 x skill / own skill. 95% intervals: bootstrap over episodes."""
import os, sys, re, json, collections, numpy as np, pandas as pd, torch, torch.nn as L, torch.nn.functional as F; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from fe_common import FEPredictor
R, OUT, MSG = sys.argv[1], sys.argv[2], sys.argv[3:]; B = os.path.expanduser("~/jepa_data/bridge"); X2 = "2" if R.rstrip("/").endswith("bridge2") else ""; E = pd.read_parquet(f"{B}/episodes{X2}.parquet").reset_index(drop=True); m = np.load(f"{R}/d1_meta.npz"); t = np.load(f"{B}/test{X2}.npz"); n = len(t["e"]); Z = torch.from_numpy(np.load(f"{R}/d1.npy")).cuda(); own = torch.from_numpy(np.load(f"{R}/test.npy")).cuda().float().view(n, 8, -1); torch.manual_seed(0)
STOP = set("the a an of to in on into from and with it at up down put move pick place take left right top bottom side front back near next onto out off inside between middle center corner table counter open close fold turn end edge upper lower towards away then robot arm gripper objects object item is under over behind above below which that them its".split()); tok = lambda s: set(re.findall(r"[a-z]+", s.lower())) - STOP; W = [tok(x) for x in E.task]
ct = collections.Counter(w for e in np.unique(m["e"]) for w in W[e]); cv = collections.Counter(w for e in np.unique(t["e"]) for w in W[e]); words = [w for w, c in ct.most_common(200) if c >= 60 and cv[w] >= 12][:20]; Yw = torch.tensor([[w in s for w in words] for s in W], dtype=torch.float32).cuda()
S = torch.tensor(m["S"]).cuda(); St = torch.tensor(t["S"]).cuda(); cut = .5 * float(S[:, 6].quantile(.05) + S[:, 6].quantile(.95)); ep = torch.tensor(m["ep"]).cuda(); last = int(ep.max()) - 200; hv = ep > last; ei = torch.tensor(m["e"]).cuda()
class Read(L.Module):
    def __init__(s, c, o): super().__init__(); s.n = L.Sequential(L.Dropout(.1), L.Conv2d(c, 192, 1), L.SiLU(), L.Conv2d(192, 192, 3, padding=1), L.SiLU(), L.Conv2d(192, 64, 1), L.SiLU(), L.Flatten(), L.Dropout(.3), L.Linear(4096, 256), L.SiLU(), L.Dropout(.3), L.Linear(256, o))
    def forward(s, z): return s.n(z.view(len(z), -1, 8, 8))
def fit(c, o, inp, tgt, loss, tr, va, IT=4000):
    net = Read(c, o).cuda(); op = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=3e-2); sch = torch.optim.lr_scheduler.OneCycleLR(op, 1e-3, total_steps=IT, pct_start=.1); best = (1e9, None)
    for it in range(1, IT + 1):
        j = tr[torch.randint(0, len(tr), (256,), device="cuda")]
        with torch.autocast("cuda", torch.bfloat16): l = loss(net(inp(j)).float(), tgt(j))
        op.zero_grad(); l.backward(); op.step(); sch.step()
        if it % 250 == 0:
            net.eval()
            with torch.no_grad(): v = float(torch.stack([loss(net(inp(q)).float(), tgt(q)) for q in va.split(512)]).mean())
            if v < best[0]: best = (v, {k: x.clone() for k, x in net.state_dict().items()})
            net.train()
    net.load_state_dict(best[1]); return net.eval()
al = torch.arange(len(Z), device="cuda"); p5 = al[:-5][ep[5:] == ep[:-5]]; dS = lambda j: S[j + 5, :3] - S[j, :3]; sd = dS(p5).std(0); bce = F.binary_cross_entropy_with_logits
opn = fit(256, 1, lambda j: Z[j].float(), lambda j: (S[j, 6:7] > cut).float(), bce, al[~hv], al[hv]); mot = fit(512, 3, lambda j: torch.cat([Z[j], Z[j + 5]], 1).float(), lambda j: dS(j) / sd, lambda a, b: ((a - b) ** 2).mean(), p5[~hv[p5]], p5[hv[p5]]); wrd = fit(256, len(words), lambda j: Z[j].float(), lambda j: Yw[ei[j]], bce, al[~hv], al[hv]); print("readers fitted; words:", words, flush=True)
ck = torch.load(f"{R}/pred.pt", map_location="cpu", weights_only=True); wm = FEPredictor(c=ck["c"]).cuda().eval(); wm.load_state_dict(ck["state_dict"]); torch.set_grad_enabled(False); A = torch.tensor(((t["A"] - m["amu"]) / m["asd"]).astype(np.float32)).cuda(); perm = torch.randperm(n, generator=torch.Generator().manual_seed(1)).cuda()
def roll(H, a):
    o = []
    for i in range(0, n, 128):
        z, e = H[i:i + 128].float(), wm.action_encoder(a[i:i + 128])
        for q in range(5): z = torch.cat([z, wm.predict(z, e[:, q:q + 3])[:, -1:]], 1)[:, -3:]
        o.append(z[:, -1])
    return torch.cat(o)
P = lambda z: z.view(n, 256, 64); dT = P(own[:, 7] - own[:, 2]); en = (dT ** 2).sum(1); mk = (en >= en.quantile(.75, 1, keepdim=True)).float(); den = (en * mk).sum(1)
lab = St[..., 6] > cut; dt = (St[:, 7, :3] - St[:, 2, :3]) / sd; yw = Yw[torch.tensor(t["e"]).cuda()].cpu().numpy(); eps = pd.factorize(t["e"])[0]; G = [np.nonzero(eps == k)[0] for k in range(eps.max() + 1)]; rng = np.random.default_rng(0); BS = [np.concatenate([G[k] for k in rng.integers(0, len(G), len(G))]) for _ in range(500)]
def ap(s, y): o = np.argsort(-s, 0, kind="stable"); y = np.take_along_axis(y, o, 0); c = y.cumsum(0); k = y.sum(0); return float(np.mean(((c / np.arange(1, len(y) + 1)[:, None] * y).sum(0) / np.maximum(k, 1))[k > 0]))
def items(X):   # X (n, 8, D)
    o = torch.stack([opn(X[:, i])[:, 0] > 0 for i in range(8)], 1); r = roll(X[:, :3], A); q = roll(X[:, :3], A[perm]); e = lambda f: ((((P(f - X[:, 2]) - dT) ** 2).sum(1) * mk).sum(1)).cpu().numpy(); mo = mot(torch.cat([X[:, 2], X[:, 7]], 1)); return dict(o=o.cpu().numpy(), m=mo.cpu().numpy(), w=wrd(X[:, 2]).float().cpu().numpy(), f=e(r), s=e(q), lat=((X[:, 2] - own[:, 2]) ** 2).mean(1).cpu().numpy())
lb, dn, dy = lab.cpu().numpy(), den.cpu().numpy(), dt.cpu().numpy()
def score(I, j): o, l = I["o"][j], lb[j]; return dict(open=float(.5 * (o[l].mean() + (~o[~l]).mean())), motion=float(1 - ((I["m"][j] - dy[j]) ** 2).sum() / ((dy[j] - dy[j].mean(0)) ** 2).sum()), words=ap(I["w"][j], yw[j]), future=float(1 - I["f"][j].sum() / dn[j].sum()), shuffled=float(1 - I["f"][j].sum() / I["s"][j].sum()), latent_error=float(I["lat"][j].mean()))
al_ = np.arange(n); O = items(own); so = score(O, al_); base = dict(open=.5, motion=0., words=float(yw.mean(0)[yw.sum(0) > 0].mean())); gates = dict(open=so["open"] >= .85, motion=so["motion"] >= .75, words=so["words"] >= 2 * base["words"], future=so["future"] >= .30, shuffled=so["shuffled"] >= .30)
print("OWN", {k: round(v, 3) for k, v in so.items()}, "constant", base, "| gates", gates, flush=True); J = dict(own=so, constant=base, gates={k: bool(v) for k, v in gates.items()}, n=n); so_b = [score(O, j) for j in BS]
np.savez(OUT[:-5] + "_items.npz", own_f=O["f"], den=dn, eps=eps)
for p in MSG:
    X = torch.from_numpy(np.load(p).astype(np.float32)).cuda().view(n, 8, -1); I = items(X); k = os.path.basename(p)[:-4]; sm = score(I, al_); fa = lambda a, b: min(100 * (a[q] - base[q]) / (b[q] - base[q]) for q in base); fu = lambda a, b: 100 * a["future"] / b["future"]; bs = [score(I, j) for j in BS]; q = lambda f: [float(x) for x in np.quantile([f(a, b) for a, b in zip(bs, so_b)], [.025, .975])]
    J[k] = dict(sm, facts=fa(sm, so), facts_ci=q(fa), future_score=fu(sm, so), future_ci=q(fu)); J[k + "|boot"] = [[fa(a, b), fu(a, b)] for a, b in zip(bs, so_b)]; print(f"{k:28s} Facts {J[k]['facts']:.0f} ({J[k]['facts_ci'][0]:.0f}, {J[k]['facts_ci'][1]:.0f})  Future {J[k]['future_score']:.0f} ({J[k]['future_ci'][0]:.0f}, {J[k]['future_ci'][1]:.0f})  |", {a: round(b, 3) for a, b in sm.items()}, flush=True)
json.dump(J, open(OUT, "w")); print("BRIDGE EVAL DONE", flush=True)
