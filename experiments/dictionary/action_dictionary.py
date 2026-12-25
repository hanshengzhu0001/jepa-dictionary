"""E008: action-based dictionary (H3). Runs on a laptop from cached latents + the two predictors.

T(z) = zW + b is fitted from n matched frames PLUS unmatched frames (pool A seen only by the sender,
pool B only by the receiver; disjoint episodes, no state labels):
  anchor : T(x_i) = y_i on the matched frames
  spread : T(pool A) should be distributed like pool B (sliced Wasserstein). No actions involved.
  action : imagine then translate = translate then imagine:
           T(rollout_A(z, a)) = rollout_B(T(z), a) for the same actions a, K steps.
  no-squash (iso, added in E009): W^T W = I, because SIGReg gives both latent spaces near-identity covariance.
Controls: spread only; action term with mismatched actions ("wrong"); with all-zero actions ("zero").
Windows 0-499 = dev (tuning), 500-999 = held out (--final).
"""
import argparse, json, os, sys, time
import numpy as np, torch
W_ = os.environ.get("JEPA_LOCAL", os.path.expanduser("~/.cache/jepa_local")) + "/data"
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), W_]
import module as M
from translators import linear
dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
HIST, FUT = 3, 5
G = {"agent": slice(0, 2), "block": slice(2, 4), "angle": slice(4, 6)}

class Pred(torch.nn.Module):
    def __init__(s, name):
        super().__init__()
        s.predictor = M.ARPredictor(num_frames=3, input_dim=192, hidden_dim=192, output_dim=192, depth=6, heads=16, mlp_dim=2048, dim_head=64, dropout=0.1, emb_dropout=0.0)
        s.action_encoder = M.Embedder(input_dim=10, emb_dim=192)
        s.pred_proj = M.MLP(input_dim=192, output_dim=192, hidden_dim=2048, norm_fn=torch.nn.BatchNorm1d)
        s.load_state_dict(torch.load(f"{W_}/pred_{name}.pt", map_location="cpu", weights_only=True), strict=True)
        s.eval().requires_grad_(False).to(dev)
    def roll(s, z, a, steps):
        """z (B,H,192) history, a (B,H-1+steps,10). Returns (B,steps,192)."""
        H = z.shape[1]; e = s.action_encoder(a)
        for k in range(steps):
            lo = max(0, z.shape[1] - 3)
            p = s.predictor(z[:, lo:], e[:, lo:z.shape[1]])[:, -1]
            z = torch.cat([z, s.pred_proj(p)[:, None]], 1)
        return z[:, H:]

t = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=dev)
D = {k: v for k, v in np.load(f"{W_}/latents.npz").items()}
BANK = np.load(f"{W_}/bank.npy")
Yof = lambda S: np.concatenate([S[..., :4], np.sin(S[..., 4:5]), np.cos(S[..., 4:5])], -1)

class Pair:
    def __init__(s, snd, rcv, half):
        s.snd, s.rcv = snd, rcv; s.A, s.B = Pred(snd), Pred(rcv)
        s.X, s.Y = D[f"{snd}_anchor"].astype(float), D[f"{rcv}_anchor"].astype(float)
        s.pa, s.pb = D[f"{snd}_probe"][:3000], D[f"{rcv}_probe"][3000:]          # unmatched pools
        ix = slice(0, 500) if half == "dev" else slice(500, 1000)
        s.H, s.own = D[f"{snd}_test"][ix, :HIST].astype(float), D[f"{rcv}_test"][ix, :HIST].astype(float)
        s.blocks = t(D["blocks"][ix]); Yt = Yof(D["state_test"][ix]); s.now, s.fut = Yt[:, 2], Yt[:, -1]
        s.mv = np.linalg.norm((s.fut - s.now)[:, 2:4], axis=1) > 5
        X, Yp = D[f"{rcv}_probe"].astype(float), Yof(D["state_probe"]); mx, my = X.mean(0), Yp.mean(0); Xc = X - mx
        P = np.linalg.solve(Xc.T @ Xc + 1e-3 * np.trace(Xc.T @ Xc) / 192 * np.eye(192), Xc.T @ (Yp - my))
        s.read = lambda Q: (Q - mx) @ P + my
        s.o, s.fo = s.read(s.own[:, -1]), s.read(s.roll(s.own))
    def roll(s, H):
        with torch.no_grad(): return s.B.roll(t(H), s.blocks[:, :HIST - 1 + FUT], FUT)[:, -1].cpu().numpy().astype(float)
    def score(s, T):
        Hh = T(s.H.reshape(-1, 192)).reshape(s.H.shape); c, f = s.read(Hh[:, -1]), s.read(s.roll(Hh)); out = {}
        for g, q in G.items():
            v = ((s.now - s.now.mean(0))[:, q] ** 2).sum(); r2 = lambda p: 1 - ((p - s.now)[:, q] ** 2).sum() / v
            e = lambda p: ((p - s.fut)[:, q] ** 2).sum(1)[s.mv].mean()
            out[g] = (100 * r2(c) / r2(s.o), 100 * (e(s.now) - e(f)) / (e(s.now) - e(s.fo)))
        return dict(facts=min(v[0] for v in out.values()), future=min(v[1] for v in out.values()), groups=out)

def fit(p, idx, seed, w_spread, w_action, mode="right", steps=600, K=2, lr=3e-3, w_anchor=1.0, iso=0.0, bs=256, W_init=None):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); n = len(idx)
    mx = p.pa.mean(0).astype(float); my = p.pb.mean(0).astype(float)             # means need no matches
    if n >= 4:
        base = linear(p.X[idx], p.Y[idx], seed); W0 = base(np.eye(192) + mx) - base(mx[None]); b0 = base(mx[None])[0]
    else: W0, b0 = 0.3 * np.linalg.qr(rng.standard_normal((192, 192)))[0], my    # too few matches: random start
    if W_init is not None: W0 = W_init
    b = t(b0 if w_spread == 0 else my).clone().requires_grad_(True); W = t(W0).clone().requires_grad_(True)
    mxt, Xa, Ya, PA, PB, bank = t(mx), t(p.X[idx]), t(p.Y[idx]), t(p.pa), t(p.pb), t(BANK)
    opt = torch.optim.Adam([W, b], lr); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    T = lambda z: (z - mxt) @ W + b; hist = []
    for s in range(steps):
        i = torch.as_tensor(rng.integers(0, len(PA), bs), device=dev); z = PA[i]; loss = 0
        if n: la = ((T(Xa) - Ya) ** 2).mean(); loss = loss + w_anchor * la
        if w_spread:
            j = torch.as_tensor(rng.integers(0, len(PB), bs), device=dev)
            R = torch.nn.functional.normalize(torch.randn(192, 256, device=dev), dim=0)
            ls = ((T(z) @ R).sort(0).values - (PB[j] @ R).sort(0).values).pow(2).mean(); loss = loss + w_spread * ls
        if w_action:
            m = bs // 2; k = torch.as_tensor(rng.integers(0, len(bank), m), device=dev); a = bank[k, :K]
            a2 = {"right": a, "wrong": a[torch.randperm(m, device=dev)], "zero": a}[mode]
            if mode == "zero": a = a2 = torch.zeros_like(a)
            with torch.no_grad(): tgt = p.A.roll(z[:m, None], a, K)
            ld = ((p.B.roll(T(z[:m])[:, None], a2, K) - T(tgt)) ** 2).mean(); loss = loss + w_action * ld
        if iso: loss = loss + iso * ((W.T @ W - torch.eye(192, device=dev)) ** 2).sum() / 192
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    Wn, bn = W.detach().cpu().numpy().astype(float), b.detach().cpu().numpy().astype(float)
    f = lambda Q: (Q - mx) @ Wn + bn
    f.losses = dict(anchor=la.item() if n else None, spread=ls.item() if w_spread else None, action=ld.item() if w_action else None)
    return f

def anchors(p, n, k): return np.random.default_rng(100 + k).permutation(len(p.X))[:n]   # same draws as E006

if __name__ == "__main__":
    p = Pair("ours", "released", "dev")
    show = lambda n, s, x="": print(f"{n:34s} facts {s['facts']:7.1f} future {s['future']:7.1f} | " + " ".join(f"{g}={a:.0f}/{b:.0f}" for g, (a, b) in s["groups"].items()), x, flush=True)
    for n in (1024, 64): show(f"linear@{n} (check vs E006)", p.score(linear(p.X[anchors(p, n, 0)], p.Y[anchors(p, n, 0)])))
    i = anchors(p, 64, 0)
    for name, kw in {"spread 1": (1, 0), "spread .1": (.1, 0), "action 1": (0, 1), "both 1/1": (1, 1), "both .1/1": (.1, 1), "both 1/10": (1, 10), "both 1/1 wrong": (1, 1, "wrong")}.items():
        s0 = time.time(); f = fit(p, i, 0, *kw); show(f"64 {name}", p.score(f), {k: v and round(v, 4) for k, v in f.losses.items()} | {"s": round(time.time() - s0)})
