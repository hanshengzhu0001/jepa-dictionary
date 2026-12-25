"""E006 step 2: fit dictionaries both ways and score Facts and Future (ADR-0011), with planted faults.

Facts:  receiver's frozen linear state probe on translated latents; R2 per state group.
        score = 100 * R2(message) / R2(receiver's own latents). Floor (mean predictor) is R2 = 0.
Future: receiver's predictor rolled out 5 blocks (25 env steps) from 3 translated latents with the true
        actions; state decoded with the same probe. Floor = true current state held still;
        ceiling = rollout from the receiver's own latents. Reported on windows where the block moved.
The reported score is the WORST state group, so one lost fact cannot hide behind the others.
"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from encode_pair import OUT, HIST, FUT, brains
from translators import METHODS
torch.set_num_threads(2)

d = {k: v.astype(np.float64) if v.dtype == np.float32 else v for k, v in np.load(f"{OUT}/latents.npz").items()}
ANCH, DRAWS = [4, 16, 64, 128, 256, 1024], 5
G = {"agent_pos": slice(0, 2), "block_pos": slice(2, 4), "block_angle": slice(4, 6)}
Yof = lambda S: np.concatenate([S[..., :4], np.sin(S[..., 4:5]), np.cos(S[..., 4:5])], -1)
Yp, Yt = Yof(d["state_probe"]), Yof(d["state_test"])
now, fut = Yt[:, HIST - 1], Yt[:, -1]
moved = np.linalg.norm(fut[:, 2:4] - now[:, 2:4], axis=1) > 5
ms = {k: m.cuda().eval() for k, m in brains().items() if k != "untrained"}
blocks = torch.tensor(d["blocks"], dtype=torch.float32).cuda()

def probe(name):
    X = d[f"{name}_probe"]; mx, my = X.mean(0), Yp.mean(0); Xc = X - mx
    W = np.linalg.solve(Xc.T @ Xc + 1e-3 * np.trace(Xc.T @ Xc) / 192 * np.eye(192), Xc.T @ (Yp - my))
    return lambda Q: (Q - mx) @ W + my, W
P = {k: probe(k) for k in ms}

@torch.no_grad()
def roll(name, H):
    m, z = ms[name], torch.tensor(H, dtype=torch.float32).cuda(); a = m.action_encoder(blocks)
    for s in range(FUT):
        z = torch.cat([z, m.predict(z[:, -HIST:], a[:, s:s + HIST])[:, -1:]], 1)
    return z[:, -1].cpu().numpy().astype(np.float64)

def sq(pred, true, g): return ((pred - true)[:, G[g]] ** 2).sum(1)
def deg(p, t): x = np.arctan2(p[:, 4], p[:, 5]) - np.arctan2(t[:, 4], t[:, 5]); return np.degrees(np.abs((x + np.pi) % (2 * np.pi) - np.pi))
def r2(pred, g): return 1 - sq(pred, now, g).sum() / ((now - now.mean(0))[:, G[g]] ** 2).sum()

def score(recv, H):
    """H: (n, 3, 192) messages already in the receiver's space."""
    pr = P[recv][0]; own = d[f"{recv}_test"][:, :HIST]
    c, o = pr(H[:, -1]), pr(own[:, -1])
    facts = {g: 100 * r2(c, g) / r2(o, g) for g in G}
    fm, fo = pr(roll(recv, H)), pr(roll(recv, own)); future = {}
    for g in G:
        e = lambda p: sq(p, fut, g)[moved].mean()
        future[g] = 100 * (e(now) - e(fm)) / (e(now) - e(fo))
    return {"facts": facts, "future": future, "facts_min": min(facts.values()), "future_min": min(future.values()),
            "block_px": float(np.median(np.linalg.norm((c - now)[:, 2:4], axis=1))), "angle_deg": float(np.median(deg(c, now)))}

def ceilings(recv):
    own = d[f"{recv}_test"][:, :HIST]; o, f = P[recv][0](own[:, -1]), P[recv][0](roll(recv, own))
    return {"probe_r2": {g: r2(o, g) for g in G}, "block_px": float(np.median(np.linalg.norm((o - now)[:, 2:4], axis=1))),
            "angle_deg": float(np.median(deg(o, now))),
            "future_mse": {g: sq(f, fut, g)[moved].mean() for g in G}, "persist_mse": {g: sq(now, fut, g)[moved].mean() for g in G}}

res = {"moved_windows": int(moved.sum()), "pairs": {}}
tr = lambda T, H: T(H.reshape(-1, 192)).reshape(H.shape)
for snd, rcv in [("ours", "released"), ("released", "ours")]:
    X, Y, H = d[f"{snd}_anchor"], d[f"{rcv}_anchor"], d[f"{snd}_test"][:, :HIST]
    r = res["pairs"][f"{snd}->{rcv}"] = {"ceiling": ceilings(rcv), "no_dictionary": score(rcv, H), "curve": {}, "faults": {}}
    print("\n==", snd, "->", rcv, json.dumps(r["ceiling"], default=lambda v: round(float(v), 4)), flush=True)
    show = lambda n, s: print(f"{n:28s} facts {s['facts_min']:7.1f}  future {s['future_min']:7.1f}  block {s['block_px']:5.1f}px  angle {s['angle_deg']:5.1f}deg | "
                              + " ".join(f"{g}={s['facts'][g]:.0f}/{s['future'][g]:.0f}" for g in G), flush=True)
    show("no dictionary", r["no_dictionary"])
    for n in ANCH:
        for name, fit in METHODS.items():
            S = []
            for k in range(DRAWS):
                a = np.random.default_rng(100 + k).permutation(len(X))[:n]
                S.append(score(rcv, tr(fit(X[a], Y[a], k), H)))
            agg = {m: float(np.mean([s[m] for s in S])) for m in ("facts_min", "future_min", "block_px", "angle_deg")}
            agg |= {m: {g: float(np.mean([s[m][g] for s in S])) for g in G} for m in ("facts", "future")}
            agg["draws"] = [[s["facts_min"], s["future_min"]] for s in S]
            r["curve"][f"{name}@{n}"] = agg; show(f"{name}@{n}", agg)
    # planted faults, applied to the best-supported dictionary (linear, 1024)
    a = np.random.default_rng(100).permutation(len(X))[:1024]; T = METHODS["linear"](X[a], Y[a]); M = tr(T, H)
    rng = np.random.default_rng(7); n = len(M); ds = np.roll(np.arange(n), 1)
    W = P[rcv][1]; Q, _ = np.linalg.qr(W[:, G["block_angle"]]); mu = Y[a].mean(0)
    noise = rng.standard_normal(M.shape) * Y[a].std(0)
    U, V, HU = d["untrained_anchor"][a], Y[a], d["untrained_test"][:, :HIST]
    faults = {"healthy": M, "zeroed (average message)": np.broadcast_to(mu, M.shape).copy(), "swapped with other scene": M[ds],
              "random noise, same spread": mu + noise, "angle erased": M - ((M - mu) @ Q) @ Q.T,
              "history reversed": M[:, ::-1].copy(), "shuffled matches": tr(METHODS["linear"](X[a], Y[a][rng.permutation(1024)]), H),
              "untrained sender": tr(METHODS["linear"](U, V), HU)}
    for k, v in faults.items(): r["faults"][k] = score(rcv, v); show("FAULT " + k, r["faults"][k])
    # was the angle really gone? refit readers on erased receiver latents (train: probe set, test: test set)
    from sklearn.neural_network import MLPRegressor
    er = lambda Z: Z - ((Z - mu) @ Q) @ Q.T
    Ztr, Zte = d[f"{rcv}_probe"], d[f"{rcv}_test"][:, HIST - 1]; gs = G["block_angle"]; r["angle_reader"] = {}
    for tag, e in [("intact", lambda Z: Z), ("erased", er)]:
        A, B = e(Ztr), e(Zte); m0, s0 = A.mean(0), A.std(0).mean(); A, B = (A - m0) / s0, (B - m0) / s0
        Wl = np.linalg.solve(A.T @ A + 1e-3 * len(A) * np.eye(192), A.T @ (Yp - Yp.mean(0)))
        net = MLPRegressor(hidden_layer_sizes=(256,), early_stopping=True, max_iter=200, random_state=0).fit(A, Yp[:, gs])
        pn = now.copy(); pn[:, gs] = net.predict(B)
        r["angle_reader"][tag] = {"linear": r2(B @ Wl + Yp.mean(0), "block_angle"), "nonlinear": r2(pn, "block_angle")}
    print("fresh angle readers (R2)", json.dumps(r["angle_reader"], default=float), flush=True)
    json.dump(res, open(f"{OUT}/results.json", "w"), indent=1, default=float)
print("saved")
