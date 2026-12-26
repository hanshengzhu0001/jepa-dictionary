"""E041 main test (rules: docs/decision-log.md 2026-12-26 08:05): forecast sent only at the 8 of 64 places where the sender's experience changed it most, step 1.5, on fresh gliding scenes.
usage: E025_FE=1 E025_DS=e041 know_confirm.py SENDER_BASE RECEIVER_BASE OUT.json CAL.pt   (CAL = latents of the OLD scenes from know_rate.py: code tables only)
Bytes are real: every message is written with an arithmetic coder, read back and compared."""
import os, sys; from math import comb; OUT_, CAL_ = sys.argv[3:5]; sys.argv = sys.argv[:4]; s0 = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "many_know.py")).read(); exec(s0[:s0.index("C = dict(nothing_moves")])
KP, QS, LM, TOT = 8, 1.5, 60, 1 << 16
def pick(m, u): return (m - u).view(len(m), -1, 64).pow(2).sum(1).topk(KP, 1).indices.sort(1).values
def at_(x, i): return torch.gather(x.view(len(x), -1, 64), 2, i[:, None].expand(-1, x.shape[1] // 64, -1))
o = {k: v.cuda().float() for k, v in torch.load(CAL_, weights_only=True).items()}; b = at_(o["m"], pick(o["m"], o["u"])).abs().mean((0, 2)).clamp_min(1e-3).cpu().numpy()
v = np.arange(-LM, LM + 1); F = lambda t: np.where(t < 0, .5 * np.exp(np.minimum(t, 0)), 1 - .5 * np.exp(-np.maximum(t, 0)))   # Laplace cdf
CUM = []
for s in b:
    pr = F((v + .5) * QS / s) - F((v - .5) * QS / s); f_ = np.floor(pr / pr.sum() * (TOT - len(v))).astype(np.int64) + 1; f_[LM] += TOT - f_.sum(); CUM.append(np.concatenate([[0], np.cumsum(f_)]))
CUM = np.array(CUM); TOP, H1, Q1 = (1 << 32) - 1, 1 << 31, 1 << 30
def enc_(sy):   # sy (channels, places) of table indices -> bytes
    lo, hi, pend, bits = 0, TOP, 0, []
    for c, row in enumerate(sy):
        for x in row:
            r = hi - lo + 1; hi = lo + r * int(CUM[c, x + 1]) // TOT - 1; lo = lo + r * int(CUM[c, x]) // TOT
            while True:
                if hi < H1: bits.append(0); bits += [1] * pend; pend = 0
                elif lo >= H1: bits.append(1); bits += [0] * pend; pend = 0; lo -= H1; hi -= H1
                elif lo >= Q1 and hi < 3 * Q1: pend += 1; lo -= Q1; hi -= Q1
                else: break
                lo *= 2; hi = 2 * hi + 1
    pend += 1; bits += [0] + [1] * pend if lo < Q1 else [1] + [0] * pend; return np.packbits(bits).tobytes()
def dec_(by, shape):
    bits = np.unpackbits(np.frombuffer(by, np.uint8)).tolist() + [0] * 64; lo, hi, k = 0, TOP, 32; val = int("".join(map(str, bits[:32])), 2); out = np.zeros(shape, int)
    for c in range(shape[0]):
        cu = CUM[c]
        for j in range(shape[1]):
            r = hi - lo + 1; t = ((val - lo + 1) * TOT - 1) // r; x = int(np.searchsorted(cu, t, "right")) - 1; out[c, j] = x; hi = lo + r * int(cu[x + 1]) // TOT - 1; lo = lo + r * int(cu[x]) // TOT
            while True:
                if hi < H1: pass
                elif lo >= H1: lo -= H1; hi -= H1; val -= H1
                elif lo >= Q1 and hi < 3 * Q1: lo -= Q1; hi -= Q1; val -= Q1
                else: break
                lo *= 2; hi = 2 * hi + 1; val = 2 * val + (bits[k] if k < len(bits) else 0); k += 1
    return out
def one(x): y = enc_(x); return len(y), bool((dec_(y, x.shape) == x).all())
p = roll(RB, hr); m, u = msg[0], msg[1]; ix = pick(m, u); sy = (torch.round(at_(m, ix) / QS).clamp(-LM, LM) + LM).long(); SY = sy.cpu().numpy()
import multiprocessing as mp
with mp.get_context("fork").Pool(4) as P_: rs = P_.map(one, list(SY), chunksize=20)
assert all(r[1] for r in rs), "a message did not read back"; NB = np.array([r[0] for r in rs]) + int(np.ceil(np.log2(comb(64, KP)) / 8)); print(f"BYTES mean {NB.mean():.0f} median {np.median(NB):.0f} max {NB.max()} | all {len(NB)} messages read back exactly", flush=True)
short = p.view(n, -1, 64).clone().scatter_(2, ix[:, None].expand(-1, p.shape[1] // 64, -1), (sy - LM).float() * QS).view(n, -1)
mv = (np.linalg.norm(to_table(O[fut][:, :, 1:3]) - to_table(O[now][:, :, 1:3]), axis=-1) > 5) & pres[now] & pres[fut]; gl = mv & np.isin(O[now][:, :, 5], (0, 2, 4)); sc = np.nonzero(mv)[0] // 2; er = lambda z: np.minimum(match(detect(net, z, thr), fut)[mv], 64) ** 2
C = dict(nothing_moves=torch.tensor(hr[:, 2]).cuda(), short=short, pictures_plan=p, full=m, unknowing=u, been_there=roll(RS, hr), real_future=torch.tensor(hr[:, 7]).cuda()); E = {k: er(z) for k, z in C.items()}
g = gl[mv]; rng = np.random.default_rng(0); S_ = np.unique(sc); at = [np.nonzero(sc == x)[0] for x in S_]; BS = [np.concatenate([at[k] for k in rng.integers(0, len(S_), len(S_))]) for _ in range(2000)]; J = dict(bytes=dict(mean=float(NB.mean()), max=int(NB.max())))
for nm, k in (("all moving", np.ones(len(sc), bool)), ("gliding colours", g), ("other colours", ~g)):
    sk = lambda c, j: 1 - (E[c][j] * k[j]).sum() / (E["nothing_moves"][j] * k[j]).sum(); al = np.arange(len(sc)); J[nm] = {c: float(sk(c, al)) for c in E}; print(f"CONFIRM {nm} ({k.sum()} pieces, {len(S_)} scenes):", {c: round(x, 3) for c, x in J[nm].items()}, flush=True)
    for x, y in (("short", "pictures_plan"), ("short", "unknowing"), ("short", "full")): d = [sk(x, j) - sk(y, j) for j in BS]; J[nm][f"{x}-{y}"] = [float(sk(x, al) - sk(y, al)), *map(float, np.quantile(d, [.025, .975]))]; print(f"CONFIRM {nm}: {x} minus {y}: {J[nm][f'{x}-{y}'][0]:+.3f} ({J[nm][f'{x}-{y}'][1]:+.3f}, {J[nm][f'{x}-{y}'][2]:+.3f})", flush=True)
json.dump(J, open(OUT_, "w"), indent=1); torch.save({k: z.half().cpu() for k, z in C.items()}, OUT_.replace(".json", ".pt")); print("CONFIRM DONE")
