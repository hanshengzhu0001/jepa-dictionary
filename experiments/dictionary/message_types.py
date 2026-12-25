"""E020 (offline): what must a message contain for the receiver to know the sender's PRESENT and its FUTURE 5 steps (25 frames) ahead? Exploratory.
Dictionaries: frozen E015 maps on splits 4-6. Future score: 0 = assume nothing moves, 100 = receiver's own 3 latents + the true actions."""
from twinfree import *
R = {}
for a, b, s in (("ours2", "released", 4), ("ours", "ours2", 5), ("ours", "released", 6)):
    z = np.load(f"../../results/e015/final_{a}_{b}_split{s}.npz")
    for p, T in ((Split(a, b, s, 0), lambda q: (q - z["mx"]) @ z["W"] + z["my"]), (Split(b, a, s, 1), lambda q: (q - z["my"]) @ z["V"] + z["mx"])):
        M_ = T(p.H.reshape(-1, 192)).reshape(p.H.shape); A = p.blocks[:, :HIST - 1 + FUT]; g0 = A.clone(); g0[:, HIST - 1:] = 0          # future actions unknown (average action); past ones known
        def roll(h, act): 
            with torch.no_grad(): return p.read(p.B.roll(t(h), act, FUT)[:, -1].cpu().numpy().astype(float))
        e = lambda f, q: ((f - p.fut)[:, q] ** 2).sum(1)[p.mv].mean(); sc_ = lambda f: min(100 * (e(p.now, q) - e(f, q)) / (e(p.now, q) - e(p.fo, q)) for q in G.values())
        one = np.repeat(M_[:, -1:], 3, 1)
        for nm, f in (("1 latent", roll(one, g0)), ("1 latent + planned actions", roll(M_[:, -1:], A[:, HIST - 1:])), ("3 latents (short video)", roll(M_, g0)), ("3 latents + planned actions", roll(M_, A)), ("receiver's own 3 latents, no actions", roll(p.own, g0))): R.setdefault(nm, []).append(sc_(f))
for k, v in R.items(): print(f"{k:40s} future mean {np.mean(v):5.0f}  worst {min(v):5.0f}  all {[round(x) for x in v]}")
os.makedirs("../../results/e020", exist_ok=True); json.dump(R, open("../../results/e020/message_types.json", "w"))
