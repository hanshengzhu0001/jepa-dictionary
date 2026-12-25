"""Locked check of E008: settings fixed on ours->released windows 0-499, draws 0-4.
Here: windows 500-999, new anchor draws 5-9, both directions. Maps are saved for closed-loop tests."""
from action_dictionary import *
CFG = dict(w_spread=1, w_action=1, steps=1500, K=2)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/e008"); res, maps = {}, {}
for snd, rcv in (("ours", "released"), ("released", "ours")):
    p = Pair(snd, rcv, "final"); tag = f"{snd}->{rcv}"; r = res[tag] = {}
    def rec(name, k, f):
        s = p.score(f); r.setdefault(name, []).append(s)
        print(f"{tag} {name:16s} draw {k} facts {s['facts']:7.1f} future {s['future']:7.1f}", flush=True)
        json.dump(res, open(f"{out}/final.json", "w"), indent=1)
    for n in (4, 16, 64, 256, 1024):
        for k in range(5, 10): i = anchors(p, n, k); rec(f"linear@{n}", k, linear(p.X[i], p.Y[i], k))
    for n in (4, 16, 64):
        for k in range(5, 10):
            f = fit(p, anchors(p, n, k), k, **CFG); rec(f"action@{n}", k, f)
            o = f(np.zeros((1, 192))); maps[f"{tag}|{n}|{k}|W"] = f(np.eye(192)) - o; maps[f"{tag}|{n}|{k}|b"] = o[0]
            np.savez(f"{out}/maps.npz", **maps)
    for k in (5, 6): rec("zero_actions@4", k, fit(p, anchors(p, 4, k), k, mode="zero", **CFG))
print("END")
