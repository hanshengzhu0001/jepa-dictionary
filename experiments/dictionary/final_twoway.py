"""E009 locked check: two-way dictionary, ZERO matched frames, windows 500-999, new starts 10-14."""
from twoway import *
fw, bw = Pair("ours", "released", "final"), Pair("released", "ours", "final"); out = []; m = {}
for k in range(10, 15):
    f, g, o = fit2(fw, bw, np.array([], int), k); a, b = fw.score(f), bw.score(g); out.append((o, a, b)); z = np.zeros((1, 192)); m[f"f{k}W"], m[f"f{k}b"], m[f"g{k}W"], m[f"g{k}b"] = f(np.eye(192)) - f(z), f(z)[0], g(np.eye(192)) - g(z), g(z)[0]
    print(f"start {k} ours->rel {a['facts']:.0f}/{a['future']:.0f} rel->ours {b['facts']:.0f}/{b['future']:.0f} objective {o:.4f}", flush=True)
    json.dump(out, open("../../results/e009/final_twoway.json", "w")); np.savez("../../results/e009/maps_twoway.npz", **m)
from translators import orthogonal
for p in (fw, bw): s = p.score(orthogonal(p.X[:1024], p.Y[:1024])); print(f"rotation fitted on 1024 matches {p.snd}->{p.rcv}: {s['facts']:.0f}/{s['future']:.0f}")
print("END")
