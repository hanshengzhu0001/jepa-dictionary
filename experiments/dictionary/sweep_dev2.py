from action_dictionary import *
p = Pair("ours", "released", "dev")
for n, mode, draws in ((4, "right", 3), (0, "right", 4), (2, "right", 3), (8, "zero", 3), (4, "zero", 3), (8, "wrong", 1)):
    for k in range(draws):
        f = fit(p, anchors(p, n, k), k, 1, 1, mode, steps=1500); s = p.score(f)
        print(f"n={n} {mode:5s} draw {k} facts {s['facts']:7.1f} future {s['future']:7.1f} | " + " ".join(f"{g}={a:.0f}/{b:.0f}" for g, (a, b) in s["groups"].items()), {q: v and round(v, 4) for q, v in f.losses.items()}, flush=True)
print("END")
