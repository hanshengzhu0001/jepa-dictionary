import sys; from action_dictionary import *
p = Pair("ours", "released", "dev")
def run(name, n, draws=3, **kw):
    S = []
    for k in range(draws):
        i = anchors(p, n, k); S.append(p.score(linear(p.X[i], p.Y[i], k) if not kw else fit(p, i, k, **kw)))
    print(f"n={n:3d} {name:26s} facts {np.mean([s['facts'] for s in S]):7.1f} {[round(s['facts']) for s in S]} future {np.mean([s['future'] for s in S]):7.1f} {[round(s['future']) for s in S]}", flush=True)
for n in (32, 16, 8):
    run("linear", n)
    run("both", n, w_spread=1, w_action=1)
    run("both, 2000 steps", n, w_spread=1, w_action=1, steps=1500)
run("both wrong actions", 32, w_spread=1, w_action=1, mode="wrong")
run("both zero actions", 32, w_spread=1, w_action=1, mode="zero")
run("spread only", 32, w_spread=1, w_action=0)
