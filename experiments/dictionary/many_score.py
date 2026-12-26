"""Scores of robot step 2 (E028), written before the results. usage: many_score.py RESULTS.json   Marks: Usefulness, Listening >= 80 and goal 1 <= 20% when sent goal 2. Paired bootstrap over tasks."""
import json, sys, numpy as np
r = json.load(open(sys.argv[1])); s = {k: np.array(v["best"]) < 20 for k, v in r.items()}; s2 = {k: np.array(v["best_goal2"]) < 20 for k, v in r.items()}; n = len(next(iter(s.values()))); rng = np.random.default_rng(0); I = rng.integers(0, n, (10000, n)); q = lambda x: f"({np.quantile(x, .025):.0f}, {np.quantile(x, .975):.0f})"
for k in s: print(f"{k:12s} goal 1 {100 * s[k].mean():3.0f}% {q(100 * s[k][I].mean(1))}  goal 2 {100 * s2[k].mean():3.0f}%  worst piece median {np.median(r[k]['best']):.0f} px")
u = lambda m, i: 100 * (s[m][i].mean(-1) - s["none"][i].mean(-1)) / np.maximum(s["own"][i].mean(-1) - s["none"][i].mean(-1), 1e-9); A = np.arange(n)
for m in ("imag_mlp", "real_mlp", "image_plan", "rival", "plan_raw", "plan_true", "imag_linear", "imag_whole", "replay"):
    if m in s: print(f"Usefulness {m:12s} {u(m, A):.0f} {q(u(m, I))}")
if "imag2_mlp" in s: l = 100 * s2["imag2_mlp"][I].mean(1) / np.maximum(s["own"][I].mean(1), 1e-9); print(f"Listening {100 * s2['imag2_mlp'].mean() / s['own'].mean():.0f} {q(l)} | goal 1 when sent goal 2: {100 * s['imag2_mlp'].mean():.0f}%")
for a, b in (("imag_mlp", "image_plan"), ("imag_mlp", "imag_linear"), ("imag_mlp", "rival"), ("imag_mlp", "plan_true"), ("imag_mlp", "plan_raw"), ("rival", "plan_raw"), ("imag_mlp", "imag_whole"), ("real_mlp", "imag_mlp"), ("own", "imag_mlp")):
    if a in s and b in s: d = 100 * (s[a].astype(float) - s[b]); print(f"{a} minus {b}: {d.mean():+.0f} points {q(d[I].mean(1))}")
