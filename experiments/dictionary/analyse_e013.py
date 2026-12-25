"""E013 analysis. Rules fixed on 2026-12-19, before any of these runs. 95% intervals resample whole demonstrations, not tries."""
import json, sys, numpy as np
rng = np.random.default_rng(0)
for f in sys.argv[1:]:
    r = json.load(open(f)); dm = np.array(r.pop("demo")); ds = np.unique(dm); groups = [np.nonzero(dm == d)[0] for d in ds]; boots = [np.concatenate([groups[i] for i in rng.integers(0, len(ds), len(ds))]) for _ in range(4000)]
    ci = lambda fn: "[%.0f, %.0f]" % tuple(np.nanpercentile([fn(b) for b in boots], [2.5, 97.5])); allr = np.arange(len(dm)); print(f"\n{f}: {len(dm)} tries, {len(ds)} demonstrations")
    T = {c: np.array(v["true"]) * 100. for c, v in r.items()}; W = {c: np.array(v["sent"]) * 100. for c, v in r.items()}
    for c in r: print(f"  {c:11s} true {T[c].mean():5.1f}% {ci(lambda b: T[c][b].mean())}   wrong {W[c].mean():5.1f}%")
    if {"own_goal", "none"} <= set(T):
        for c in ("zero", "plain1024", "plain64"):
            if c in T: u = lambda b: 100 * (T[c][b].mean() - T["none"][b].mean()) / (T["own_goal"][b].mean() - T["none"][b].mean()); print(f"  USEFULNESS {c}: {u(allr):.0f} {ci(u)} {'PASS' if u(allr) >= 80 else 'below 80'}")
    if "wrong_zero" in r: v = r["wrong_zero"]; n = (np.array(v["end_to_wrong"]) < np.array(v["end_to_true"])) * 100.; print(f"  LISTENING: ends nearer the sent wrong goal in {n.mean():.0f}% {ci(lambda b: n[b].mean())}; reaches true goal {T['wrong_zero'].mean():.0f}%")
