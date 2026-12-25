"""Translation scores from RECEIVER/xl_TAG/eval.json. usage: fe_score.py DIR...   Facts = lowest of pusher, F1, colour, shape as 100 x (message - constant) / (own - constant); Future = 100 x forecast skill / own forecast skill (floor = nothing moves). Pass: both >= 80."""
import json, sys
for d in sys.argv[1:]:
    R = json.load(open(f"{d}/eval.json")); f, m = R["full_latent_32768B"], R["mean"]; K = ["pusher", "F1_16px", "colour", "shape"]; print("==", d.split("/")[-2], d.split("/")[-1])
    for n, v in R.items():
        s = [100 * (v[k] - m[k]) / (f[k] - m[k]) for k in K]; u = 100 * v["forecast_skill"] / f["forecast_skill"]
        print(f"{n:20s} pusher/F1/colour/shape {s[0]:4.0f} {s[1]:4.0f} {s[2]:4.0f} {s[3]:4.0f} | FACTS {min(s):4.0f} FUTURE {u:4.0f} {'PASS' if min(s) >= 80 and u >= 80 else ''} | raw forecast {v['forecast_skill']:.3f} true-vs-shuffled {v['true_vs_shuffled']:.3f}")
