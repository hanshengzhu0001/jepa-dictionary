"""E037 (2026-12-25): does a sender's EXPERIENCE of a place, sent as an imagined goal latent, help a robot that has never been there? Rules: docs/decision-log.md 23:45.
glide_robot.py pick OUT.npz N IN.npz..  : keep tasks whose goal-1 piece is a gliding colour (red, blue, purple)
glide_robot.py gate E032.json           : exit 0 if E032 is positive in this direction
glide_robot.py score RESULTS.json [NONE.json]"""
import sys, json, numpy as np
m = sys.argv[1]
if m == "pick":
    K = [dict(np.load(f)) for f in sys.argv[4:]]; K = {k: np.concatenate([x[k] for x in K]) for k in K[0]}; i = np.arange(len(K["seed"])); p = K["piece"][:, 0]; col = K["s0"][:, 2:38].reshape(-1, 6, 6)[i, p, 5]; j = i[np.isin(col, (0, 2, 4))]; assert len(set(K["seed"])) == len(i); print("tasks", len(i), "gliding goal piece", len(j), "| median push", np.median(K["moved"][j, 0]).round()); j = j[:int(sys.argv[3])]; assert len(j) == int(sys.argv[3]), "too few tasks"; np.savez(sys.argv[2], **{k: v[j] for k, v in K.items()})
if m == "gate":
    J = json.load(open(sys.argv[2]))["all moving"]; a, b = J["message-rival_pictures_plan"], J["message-message_unknowing_sender"]; print("message - pictures+plan", np.round(a, 3), "| message - unknowing sender", np.round(b, 3)); sys.exit(0 if a[1] > 0 and b[1] > 0 else 1)
if m == "score":
    r = json.load(open(sys.argv[2])); s = {k: np.array(v["best"]) < 20 for k, v in r.items()}; n = len(s["message"]); I = np.random.default_rng(0).integers(0, n, (10000, n)); q = lambda x: f"({np.quantile(x, .025):.1f}, {np.quantile(x, .975):.1f})"
    for k in s: print(f"GLIDE {k:12s} {100 * s[k].mean():.1f}% {q(100 * s[k][I].mean(1))} median worst piece {np.median(r[k]['best']):.0f} px")
    for a, b in (("message", "image_plan"), ("message", "unknowing"), ("message", "mlp"), ("real", "message"), ("own", "real"), ("own", "message"), ("own", "image_plan")):
        if a in s and b in s: d = 100 * (s[a].astype(float) - s[b]); print(f"GLIDE {a} minus {b}: {d.mean():+.1f} {q(d[I].mean(1))} | only {a} {(s[a] & ~s[b]).sum()}, only {b} {(s[b] & ~s[a]).sum()}")
    if len(sys.argv) > 3: z = np.array(json.load(open(sys.argv[3]))["none"]["best"]) < 20; print(f"GLIDE none (first {len(z)}): {100 * z.mean():.0f}% | own on the same: {100 * s['own'][:len(z)].mean():.0f}%")
if m == "advise":
    r = json.load(open(sys.argv[2])); s = {k: np.array(v["best"]) < 20 for k, v in r.items()}; n = len(s["advised"]); I = np.random.default_rng(0).integers(0, n, (10000, n)); q = lambda x: f"({np.quantile(x, .025):.1f}, {np.quantile(x, .975):.1f})"
    for k in s: print(f"ADV {k:10s} {100 * s[k].mean():.1f}% {q(100 * s[k][I].mean(1))} | still there at the end {100 * (np.array(r[k]['end']) < 20).mean():.0f}% | median {np.median(r[k]['best']):.0f} px")
    for b in ("alone", "unknowing"):
        if b in s: d = 100 * (s["advised"].astype(float) - s[b]); print(f"ADV advised minus {b}: {d.mean():+.1f} {q(d[I].mean(1))} | only advised {(s['advised'] & ~s[b]).sum()}, only {b} {(s[b] & ~s['advised']).sum()}")
