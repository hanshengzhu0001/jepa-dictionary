"""Draws assets/experience.png from results/e041 (no numbers typed by hand)."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 12, "text.color": "#1d2433", "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})
f, ax = plt.subplots(1, 2, figsize=(12.5, 4.2), sharey=True)
for a, n, t in ((ax[0], "vjepa21_to_dinov3", "V-JEPA 2.1 tells DINOv3"), (ax[1], "dinov3_to_vjepa21", "DINOv3 tells V-JEPA 2.1")):
    d = json.load(open(f"{R}/results/e041/{n}.json")); b = d["bytes"]["mean"]; d = d["all moving"]
    rows = [("pictures_plan", "Pictures + plan", "#eb6834"), ("unknowing", "Sender without the experience", "#c6ccd8"), ("short", "Short message (8 of 64 places)", "#1d62b5"), ("full", "Full latent, 32,768 bytes", "#8fb4e3"), ("been_there", "Receiver after 4,000 own scenes", "#c6ccd8")]
    for i, (k, l, c) in enumerate(rows):
        a.barh(i, d[k], .62, color=c); a.text(d[k] + .015, i, f"{d[k]:.2f}" + (f"   {b:.0f} bytes" if k == "short" else ""), va="center", fontweight="bold" if k == "short" else "normal")
    a.set_yticks(range(5), [r[1] for r in rows]); a.tick_params(length=0); a.set_xlim(0, 1); a.set_title(t, loc="left", fontweight="bold", fontsize=13); a.set_xlabel("Forecast skill (1 = perfect, 0 = nothing moves)")
ax[0].invert_yaxis(); f.tight_layout(w_pad=3); f.savefig(f"{R}/assets/experience.png", dpi=180, facecolor="white")
