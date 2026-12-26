"""Draws assets/flow.png (the whole method), assets/today.png (today's solutions against ours, scores read from results/) and assets/compare.png (what is sent in each comparison)."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets")
INK, MUTE = "#1F2933", "#5D6778"; R, S, N, P = ("#E3EEF8", "#3B82B8"), ("#E2F3EF", "#198F7A"), ("#F3F4F6", "#8A94A3"), ("#FDF0DC", "#C77700")
plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]

def box(ax, x, y, w, h, title, sub="", c=N):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1", fc=c[0], ec=c[1], lw=1.4, zorder=3))
    ax.text(x + w / 2, y + h / 2 + (1.5 if sub else 0) * (1 + .35 * sub.count("\n")), title, ha="center", va="center", fontsize=12, weight="bold", color=INK, zorder=4)
    if sub: ax.text(x + w / 2, y + h / 2 - 1.7, sub, ha="center", va="center", fontsize=10, color=MUTE, zorder=4, linespacing=1.25)

def go(ax, *pts, c=INK, lw=1.6, ls="-"):
    for a, b in zip(pts[:-2], pts[1:-1]): ax.plot([a[0], b[0]], [a[1], b[1]], color=c, lw=lw, ls=ls, solid_capstyle="round", zorder=2)
    ax.annotate("", xy=pts[-1], xytext=pts[-2], arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=14), zorder=2)

def lab(ax, x, y, t, c=MUTE, **k): ax.text(x, y, t, fontsize=k.pop("fontsize", 10), color=c, ha=k.pop("ha", "center"), va="center", **k)

def canvas(w, h, sx, sy):
    f, ax = plt.subplots(figsize=(w, h)); ax.set_xlim(0, sx); ax.set_ylim(0, sy); ax.axis("off"); f.subplots_adjust(0, 0, 1, 1); return f, ax

def flow():
    f, ax = canvas(15, 8, 150, 80)
    for y, h, c, t in ((44, 33, S, "SENDER  has experience the receiver lacks"), (3, 33, R, "RECEIVER  owns the robot and its private goal")):
        ax.add_patch(Rectangle((2, y), 146, h, fc="white", ec=c[1], lw=1, ls=(0, (4, 3)), zorder=0)); lab(ax, 4, y + h - 2.5, t, c[1], ha="left", fontsize=12, weight="bold")
    box(ax, 5, 55, 17, 11, "Camera", "pictures of now")
    box(ax, 28, 55, 19, 11, "Encoder", "frozen, e.g.\nV-JEPA 2.1", S)
    box(ax, 55, 62, 26, 9, "Predictor", "after the experience", S); box(ax, 55, 49, 26, 9, "Predictor", "before the experience", S)
    box(ax, 89, 55, 24, 11, "Dictionary", "sender's latent to\nreceiver's latent", P)
    box(ax, 121, 55, 24, 11, "Pick 8 of 64 places", "where the two\nforecasts differ most", S)
    go(ax, (22, 60.5), (28, 60.5)); go(ax, (47, 60.5), (51, 60.5), (51, 66.5), (55, 66.5)); go(ax, (51, 60.5), (51, 53.5), (55, 53.5))
    go(ax, (81, 66.5), (85, 66.5), (85, 62.5), (89, 62.5)); go(ax, (81, 53.5), (85, 53.5), (85, 58.5), (89, 58.5)); go(ax, (113, 60.5), (121, 60.5))
    box(ax, 5, 14, 17, 11, "Camera", "pictures of now")
    box(ax, 28, 14, 19, 11, "Encoder", "frozen, e.g.\nDINOv3", R)
    box(ax, 55, 14, 26, 11, "Own predictor", "one forecast per\ncandidate plan", R)
    box(ax, 89, 14, 24, 11, "Merge", "8 places from the message,\n56 from its own forecast", R)
    box(ax, 121, 14, 24, 11, "Compare with goal", "in latent space;\nkeep the best plan", R)
    for a, b in ((22, 28), (47, 55), (81, 89), (113, 121)): go(ax, (a, 19.5), (b, 19.5))
    go(ax, (133, 55), (133, 40), (101, 40), (101, 25), c=P[1], lw=2.6); lab(ax, 117, 42, "MESSAGE  a few hundred bytes", P[1], fontsize=11.5, weight="bold"); lab(ax, 117, 37.9, "a forecast in latent form, not a picture", P[1])
    go(ax, (68, 25), (68, 49), c=R[1], ls=(0, (4, 2))); lab(ax, 66.5, 40, "candidate plans", R[1], ha="right")
    go(ax, (133, 14), (133, 7), (13.5, 7), (13.5, 14)); lab(ax, 73, 9, "do the first actions, look again, plan again")
    f.savefig(f"{OUT}/flow.png", dpi=170, facecolor="white"); plt.close(f)

def compare():
    f, ax = canvas(15, 10.4, 150, 104)
    rows = [("1  Alone", "The receiver plans with its own forecast."), ("2  Same encoder", "D' is D with extra experience. Same latent space, so no dictionary."),
            ("3  Drawn forecast (rival)", "The sender draws its forecast. The receiver has to encode the picture again."), ("4  Our message", "The forecast stays a latent. The dictionary translates it.")]
    for k, (t, d) in enumerate(rows):
        y = 80 - 26 * k
        if k: ax.plot([2, 148], [y + 23.2] * 2, color="#D5DAE1", lw=1)
        lab(ax, 3, y + 19.5, t, INK, ha="left", fontsize=14, weight="bold"); lab(ax, 3 + [17, 27, 40, 26][k], y + 19.4, d, ha="left", fontsize=11.5)
        yb, h = y + 3, 11; m = yb + h / 2; box(ax, 3, yb, 17, h, "Picture of now", "+ candidate plan")
        if k == 0: box(ax, 32, yb, 28, h, "D", "encoder + own predictor", R); go(ax, (20, m), (32, m)); go(ax, (60, m), (124, m)); lab(ax, 92, m + 2, "nothing is sent")
        if k == 1: box(ax, 32, yb, 28, h, "D'", "same encoder,\nexperienced predictor", S); go(ax, (20, m), (32, m)); go(ax, (60, m), (124, m), c=S[1], lw=2.4); lab(ax, 92, m + 2, "forecast latent, used as it is", S[1])
        if k == 2:
            box(ax, 32, yb, 24, h, "V", "encoder, experienced\npredictor", S); box(ax, 63, yb, 19, h, "Decoder", "draws the forecast", P); box(ax, 95, yb, 23, h, "D's encoder", "+ clean-up network", R)
            go(ax, (20, m), (32, m)); go(ax, (56, m), (63, m)); go(ax, (82, m), (95, m), c=P[1], lw=2.4); lab(ax, 88.5, m + 2, "small picture", P[1]); go(ax, (118, m), (124, m))
        if k == 3:
            box(ax, 32, yb, 24, h, "V", "encoder, experienced\npredictor", S); box(ax, 63, yb, 19, h, "Dictionary", "V's latent to D's", P)
            go(ax, (20, m), (32, m)); go(ax, (56, m), (63, m)); go(ax, (82, m), (124, m), c=P[1], lw=2.4); lab(ax, 103, m + 2, "short latent message", P[1])
        box(ax, 124, yb, 23, h, "D chooses", "compares with its\nprivate goal", R)
    f.savefig(f"{OUT}/compare.png", dpi=170, facecolor="white"); plt.close(f)

def today():
    J = [json.load(open(os.path.join(OUT, "..", "results", "e041", f"{n}.json"))) for n in ("vjepa21_to_dinov3", "dinov3_to_vjepa21")]; sc = lambda k: [f"{100 * j['all moving'][k]:.0f}" for j in J]
    f, ax = canvas(16, 9.4, 160, 94); ax.set_ylim(-1, 93); X = [101, 113, 129, 147]
    for x, t in zip(X, ("DINOv3\nscore", "V-JEPA 2.1\nscore", "Data sent", "Receiver\npractice")): lab(ax, x, 89, t, INK, fontsize=12, weight="bold")
    lab(ax, 3, 89, "How the lesson travels", INK, ha="left", fontsize=12, weight="bold")
    rows = [("Send pictures", "pictures_plan", ["about 4 KB", "per message"], "none", N, [("Sender", "camera"), ("Receiver", "guesses what happens")], "pictures of now"),
            ("Data centre", "been_there", ["about 180 MB", "once"], "4,000 scenes", N, [("Robots", "upload experience"), ("Data centre", "retrains the receiver's AI"), ("Receiver", "runs the new version")], ""),
            ("Our full forecast", "full", ["32.8 KB", "per message"], "none", S, [("Sender", "forecasts"), ("Dictionary", "translates"), ("Receiver", "uses the forecast")], ""),
            ("Our short message", "short", ["0.3 to 0.4 KB", "per message"], "none", S, [("Sender", "forecasts"), ("Dictionary", "translates"), ("Receiver", "merges 8 of 64 places")], "")]
    for k, (t, key, d, pr, c, bx, arrow) in enumerate(rows):
        y = 65 - 21 * k; hot = k == 3
        ax.add_patch(Rectangle((1, y - 2), 158, 19.5, fc="#E2F3EF" if hot else "white", ec="#D5DAE1", lw=1, zorder=0)); lab(ax, 3, y + 14.4, t, INK, ha="left", fontsize=13, weight="bold")
        w = 25; xs = [3, 34, 65] if len(bx) == 3 else [3, 65]
        for x, (a, b) in zip(xs, bx): box(ax, x, y, w, 10, a, b, (("white", c[1]) if hot else c))
        for a, b in zip(xs, xs[1:]): go(ax, (a + w, y + 5), (b, y + 5), c=c[1], lw=2.2)
        if arrow: lab(ax, 46.5, y + 7.5, arrow)
        for x, v in zip(X, sc(key)): lab(ax, x, y + 7.5, v, INK, fontsize=22, weight="bold")
        lab(ax, X[2], y + 7.5, "\n".join(d), INK, fontsize=12, weight="bold" if hot else "normal"); lab(ax, X[3], y + 7.5, pr, INK, fontsize=12)
    f.savefig(f"{OUT}/today.png", dpi=170, facecolor="white"); plt.close(f)

flow(); today(); compare()
