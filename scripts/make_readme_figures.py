"""README figures, drawn from results/ (no numbers typed by hand). usage: python scripts/make_readme_figures.py [film.npz]"""
import json, os, sys, numpy as np, cv2, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.patches import FancyBboxPatch
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); os.chdir(R); sys.path.insert(0, "experiments/dictionary")
INK, SUB, GRID, OURS, PIC, LIN, NEU = "#1d2433", "#5d6778", "#e6e9ef", "#2a78d6", "#eb6834", "#8a94a6", "#c6ccd8"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.edgecolor": NEU, "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": SUB, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200, "savefig.facecolor": "white"})
J = lambda p: json.load(open(f"results/{p}.json"))
def translation():
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True); N = [1024, 3600, 14400]
    for a, base, more, img, ttl in ((ax[0], "vjepa21_c256_tilt2_xl_D_to_Vtilt", "vjepa21_c256_tilt2_xl_D_to_Vtilt_more", "vjepa21_c256_tilt2_xl_img_top_to_Vtilt", "Top-down DINOv3 to tilted V-JEPA 2.1"), (ax[1], "dinov3_c256_xl_Vtilt_to_D", "dinov3_c256_xl_Vtilt_to_D_more", "dinov3_c256_xl_img_tilt_to_D", "Tilted V-JEPA 2.1 to top-down DINOv3")):
        fut = lambda f, k: [100 * J(f"e027/{f}")[k % n]["forecast_skill"] / J(f"e027/{f}")["full_latent_32768B"]["forecast_skill"] for n in N]
        L = [(fut(base, "attn_n%05d"), OURS, "o", "Our translated latent"), (fut(img, "attn_n%05d"), PIC, "s", "Sender's picture, same translator"), (fut(more, "whole_linear_n%05d"), LIN, "^", "Linear map, whole latent")]
        for y, c, m, l in L: a.plot(N, y, color=c, marker=m, ms=8, lw=2, label=l, zorder=3)
        a.axhline(80, color=INK, lw=1, ls=(0, (4, 3))); a.text(1000, 74 if "D_to_Vtilt" in base else 82, "pass mark 80", fontsize=9, color=INK)
        if "Vtilt_to_D" in base: v = J("e027/dinov3_c256_xl_img_straight_to_D"); s = 100 * v["straight"]["forecast_skill"] / v["full_latent_32768B"]["forecast_skill"]; a.axhline(s, color=PIC, lw=1.5, ls=":"); a.text(14800, s + 1.5, "picture straightened with known camera angle", fontsize=9, color=SUB, ha="right")
        a.set_xscale("log"); a.set_xticks(N, ["1,024", "3,600", "14,400"]); a.minorticks_off(); a.set_ylim(-5, 104); a.grid(axis="y", color=GRID); a.set_title(ttl, loc="left", fontsize=12, fontweight="bold", color=INK); a.set_xlabel("Matched moments used to fit the translator")
    ax[0].set_ylabel("Future score (100 = receiver's own latent)"); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, frameon=False); fig.tight_layout(rect=(0, .07, 1, 1)); fig.savefig("assets/translation.png"); plt.close(fig)
def robot():
    rng = np.random.default_rng(0); I = rng.integers(0, 100, (10000, 100)); fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
    rows = [("image_plan", "Sender's pictures + plan", PIC), ("own", "Receiver's own goal latent", NEU), ("real_mlp", "Translated real goal", OURS), ("imag_mlp", "Translated imagined goal", OURS), ("imag_whole", "Linear map, whole latent", LIN), ("imag_linear", "Linear map, patch by patch", LIN), ("replay", "Copied actions", NEU), ("none", "No message", NEU)]
    for a, m, t in ((ax[0], "dinov3", "V-JEPA 2.1 tells DINOv3"), (ax[1], "vjepa21", "DINOv3 tells V-JEPA 2.1")):
        r = J(f"e028/re5_test3_{m}_c256")
        for i, (k, l, c) in enumerate(rows):
            if k not in r: a.text(1, i, "running", va="center", fontsize=9, color=SUB); continue
            s = 100. * (np.array(r[k]["best"]) < 20); lo, hi = np.quantile(s[I].mean(1), [.025, .975]); v = s.mean(); a.barh(i, v, .62, color=c, zorder=2); a.plot([lo, hi], [i, i], color=INK, lw=1.4, zorder=3); a.text(max(hi, v) + 2, i, f"{v:.0f}%", va="center", fontweight="bold" if c == OURS else None)
        a.set_yticks(range(len(rows)), [x[1] for x in rows]); a.set_xlim(0, 92); a.grid(axis="x", color=GRID); a.set_axisbelow(True); a.set_title(t, loc="left", fontsize=12, fontweight="bold"); a.set_xlabel("Goal reached, % of 100 new tasks (line: 95% interval)")
    ax[0].invert_yaxis(); fig.tight_layout(); fig.savefig("assets/robot_messages.png"); plt.close(fig)
def views(img):
    os.environ["FE_CAM"] = "tilt"; import fe_view as V; S = np.diag([224 / 512, 224 / 512, 1.]); return cv2.warpPerspective(cv2.resize(img, (672, 672), interpolation=cv2.INTER_CUBIC), np.diag([672 / 512, 672 / 512, 1]) @ V.H @ np.diag([512 / 672, 512 / 672, 1]), (672, 672), flags=cv2.INTER_AREA, borderValue=(89, 89, 89))
def overview(f):
    now, goal = f["sender"][0], f["goal"][0]; fig = plt.figure(figsize=(13, 5.2)); a = fig.add_axes([0, 0, 1, 1]); a.set_xlim(0, 13); a.set_ylim(0, 5.2); a.axis("off")
    def pic(im, x, y, w, t): b = fig.add_axes([x / 13, y / 5.2, w / 13, w / 5.2]); b.imshow(im, interpolation="lanczos"); b.set_xticks([]); b.set_yticks([]); [s.set_visible(True) or s.set_color(NEU) for s in b.spines.values()]; a.text(x + w / 2, y - .2, t, ha="center", fontsize=10, color=SUB)
    def box(x, y, w, h, t, s, c, fc="white"): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec=c, lw=1.8)); a.text(x + w / 2, y + h / 2 + .15, t, ha="center", va="center", fontweight="bold", fontsize=11); a.text(x + w / 2, y + h / 2 - .22, s, ha="center", va="center", fontsize=9, color=SUB)
    arr = lambda x, y, u, v, c=INK: a.annotate("", (u, v), (x, y), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.8, shrinkA=0, shrinkB=0))
    a.text(.3, 4.85, "SENDER", fontweight="bold", color=PIC); a.text(.3, 2.25, "RECEIVER", fontweight="bold", color=OURS)
    pic(cv2.resize(now, (672, 672), interpolation=cv2.INTER_CUBIC), .3, 3.05, 1.6, "what it sees"); box(2.5, 3.3, 2.1, 1.1, "Frozen encoder A", "DINOv3 or V-JEPA 2.1", PIC); box(5.2, 3.3, 2.1, 1.1, "Predictor A", "imagines its own plan", PIC); box(7.9, 3.3, 2.1, 1.1, "Imagined goal", "latent, 8 x 8 x 256", PIC, "#fdf0ea")
    arr(1.95, 3.85, 2.45, 3.85); arr(4.65, 3.85, 5.15, 3.85); arr(7.35, 3.85, 7.85, 3.85); arr(8.95, 3.25, 8.95, 1.82, OURS); a.text(9.1, 2.52, "learned dictionary,\nfitted on moments\nboth have seen", fontsize=9.5, va="center", color=INK)
    pic(cv2.resize(f["frames"][0][0], (672, 672), interpolation=cv2.INTER_CUBIC), .3, .45, 1.6, "its own start"); box(2.5, .7, 2.1, 1.1, "Frozen encoder B", "the other encoder", OURS); box(5.2, .7, 2.1, 1.1, "Predictor B + search", "plans to match the goal", OURS); box(7.9, .7, 2.1, 1.1, "Translated goal", "in B's own latent space", OURS, "#eaf2fc")
    arr(1.95, 1.25, 2.45, 1.25); arr(4.65, 1.25, 5.15, 1.25); arr(7.85, 1.25, 7.35, 1.25, OURS); a.plot([6.25, 6.25, 11.5, 11.5], [.65, .28, .28, .5], color=INK, lw=1.8, solid_joinstyle="round"); arr(11.5, .35, 11.5, .62)
    pic(cv2.resize(goal, (672, 672), interpolation=cv2.INTER_CUBIC), 10.75, .7, 1.6, ""); a.text(11.55, 2.4, "goal reached\nin the world", ha="center", va="bottom", fontsize=10, color=SUB); fig.savefig("assets/overview.png"); plt.close(fig)
    fig, ax = plt.subplots(1, 4, figsize=(12.5, 3.5)); im = [cv2.resize(now, (672, 672), interpolation=cv2.INTER_CUBIC), views(now), cv2.resize(f["goal"][3], (672, 672), interpolation=cv2.INTER_CUBIC), views(f["goal"][3])]
    for b, x, t in zip(ax, im, ("Scene 1, top-down camera", "Scene 1, tilted camera", "Scene 2, top-down camera", "Scene 2, tilted camera")): b.imshow(x); b.set_xticks([]); b.set_yticks([]); b.set_title(t, fontsize=10.5, loc="left", color=INK); [s.set_visible(True) or s.set_color(NEU) for s in b.spines.values()]
    fig.tight_layout(); fig.savefig("assets/world.png", dpi=150); plt.close(fig)
def film(f):
    from PIL import Image, ImageDraw, ImageFont; F, D, G = f["frames"], f["dist"], f["goal"]; S, P, T = 168, 10, 26; font = ImageFont.truetype(matplotlib.get_data_path() + "/fonts/ttf/DejaVuSans.ttf", 12); st = [0] + [5 * k + u + 1 for k in range((len(F) - 1) // 2) for u in (1, 4)]; out = []
    W, H = 3 * (2 * S + 4) + 4 * P, 2 * (S + T) + 3 * P
    for k in range(len(F)):
        im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im)
        for i in range(6):
            x, y = P + (i % 3) * (2 * S + 4 + P), P + (i // 3) * (S + T + P); ok = D[:st[k] + 1, i].min() < 20
            im.paste(Image.fromarray(G[i]).resize((S, S), 1), (x, y + T)); im.paste(Image.fromarray(F[k][i]).resize((S, S), 1), (x + S + 4, y + T)); d.text((x, y + 7), "goal", fill=SUB, font=font); d.text((x + S + 4, y + 7), "receiver: reached" if ok else f"receiver: step {st[k]}", fill="#127a4b" if ok else SUB, font=font)
            if ok: d.rectangle((x + S + 4, y + T, x + 2 * S + 3, y + T + S - 1), outline="#1a9c62", width=3)
        out.append(im.quantize(96))
    out[0].save("assets/robot.gif", save_all=True, append_images=out[1:], duration=[700] + [130] * (len(out) - 2) + [2200], loop=0); print("gif reached", (D.min(0) < 20).sum(), "of 6", os.path.getsize("assets/robot.gif") // 1000, "KB")
if __name__ == "__main__":
    translation(); robot()
    if len(sys.argv) > 1: f = dict(np.load(sys.argv[1])); overview(f); film(f)
