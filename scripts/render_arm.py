"""3D render of recorded robot runs: a UR5e (MuJoCo Menagerie) holding the round pusher tool. The motion of tool and pieces is the recorded 2-D simulation (many_film.py), replayed exactly;
the arm is added for display by inverse kinematics and took no part in the experiment. usage: render_arm.py FILM.npz MENAGERIE_DIR OUT_DIR TASK[,TASK..] [preview]"""
import os, sys, numpy as np, mujoco; from PIL import Image, ImageDraw, ImageFont
FILM, MEN, OUT, TASKS = sys.argv[1:5]; TASKS = [int(t) for t in TASKS.split(",")]; PRE = len(sys.argv) > 5; f = np.load(FILM); W, H = 1200, 720
K = .62 / 512; TX, TY = 0., .56; RO, RP, ZR, HT = 45 * K, 30 * K, 38 * K, .035; RGB = np.array([(214, 39, 40), (44, 150, 44), (31, 100, 200), (235, 200, 30), (140, 70, 180), (250, 125, 20)]) / 255
xy = lambda p: np.array([(p[0] - 256) * K + TX, -(p[1] - 256) * K])      # table px -> metres, picture up = away from the viewer
def geoms(shape, col, alpha):
    c = "%.3f %.3f %.3f %.2f" % (*RGB[col], alpha); r = RO; h = HT / 2 if alpha == 1 else .0012; m = f'rgba="{c}" contype="0" conaffinity="0"' + (' material="piece"' if alpha == 1 else "")
    if shape == 0: return f'<geom type="cylinder" size="{r} {h}" {m}/>'
    if shape == 1: a = r * .886; return f'<geom type="box" size="{a} {a} {h}" {m}/>'
    if shape == 2: return f'<geom type="mesh" mesh="tri{"" if alpha == 1 else "g"}" {m}/>'
    return f'<geom type="box" size="{1.1 * r} {.4 * r} {h}" {m}/><geom type="box" size="{.4 * r} {.35 * r} {h}" pos="0 {.75 * r} 0" {m}/><geom type="box" size="{.4 * r} {.35 * r} {h}" pos="0 {-.75 * r} 0" {m}/>'
def tri(h): v = [(1.25 * RO * np.cos(k), 1.25 * RO * np.sin(k), z) for z in (-h, h) for k in np.pi / 2 + np.arange(3) * 2 * np.pi / 3]; return " ".join("%.5f" % q for p in v for q in p)
def scene(s, g):
    O, G, Z = s[2:38].reshape(6, 6), g[2:38].reshape(6, 6), s[38:].reshape(2, 3); b = ""
    for z in Z: p = xy(z); b += f'<geom type="box" size="{ZR} {ZR} .0006" pos="{p[0]} {p[1]} .0008" rgba="{" ".join("%.3f" % v for v in RGB[int(z[2])])} .38" contype="0" conaffinity="0"/>'
    for i, o in enumerate(O):
        if o[0] > 0:
            b += f'<body name="p{i}" mocap="true">{geoms(int(o[4]), int(o[5]), 1)}</body>'
            if np.hypot(*(G[i, 1:3] - o[1:3])) > 20: q = xy(G[i, 1:3]); b += f'<body pos="{q[0]} {q[1]} .002" euler="0 0 {-G[i, 3]}">{geoms(int(o[4]), int(o[5]), .42)}</body>'
    e = .62 / 2 + .012
    return f'''<mujoco><compiler angle="radian"/><include file="{os.path.abspath(MEN)}/universal_robots_ur5e/ur5e.xml"/><visual><global offwidth="{W * 2}" offheight="{H * 2}"/><quality shadowsize="8192" offsamples="8"/><headlight ambient=".30 .30 .32" diffuse=".20 .20 .20" specular="0 0 0"/><map znear=".01"/></visual>
<asset><texture name="sky" type="skybox" builtin="gradient" rgb1=".97 .98 1" rgb2=".86 .89 .94" width="256" height="1536"/><material name="piece" specular=".25" shininess=".5"/><material name="top" rgba=".965 .968 .975 1" specular=".1"/><material name="rim" rgba=".20 .24 .31 1"/><material name="floor" rgba=".88 .90 .93 1"/><mesh name="tri" vertex="{tri(HT / 2)}"/><mesh name="trig" vertex="{tri(.0012)}"/></asset>
<worldbody><light pos="-.7 -.9 2.2" dir=".3 .4 -1" directional="true" diffuse=".46 .46 .45" castshadow="true"/><light pos="1.2 -.2 1.8" dir="-.6 .1 -1" diffuse=".12 .12 .14" castshadow="false"/><geom type="plane" size="6 6 .1" pos="0 0 -.42" material="floor" contype="0" conaffinity="0"/>
<geom type="box" size="{e} {e} .02" pos="0 0 -.02" material="top" contype="0" conaffinity="0"/>''' + "".join(f'<geom type="box" size="{a} {c} .028" pos="{x} {y} -.018" material="rim" contype="0" conaffinity="0"/>' for a, c, x, y in ((e + .012, .006, 0, e + .006), (e + .012, .006, 0, -e - .006), (.006, e, e + .006, 0), (.006, e, -e - .006, 0))) + f'''<geom type="cylinder" size=".09 .21" pos="0 {TY} -.215" material="rim" contype="0" conaffinity="0"/>
<body name="tool" mocap="true"><geom type="cylinder" size="{RP} .022" pos="0 0 .024" rgba=".13 .14 .16 1" contype="0" conaffinity="0"/><geom type="cylinder" size=".011 .055" pos="0 0 .095" rgba=".55 .58 .63 1" contype="0" conaffinity="0"/></body>{b}</worldbody></mujoco>'''
def load(x):
    ur = open(f"{MEN}/universal_robots_ur5e/ur5e.xml").read().replace('meshdir="assets"', f'meshdir="{os.path.abspath(MEN)}/universal_robots_ur5e/assets"'); i = ur.index("<worldbody>"); a = x.replace(f'<compiler angle="radian"/><include file="{os.path.abspath(MEN)}/universal_robots_ur5e/ur5e.xml"/>', "")
    ur = ur.replace('<body name="base"', f'<body name="base" pos="0 {TY} 0"', 1) if 'name="base" pos' not in ur else ur; return mujoco.MjModel.from_xml_string(ur.replace("</mujoco>", a[a.index("<mujoco>") + 8:]))
def ik(m, d, p, q):   # attachment site to p, tool axis straight down
    s = m.site("attachment_site").id; J, Jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); d.qpos[:6] = q
    for _ in range(120):
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); R = d.site_xmat[s].reshape(3, 3); e = np.r_[p - d.site_xpos[s], np.cross(R[:, 2], [0, 0, -1.]) + (np.array([.5, 0, 0]) if R[2, 2] > .99 else 0)]
        if np.linalg.norm(e) < 1e-4: break
        mujoco.mj_jacSite(m, d, J, Jr, s); A = np.r_[J, Jr][:, :6]; d.qpos[:6] += np.clip(A.T @ np.linalg.solve(A @ A.T + 1e-4 * np.eye(6), e), -.2, .2)
    return d.qpos[:6].copy(), np.linalg.norm(e[:3])
FT = lambda n, b=False: ImageFont.truetype(__import__("matplotlib").get_data_path() + f"/fonts/ttf/DejaVuSans{'-Bold' if b else ''}.ttf", n)
def label(im, t, k, step, ok, goal):
    d = ImageDraw.Draw(im, "RGBA"); S = 176; x, y = W - S - 28, 28; d.rounded_rectangle((x - 10, y - 10, x + S + 10, y + S + 58), 10, fill=(255, 255, 255, 235), outline=(198, 204, 216, 255), width=1); im.paste(goal.resize((S, S), 1), (x, y)); d.text((x, y + S + 8), "Goal, for viewers only", fill="#5d6778", font=FT(14)); d.text((x, y + S + 27), "robot gets a latent", fill="#c9501f", font=FT(14, True))
    d.rounded_rectangle((28, 28, 400, 124), 10, fill=(255, 255, 255, 235), outline=(198, 204, 216, 255), width=1); d.text((44, 40), "V-JEPA 2.1 world model", fill="#1d62b5", font=FT(19, True)); d.text((44, 68), "acts on a goal that a DINOv3 world", fill="#5d6778", font=FT(16)); d.text((44, 90), "model imagined, sent as a latent", fill="#5d6778", font=FT(16))
    c = "#127a4b" if ok else "#5d6778"; d.rounded_rectangle((28, H - 66, 300, H - 26), 10, fill=(255, 255, 255, 235), outline="#1a9c62" if ok else (198, 204, 216, 255), width=2 if ok else 1); d.text((44, H - 57), f"Task {t + 1}   " + ("goal reached" if ok else f"step {step} of 80"), fill=c, font=FT(17, True)); d.text((W - 26, H - 38), "Faded shape: where the piece should go", fill="#5d6778", font=FT(14), anchor="ra"); return im
import imageio.v2 as iio; os.makedirs(OUT, exist_ok=True); allf = []
for t in TASKS:
    S, D = f["states"][:, t], f["dist"][:, t]; m = load(scene(S[0], f["goal_state"][t])); d = mujoco.MjData(m); m.vis.global_.fovy = 40; r = mujoco.Renderer(m, H * 2, W * 2) if not PRE else mujoco.Renderer(m, H, W); cam = mujoco.MjvCamera(); cam.lookat[:] = [0, .15, .12]; cam.distance, cam.azimuth, cam.elevation = 1.62, 90, -43; q = np.array([1.5708, -1.5708, 1.9, -1.9, -1.5708, 0]); err = 0; hit = np.argmax(D < 20) if (D < 20).any() else 10 ** 9; end = min(len(S) - 1, hit + 6); idx = [0] if PRE else np.arange(0, end + 1e-9, .5); idx = [end / 2] if PRE else idx; goal = Image.fromarray(f["goal"][t]); mc = lambda n: m.body(n).mocapid[0]
    for n, k in enumerate(idx):
        a, b, w = int(k), min(int(k) + 1, len(S) - 1), k - int(k); s = S[a] * (1 - w) + S[b] * w; p = xy(s[:2]); d.mocap_pos[mc("tool")] = [*p, 0]; O, Ob = S[a][2:38].reshape(6, 6), S[b][2:38].reshape(6, 6)
        for i in range(6):
            if O[i, 0] > 0: z = xy(O[i, 1:3] * (1 - w) + Ob[i, 1:3] * w); th = -(O[i, 3] + w * ((Ob[i, 3] - O[i, 3] + np.pi) % (2 * np.pi) - np.pi)); d.mocap_pos[mc(f"p{i}")] = [*z, HT / 2 + .002]; d.mocap_quat[mc(f"p{i}")] = [np.cos(th / 2), 0, 0, np.sin(th / 2)]
        q, e = ik(m, d, np.array([*p, .15]), q); err = max(err, e); mujoco.mj_forward(m, d); r.update_scene(d, cam); im = Image.fromarray(r.render()).resize((W, H), 1); im = label(im, t, k, int(k), k >= hit, goal); allf.append(im)
        if n == 0: allf += [im] * 14
    allf += [im] * 26; print("task", t + 1, "reached at step", hit, "| largest arm error (mm)", round(err * 1000, 2), flush=True); r.close()
    if PRE: im.save(f"{OUT}/preview_{t}.png")
if not PRE:
    with iio.get_writer(f"{OUT}/arm.mp4", fps=30, codec="libx264", quality=8, macro_block_size=8, pixelformat="yuv420p") as w: [w.append_data(np.asarray(i)) for i in allf]
    allf[60].save(f"{OUT}/arm_poster.jpg", quality=90); print(len(allf), "frames")
