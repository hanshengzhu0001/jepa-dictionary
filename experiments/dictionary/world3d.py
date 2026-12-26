"""E031 foundation (2026-12-25): a table in 3D with a wall, seen by two robots from opposite sides. MuJoCo physics and rendering.
World3D(seed): 3-5 pieces (box, cylinder, long box; 6 colours), a wall that hides things, a round tool moved in the table plane (action in [-1,1]^2, 10 Hz, about 2 cm per step).
usage: world3d.py check N OUT.png   -> how often is a piece hidden from one side, how much do pieces move, speed; and example pictures"""
import sys, time, numpy as np, mujoco
COL = ("red", "green", "blue", "yellow", "purple", "orange"); RGB = np.array([(214, 39, 40), (44, 150, 44), (31, 100, 200), (235, 200, 30), (140, 70, 180), (250, 125, 20)]) / 255; HALF = .30   # table half width, m
KIND = ("box", "cylinder", "long"); GEOM = {"box": 'type="box" size=".03 .03 .03"', "cylinder": 'type="cylinder" size=".032 .03"', "long": 'type="box" size=".05 .02 .03"'}
def xml(n, col, kind, wall):
    b = "".join(f'<body name="o{i}" pos="0 0 .03"><joint name="x{i}" type="slide" axis="1 0 0" damping="6" frictionloss=".4"/><joint name="y{i}" type="slide" axis="0 1 0" damping="6" frictionloss=".4"/><joint name="r{i}" type="hinge" axis="0 0 1" damping=".006" frictionloss=".0005"/><geom name="g{i}" {GEOM[KIND[kind[i]]]} mass=".15" friction=".5" rgba="{RGB[col[i]][0]:.3f} {RGB[col[i]][1]:.3f} {RGB[col[i]][2]:.3f} 1"/></body>' for i in range(n)); h = HALF; x, y, a, l = wall
    side = "".join(f'<geom type="box" pos="{p}" size="{s}" rgba=".55 .5 .45 1"/>' for p, s in ((f"{h+.01} 0 .01", f".01 {h+.02} .01"), (f"{-h-.01} 0 .01", f".01 {h+.02} .01"), (f"0 {h+.01} .01", f"{h+.02} .01 .01"), (f"0 {-h-.01} .01", f"{h+.02} .01 .01")))
    cam = lambda nm, s: f'<camera name="{nm}" pos="0 {s * .66:.2f} .64" xyaxes="{-s} 0 0 0 {-s * .72:.3f} .694" fovy="45"/>'
    return f'<mujoco><option timestep=".005" integrator="implicitfast"/><visual><global offwidth="256" offheight="256"/><quality shadowsize="2048"/></visual><asset><texture name="sky" type="skybox" builtin="flat" rgb1=".85 .87 .9" rgb2=".85 .87 .9" width="8" height="8"/></asset><worldbody><light pos="0 0 1.5" dir="0 0 -1" diffuse=".7 .7 .7"/><light pos=".8 .8 1.2" dir="-1 -1 -1.4" diffuse=".3 .3 .3"/><geom name="table" type="box" pos="0 0 -.01" size="{h+.02} {h+.02} .01" rgba=".93 .91 .87 1"/>{side}<geom name="wall" type="box" pos="{x} {y} .09" euler="0 0 {a}" size="{l} .008 .09" rgba=".45 .47 .5 1"/>{cam("near", -1)}{cam("far", 1)}{b}<body name="tool" pos="0 0 .04"><joint name="tx" type="slide" axis="1 0 0"/><joint name="ty" type="slide" axis="0 1 0"/><geom name="tool" type="cylinder" size=".018 .04" mass=".3" rgba=".12 .12 .12 1"/></body></worldbody><actuator><position joint="tx" kp="250" kv="25" forcerange="-15 15"/><position joint="ty" kp="250" kv="25" forcerange="-15 15"/></actuator></mujoco>'
class World3D:
    def __init__(s, seed, wall=True):   # wall=False: same scene, nothing hidden (the wall is sunk far below the table)
        s.g = g = np.random.default_rng(seed); n = s.n = int(g.integers(3, 6)); s.col = g.permutation(6)[:n]; s.kind = g.integers(0, 3, n); s.wall = (g.uniform(-.1, .1), g.uniform(-.06, .06), g.uniform(-20, 20), g.uniform(.10, .15)); x_ = xml(n, s.col, s.kind, s.wall); s.m = mujoco.MjModel.from_xml_string(x_ if wall else x_.replace(' .09" euler=', ' -3" euler=')); s.d = mujoco.MjData(s.m); P = []
        x, y, a, l = s.wall; a = np.radians(a); u = np.array([np.cos(a), np.sin(a)])
        def gap(p): r = p - [x, y]; t = np.clip(r @ u, -l, l); return np.linalg.norm(r - t * u)
        while len(P) < n + 1:
            p = g.uniform(-HALF + .06, HALF - .06, 2)
            if all(np.linalg.norm(p - q) > .115 for q in P) and gap(p) > .065: P.append(p)
        for i in range(n): s.d.qpos[3 * i:3 * i + 3] = *P[i], g.uniform(0, 2 * np.pi)
        s.d.qpos[-2:] = s.d.ctrl[:] = P[n]; mujoco.mj_forward(s.m, s.d); s.new()
    def new(s): g = s.g; s.t, s.left, s.to = int(g.integers(s.n)), int(g.integers(25, 60)), g.uniform(-HALF + .07, HALF - .07, 2)
    def policy(s):   # goes behind a piece and pushes it towards a random place; never sees a goal
        s.left -= 1; s.left < 0 and s.new(); p, o = s.d.qpos[-2:], s.d.qpos[3 * s.t:3 * s.t + 2]; u = lambda v: v / (np.linalg.norm(v) + 1e-6); d = u(s.to - o); r = p - o; side = np.array([-d[1], d[0]])
        a = u(o + d * .03 - p) if r @ d < -.03 and abs(r @ side) < .015 else u(u(o - d * .075 - p) + (1.2 * u(r) if np.linalg.norm(r) < .075 and r @ d > -.04 else 0)); return np.clip(a * s.g.uniform(.5, 1) + s.g.normal(0, .15, 2), -1, 1)
    def step(s, a): s.d.ctrl[:] = np.clip(s.d.qpos[-2:] + .05 * np.clip(a, -1, 1), -HALF + .02, HALF - .02); mujoco.mj_step(s.m, s.d, 20)
    def state(s): return s.d.qpos.copy()
def visible(w, seg, cam):   # share of each piece's own pixels that are really seen (rendered alone against rendered in the scene)
    seg.update_scene(w.d, cam); now = seg.render()[..., 0]; ids = [w.m.geom(f"g{i}").id for i in range(w.n)]; out = []
    old = w.m.geom_rgba[:, 3].copy()
    for k in ids:
        w.m.geom_rgba[:, 3] = 0; w.m.geom_rgba[k, 3] = 1; seg.update_scene(w.d, cam); alone = (seg.render()[..., 0] == k).sum(); w.m.geom_rgba[:, 3] = old; out.append((now == k).sum() / max(alone, 1) if alone else np.nan)
    return out
if __name__ == "__main__":
    N, OUT = int(sys.argv[2]), sys.argv[3]; V, mv, ims, t0, nr = [], [], [], time.time(), 0
    for sd in range(500000, 500000 + N):
        w = World3D(sd); r = mujoco.Renderer(w.m, 224, 224); q = mujoco.Renderer(w.m, 224, 224); q.enable_segmentation_rendering(); S = []
        for t in range(120):
            if t % 5 == 0: S.append(w.state())
            if t % 40 == 20: V.append(np.stack([visible(w, q, c) for c in ("near", "far")], 1))
            if t == 60 and len(ims) < 4: ims.append(np.concatenate([(r.update_scene(w.d, c), r.render())[1] for c in ("near", "far")], 0))
            w.step(w.policy())
        S = np.array(S)[:, :3 * w.n].reshape(len(S), w.n, 3)[..., :2]; mv += [np.linalg.norm(S[5:, i] - S[:-5, i], axis=1) for i in range(w.n)]; assert np.isfinite(S).all() and np.abs(S).max() < .36; r.close(); q.close()
    V = np.concatenate(V); a, b = V[:, 0] < .2, V[:, 1] < .2; print("pieces", len(V), "hidden (< 20%% seen) from near %.0f%%, from far %.0f%%, from exactly one side %.0f%%, from both %.0f%%" % (100 * a.mean(), 100 * b.mean(), 100 * (a ^ b).mean(), 100 * (a & b).mean())); mv = np.concatenate(mv); print("moves > 0.6 cm in 2.5 s: %.0f%% of pieces, median move of those %.1f cm" % (100 * (mv > .006).mean(), 100 * np.median(mv[mv > .006])), "| %.1f s per scene" % ((time.time() - t0) / N))
    from PIL import Image; Image.fromarray(np.concatenate(ims, 1)).resize((1792, 896)).save(OUT)
