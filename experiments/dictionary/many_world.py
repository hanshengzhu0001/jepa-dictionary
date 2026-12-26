"""E024: many-object pushing world (our own build of the SLIM idea, arXiv 2610.03137, from its text). Pymunk physics, OpenCV drawing.
usage: many_world.py OUT.h5 main|heldout|twins N_SCENES FRAMES_PER_SCENE SEED"""
import sys, numpy as np, pymunk, cv2
SHAPES = ("disc", "square", "triangle", "plus"); COLOURS = ("red", "green", "blue", "yellow", "purple", "orange")
RGB = np.array([(214, 39, 40), (44, 150, 44), (31, 100, 200), (235, 200, 30), (140, 70, 180), (250, 125, 20)]); HELD = {(0, 2), (2, 1), (3, 3), (5, 0)}   # (colour, shape) pairs never in the main data
import os; V = os.environ.get("MW_VERSION", "1")   # 1 = E024 world (unchanged); 2 = E025 tuned world (bigger bodies, contact-heavy policy); 3 = v2 with pieces about 2x larger
SZ, OUT_PX, ZR, NMAX = 512, 224, 38, 6; RO, RP = (15, 14) if V == "1" else (45, 30) if V in ("3", "4") else (int(os.environ.get("MW_RO", 22)), int(os.environ.get("MW_RP", 18)))   # v3 (2026-12-22 evening): pieces about 2x larger, so each covers several 14 px patches
SLIP = os.environ.get("MW_SLIP") == "1"   # E032: red, blue and purple pieces glide on after a push; nothing in a still picture shows it
SPEED = 100 if V == "1" else float(os.environ.get("MW_SPEED", 150)); LEFT = (8, 30) if V == "1" else tuple(int(x) for x in os.environ.get("MW_LEFT", "20,50").split(","))
MOVES = ["push", "push", "push", "orbit", "wander", "graze"] if V == "1" else os.environ.get("MW_MOVES", "push,push,push,graze").split(",")
def polys(s):
    r = RO
    if s == 1: a = r * .886; return [[(-a, -a), (a, -a), (a, a), (-a, a)]]
    if s == 2: return [[(1.25 * r * np.cos(k), 1.25 * r * np.sin(k)) for k in np.pi / 2 + np.arange(3) * 2 * np.pi / 3]]
    if s == 3: a, b = 1.1 * r, .4 * r; return [[(-a, -b), (a, -b), (a, b), (-a, b)], [(-b, -a), (b, -a), (b, a), (-b, a)]]
class World:
    def __init__(s, seed, kind="main"):
        s.g = g = np.random.default_rng(seed); s.sp = pymunk.Space(); s.sp.damping = .5; w = s.sp.static_body
        for a, b in (((0, 0), (SZ, 0)), ((SZ, 0), (SZ, SZ)), ((SZ, SZ), (0, SZ)), ((0, SZ), (0, 0))): e = pymunk.Segment(w, a, b, 6); e.elasticity, e.friction = .2, .5; s.sp.add(e)
        n = int(g.integers(3, NMAX + 1)); s.col = g.permutation(6)[:n]; s.shp = g.integers(0, 4, n)
        for i in range(n):
            while (s.col[i], s.shp[i]) in HELD: s.shp[i] = g.integers(0, 4)
        if kind == "heldout": s.col, s.shp = s._plant(n)
        if kind == "twins": s.col[1], s.shp[1] = s.col[0], s.shp[0]
        s.zc = g.permutation(6)[:2]; s.zp = np.array(s._place(2, 2 * ZR + 10, ZR + 12, []));
        if V == "4": n, s.col, s.shp = 4, np.array([0, 1, 2, 3]), np.array([0, 1, 3, 2]); s.zc = np.array([4, 5]); s.zp = np.array([[110., 110.], [402., 402.]])   # v4 plain world (diagnostic only): every scene has the same pieces and zones; only positions differ
        P = s._place(n + 1, 2 * RO + 14, 45, [])
        s.pusher = s._body(P[0], 5); s.sp.add(s.pusher, s._sh(pymunk.Circle(s.pusher, RP))); s.obj = []
        for i in range(n):
            b = s._body(P[i + 1], 8); b.angle = g.uniform(0, 2 * np.pi); b.velocity_func = lambda bd, gr, d, dt, k=.99 if SLIP and int(s.col[i]) in (0, 2, 4) else .85: pymunk.Body.update_velocity(bd, gr, k * d, dt); s.obj.append(b)
            s.sp.add(b, *[s._sh(q) for q in ([pymunk.Circle(b, RO)] if s.shp[i] == 0 else [pymunk.Poly(b, v) for v in polys(s.shp[i])])])
        s._new_move()
    def _plant(s, n):
        h = sorted(HELD)[s.g.integers(4)]; k = np.nonzero(s.col == h[0])[0]; j = k[0] if len(k) else 0; s.col[j], s.shp[j] = h; return s.col, s.shp
    def _place(s, n, gap, m, P):
        while len(P) < n:
            p = s.g.uniform(m, SZ - m, 2)
            if all(np.hypot(*(p - q)) > gap for q in P): P.append(p)
        return P
    def _body(s, p, m): b = pymunk.Body(m, pymunk.moment_for_circle(m, 0, RO)); b.position = tuple(map(float, p)); return b
    def _sh(s, q): q.friction, q.elasticity = .6, .1; return q
    def _new_move(s): g = s.g; s.move = g.choice(MOVES); s.left = int(g.integers(*LEFT)); s.t = int(g.integers(len(s.obj))); s.dir = g.uniform(0, 2 * np.pi); s.zone = int(g.integers(2)); s.sgn = g.choice([-1, 1]); s.off = g.uniform(8, 20) * s.sgn
    def policy(s):
        """one scripted action in [-1, 1]^2; it never sees a goal"""
        s.left -= 1
        if s.left < 0: s._new_move()
        p, o = np.array(s.pusher.position), np.array(s.obj[s.t].position); u = lambda v: v / (np.linalg.norm(v) + 1e-6)
        if s.move == "wander": a = np.array([np.cos(s.dir), np.sin(s.dir)])
        elif s.move == "orbit": d = u(p - o); a = u(np.array([-d[1], d[0]]) * s.sgn + (55 - np.linalg.norm(p - o)) / 30 * d)
        else:
            d = u(s.zp[s.zone] - o); side = np.array([-d[1], d[0]]) * (s.off if s.move == "graze" else 0); bk = o - d * 38 + side; rel = p - o
            a = u(o + side + d * 20 - p) if rel @ d < -20 and abs(rel @ np.array([-d[1], d[0]]) - (s.off if s.move == "graze" else 0)) < 10 else u(u(bk - p) + (1.2 * u(p - o) if np.linalg.norm(p - o) < 40 and rel @ d > -20 else 0))
        return np.clip(a * s.g.uniform(.5, 1) + s.g.normal(0, .15, 2), -1, 1)
    def step(s, a):
        """one environment step = 10 physics substeps at 10 Hz; PD control to a target up to 40 px away, speed cap SPEED px/s (100 in v1)"""
        tg = np.array(s.pusher.position) + 40 * np.clip(a, -1, 1)
        for _ in range(10):
            v = np.array(s.pusher.velocity) + (100 * (tg - np.array(s.pusher.position)) - 20 * np.array(s.pusher.velocity)) * .01; n = np.linalg.norm(v); s.pusher.velocity = tuple(map(float, v * min(1, SPEED / (n + 1e-9)))); s.sp.step(.01)
    def state(s):
        """pusher xy | 6 x (present, x, y, angle, shape, colour) | 2 x (x, y, colour)"""
        O = np.zeros((NMAX, 6)); O[:, 4:] = -1
        for i, b in enumerate(s.obj): O[i] = 1, *b.position, b.angle % (2 * np.pi), s.shp[i], s.col[i]
        return np.r_[s.pusher.position, O.ravel(), np.c_[s.zp, s.zc].ravel()]
    def render(s):
        K = 2; im = np.full((SZ * K, SZ * K, 3), 245, np.uint8); I = lambda v: np.round(np.asarray(v) * K).astype(np.int32)
        for p, c in zip(s.zp, s.zc): a, b = I(p - ZR), I(p + ZR); q = (.72 * 245 + .28 * RGB[c]); cv2.rectangle(im, a.tolist(), b.tolist(), q.tolist(), -1); cv2.rectangle(im, a.tolist(), b.tolist(), (.45 * 245 + .55 * RGB[c]).tolist(), 6)
        for i, b in enumerate(s.obj):
            c = RGB[s.col[i]].tolist()
            if s.shp[i] == 0: cv2.circle(im, I(b.position).tolist(), RO * K, c, -1, cv2.LINE_AA)
            else:
                R = np.array([[np.cos(b.angle), -np.sin(b.angle)], [np.sin(b.angle), np.cos(b.angle)]])
                for v in polys(s.shp[i]): cv2.fillPoly(im, [I(np.array(v) @ R.T + np.array(b.position))], c, cv2.LINE_AA)
        cv2.circle(im, I(s.pusher.position).tolist(), RP * K, (40, 40, 40), -1, cv2.LINE_AA); return cv2.resize(im, (OUT_PX, OUT_PX), interpolation=cv2.INTER_AREA)
def scene(q):
    seed, kind, nf = q; w = World(seed, kind); T = np.linspace(0, 119, nf).astype(int); F, S = [], []
    for t in range(120):
        if t in T: F.append(w.render()); S.append(w.state())
        w.step(w.policy())
    return np.stack(F), np.stack(S)
def episode(q):
    """every step with its action (for world-model training): frames[t], state[t], action[t] taken after frame t"""
    seed, kind, L = q; w = World(seed, kind); F, S, A, R = [], [], [], []
    for t in range(L): F.append(w.render()); S.append(w.state()); R.append((*w.pusher.position, *w.pusher.velocity)); a = w.policy(); A.append(a); w.step(a)
    return np.stack(F), np.stack(S).astype(np.float32), np.stack(A).astype(np.float32), np.array(R, np.float32)
if __name__ == "__main__":
    import h5py; from multiprocessing import Pool; cv2.setNumThreads(1); out, kind, n, nf, sd = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:6])
    with Pool(4) as pool, h5py.File(out, "w") as h:
        px = h.create_dataset("pixels", (n * nf, OUT_PX, OUT_PX, 3), "u1", chunks=(1, OUT_PX, OUT_PX, 3), compression="lzf"); st = h.create_dataset("state", (n * nf, 44), "f8"); h["scene"] = np.repeat(np.arange(n), nf); h.attrs["kind"], h.attrs["seed"] = kind, sd
        for i, (F, S) in enumerate(pool.imap(scene, [(sd + k, kind, nf) for k in range(n)], 8)): px[i * nf:(i + 1) * nf], st[i * nf:(i + 1) * nf] = F, S
    print(out, kind, n * nf, "frames")
