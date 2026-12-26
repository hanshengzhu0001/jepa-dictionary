"""E028 robot test in the many-object world (2026-12-24): does a robot reach a goal that it is given only as a latent message?
many_robot.py tasks OUT.npz SEED0 N       : tasks from replayed scenes (CPU). From the same start, two goals: 25 steps later a DIFFERENT single piece has been pushed 40-160 px, the others moved < 10 px.
many_robot.py moved TASKS.npz OUT.npz     : step 2 tasks: same pieces and goals, but the receiver's pusher starts somewhere else (copying the sender's actions no longer works)
many_robot.py oracle TASKS.npz OUT.json   : same planner with the TRUE simulator and true positions instead of a world model (known answer: is the task solvable by this planner? CPU)
many_robot.py run TASKS.npz FE_DIR OUT.json COND[,COND..]   : plan with the world model in FE_DIR (FE_CAM = its camera). Conditions:
   own (receiver's own latent of goal 1), wrong (its own latent of goal 2, scored on both goals), none (average latent), replay (recorded actions of goal 1, no model), random, or NAME=file.npy (N x 16384 translated messages).
Success = within BUD (default 50) steps, at any step, EVERY piece is within 20 px of its place in the goal. The pusher is not scored. The robot never sees the goal picture, only the message."""
import os, sys, json, time; os.environ["MW_VERSION"] = "3"; import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from many_world import World; import arm_ctrl as AC; mv = lambda w, u: w.step(AC.to_a(np.array(w.pusher.position), np.asarray(u)) if AC.ON else u)   # CTRL=arm: plans are joint commands (E029)
HERE = os.path.dirname(os.path.abspath(__file__)); T0, GO, BUD, FS, H = 30, 25, int(os.environ.get("BUD", 50)), 5, int(os.environ.get("HZ", 5)); t00 = time.time(); say = lambda *a: print(f"[{time.time() - t00:5.0f}s]", *a, flush=True)
def start(seed, frames=False):   # deterministic replay of the scene up to step T0
    w = World(seed); F, A = [], []
    for t in range(T0):
        if frames and t in (T0 - 10, T0 - 5): F.append(w.render())
        a = w.policy(); A.append(a); w.step(a)
    if frames: F.append(w.render())
    return w, F, np.array(A)
def start_at(seed, pp, frames=False):   # sender's scene at T0, then the pusher is put at pp and stands still for 10 steps (gives the receiver its own 3 history frames)
    w, _, _ = start(seed); w.pusher.position = tuple(map(float, pp)); w.pusher.velocity = (0., 0.); w.sp.reindex_shapes_for_body(w.pusher); F = [w.render()] if frames else []
    for t in range(10):
        w.step(np.zeros(2))
        if frames and t in (4, 9): F.append(w.render())
    return w, F, np.zeros((10, 2))
def objs(st): O = np.asarray(st)[..., 2:38].reshape(*np.shape(st)[:-1], 6, 6); return O[..., 1:3], O[..., 0] > 0
def far(st, g): (a, p), (b, _) = objs(st), objs(g); return np.where(p, np.linalg.norm(a - b, axis=-1), 0).max(-1)   # worst piece, px
def make(seed):
    w, F, A = start(seed, True); s0 = w.state(); n = len(w.obj); out = {}
    for i in np.random.default_rng(seed).permutation(n):
        for z in np.random.default_rng(seed + 1).permutation(2):
            v, _, _ = start(seed); v.move, v.t, v.zone, v.left = "push", int(i), int(z), 10 ** 9; B = []
            for _ in range(GO): a = v.policy(); B.append(a); v.step(a)
            g = v.state(); d = np.linalg.norm(objs(g)[0] - objs(s0)[0], axis=-1)[:n]
            if 40 <= d[i] <= 160 and np.delete(d, i).max() < 10 and i not in out: out[i] = (g, v.render(), np.array(B), d[i])
        if len(out) == 2: k = list(out); return dict(seed=seed, s0=s0, hist=np.stack(F), hact=A[-10:], goal=np.stack([out[q][0] for q in k]), gpx=np.stack([out[q][1] for q in k]), gact=np.stack([out[q][2] for q in k]), moved=np.array([out[q][3] for q in k]), piece=np.array(k))
    return None
if __name__ == "__main__" and sys.argv[1] == "tasks":
    from multiprocessing import Pool; import cv2; cv2.setNumThreads(1); out, s0, N = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); R, tried = [], 0
    with Pool(int(os.environ.get("NW", 6))) as p:
        for r in p.imap(make, range(s0, s0 + 600), 4):
            tried += 1; R += [r] if r else []
            if len(R) == N: break
        p.terminate()
    np.savez(out, **{k: np.stack([r[k] for r in R]) for k in R[0]}); say("tasks", len(R), "from", tried, "scenes; median push", np.median([r["moved"] for r in R])); sys.exit()
MIND, MAXD, CLR = float(os.environ.get('MIND', 120)), float(os.environ.get('MAXD', 1e9)), float(os.environ.get('CLR', 90))   # how far the receiver's pusher is moved, px
def move(q):
    seed, s0 = q; g = np.random.default_rng(seed + 7); o, p = objs(s0); o = o[p]
    for _ in range(500):
        pp = g.uniform(45, 467, 2)
        if np.linalg.norm(o - pp, axis=1).min() > CLR and MIND < np.linalg.norm(pp - s0[:2]) < MAXD:
            w, F, A = start_at(seed, pp, True)
            if far(w.state(), s0) < 3: return pp, np.stack(F), A, w.state()
    return None
if __name__ == "__main__" and sys.argv[1] == "moved":
    from multiprocessing import Pool; import cv2; cv2.setNumThreads(1); K = dict(np.load(sys.argv[2]))
    with Pool(int(os.environ.get("NW", 6))) as p: M = p.map(move, list(zip(map(int, K["seed"]), K["s0"])))
    ok = np.array([m is not None for m in M]); M = [m for m in M if m]; K = {k: v[ok] for k, v in K.items()}; K.update(s_hist=K["hist"], s_hact=K["hact"], pp=np.stack([m[0] for m in M]), hist=np.stack([m[1] for m in M]), hact=np.stack([m[2] for m in M]), s0=np.stack([m[3] for m in M]))
    np.savez(sys.argv[3], **K); say("moved-pusher tasks", ok.sum(), "of", len(ok)); sys.exit()
snap = lambda w: [(tuple(b.position), tuple(b.velocity), b.angle, b.angular_velocity) for b in [w.pusher, *w.obj]]
def back(w, s):
    for b, (p, v, a, q) in zip([w.pusher, *w.obj], s): b.position, b.velocity, b.angle, b.angular_velocity = p, v, a, q
    w.sp.reindex_shapes_for_body(w.pusher); [w.sp.reindex_shapes_for_body(b) for b in w.obj]
NS, NI, NK, RE = int(os.environ.get("NS", 256)), int(os.environ.get("NI", 6)), int(os.environ.get("NK", 25)), int(os.environ.get("RE", 1))   # samples, rounds, elites, blocks executed before planning again
def cem(cost, E, g, warm):   # plans = H blocks, one held 2-D action per block; cost((E, NS, H, 2)) -> (E, NS)
    mu, sd = (np.zeros((E, H, 2)), np.full((E, H, 2), .7)) if warm is None else (np.concatenate([warm[:, RE:], np.zeros((E, RE, 2))], 1), np.full((E, H, 2), .7))
    for _ in range(NI):
        a = np.clip(mu[:, None] + sd[:, None] * g.standard_normal((E, NS, H, 2)), -1, 1); a[:, 0] = np.clip(mu, -1, 1); a = AC.inside(a) if AC.ON else a; c = cost(a); k = np.argsort(c, 1)[:, :NK]; e = np.take_along_axis(a, k[..., None, None], 1); mu, sd = e.mean(1), e.std(1) + .05
    return np.take_along_axis(a, c.argmin(1)[:, None, None, None], 1)[:, 0]
def one_oracle(q):
    seed, goal, pp = q; w = (start(seed) if pp is None else start_at(seed, pp))[0]; g = np.random.default_rng(seed); (go, pr), best, warm = objs(goal), 1e9, None; fin = None
    def cost(a):
        s, c = snap(w), np.zeros(a.shape[1])
        for n, pl in enumerate(a[0]):
            for u in np.repeat(pl, FS, 0): mv(w, u)
            x = w.state(); c[n] = ((objs(x)[0] - go)[pr] ** 2).sum() + .1 * ((x[:2] - goal[:2]) ** 2).sum(); back(w, s)
        return c[None]
    for b in range(0, BUD // FS, RE):
        warm = cem(cost, 1, g, warm)
        for u in np.repeat(warm[0, :RE], FS, 0): mv(w, u); best = min(best, far(w.state(), goal))
    return best
def summary(b): b = np.asarray(b); return f"success {100 * (b < 20).mean():.0f}% (median best distance of the worst piece {np.median(b):.0f} px)"
if __name__ == "__main__":
    mode = sys.argv[1]; K = np.load(sys.argv[2]); K = {k: K[k][:int(os.environ.get("NT", 10 ** 6))] for k in K.files}; N = len(K["seed"]); say(N, "tasks; at the start the worst piece is", np.median([far(a, b[0]) for a, b in zip(K["s0"], K["goal"])]).round(), "px away")
if __name__ == "__main__" and mode == "oracle":
    from multiprocessing import Pool
    with Pool(int(os.environ.get("NW", 6))) as p: b = p.map(one_oracle, [(int(s), g[0], K["pp"][i] if "pp" in K else None) for i, (s, g) in enumerate(zip(K["seed"], K["goal"]))], 1)
    json.dump(dict(best=list(map(float, b))), open(sys.argv[3], "w")); say("ORACLE", summary(b))
if __name__ == "__main__" and mode == "run":
    import torch; from fe_common import FEPredictor; FE, OUT, CONDS = sys.argv[3], sys.argv[4], sys.argv[5].split(","); enc = os.path.basename(FE.rstrip("/")).split("_")[0]; SEED = int(os.environ.get("SEED", 0))
    P_ = {k: torch.tensor(v).cuda() for k, v in np.load(f"{FE}/pca.npz").items() if k != "var_kept"}; me = np.load(f"{FE}/d1_meta.npz"); amu, asd = me["amu"], me["asd"]
    code = open(f"{HERE}/fe_encode.py").read(); lib = open(f"{HERE}/libero_encode.py").read(); sys.argv = ["x", enc, "/tmp"]; exec(lib[lib.index("import os"):lib.index("@torch.no_grad()")]); exec(code[code.index("@torch.no_grad()\ndef grid"):code.index("def run(")]); torch.set_grad_enabled(False)
    encode = lambda px: torch.cat([((torch.einsum("nchw,ck->nkhw", grid(np.ascontiguousarray(px[i:i + 32])) - P_["mu"][None, :, None, None], P_["W"]) - P_["m"][None, :, None, None]) / P_["s"][None, :, None, None]).flatten(1) for i in range(0, len(px), 32)])
    ck = torch.load(f"{FE}/{os.environ.get('WEIGHTS', 'pred.pt')}", map_location="cpu", weights_only=True); wm = FEPredictor(c=ck["c"]).cuda().eval(); wm.load_state_dict(ck["state_dict"]); norm = lambda a: ((a - amu) / asd).astype(np.float32)
    hist0 = encode(K["hist"].reshape(-1, 224, 224, 3)).view(N, 3, -1); own = encode(K["gpx"].reshape(-1, 224, 224, 3)).view(N, 2, -1); mean = torch.tensor(np.load(f"{FE}/d1.npy", mmap_mode="r")[::200].astype(np.float32).mean(0)).cuda()
    say("start and goals encoded; goal-to-start distance", float(((own[:, 0] - hist0[:, 2]) ** 2).mean()), "goal-to-average", float(((own[:, 0] - mean) ** 2).mean()))
    GWS = dict(q.split('=') for q in os.environ['GW'].split(',')) if os.environ.get('GW') else {}; GW = 1.   # E035: GW=cond=file.npy,.. : trust per number of the goal latent (mean 1); other conditions unweighted
    def cost_fn(hz, ha, goal):   # hz (E,3,D), ha (E,2,10) normalised blocks of the two older frames
        def cost(a):
            E, n = a.shape[:2]; blk = torch.tensor(norm(np.repeat(a[..., None, :], FS, 3)).reshape(E, n, H, 10)).cuda(); out = []
            for e in range(0, E, 8):   # 8 tasks x all samples per GPU batch
                k = min(8, E - e); z = hz[e:e + k, None].expand(-1, n, -1, -1).flatten(0, 1); act = wm.action_encoder(torch.cat([ha[e:e + k, None].expand(-1, n, -1, -1), blk[e:e + k]], 2).flatten(0, 1))
                with torch.autocast("cuda", torch.bfloat16):
                    for q in range(H): z = torch.cat([z, wm.predict(z, act[:, q:q + 3])[:, -1:].to(z.dtype)], 1)[:, -3:]
                out.append((((z[:, -1].float().view(k, n, -1) - goal[e:e + k, None]) ** 2) * GW).mean(2))
            return torch.cat(out).cpu().numpy()
        return cost
    assert not AC.ON or (np.abs(K["hact"]).max() == 0 and FE.rstrip("/").endswith("_arm")), "arm controls need a still start and an arm model"
    R = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for c in CONDS:
        name, path = (c.split("=") + [None])[:2]
        if name in R: continue
        GW = torch.tensor(np.load(GWS[name]).astype(np.float32)).cuda() if name in GWS else 1.
        t = time.time(); goal = torch.tensor(np.load(path).astype(np.float32)).cuda()[:N] if path else {"own": own[:, 0], "wrong": own[:, 1]}.get(name, mean[None].expand(N, -1)); W = [(start_at(int(s), K["pp"][i]) if "pp" in K else start(int(s)))[0] for i, s in enumerate(K["seed"])]; g = np.random.default_rng(SEED)
        assert max(np.abs(w.state() - s).max() for w, s in zip(W, K["s0"])) < 1e-3, "replayed start differs"
        hz, ha = hist0.clone(), torch.tensor(norm(K["hact"]).reshape(N, 2, 10)).cuda(); warm, b1, b2, last = None, np.full(N, 1e9), np.full(N, 1e9), None; pe = []
        for b in range(0, BUD // FS, RE):
            if name == "replay": A = np.zeros((N, RE * FS, 2)); r_ = K["gact"][:, 0, b * FS:(b + RE) * FS]; A[:, :r_.shape[1]] = r_
            elif name == "random": A = np.repeat(g.uniform(-1, 1, (N, RE, 2)), FS, 1)
            else: warm = cem(cost_fn(hz, ha, goal), N, g, warm); A = np.repeat(warm[:, :RE], FS, 1)
            for q in range(RE):
                bl = torch.tensor(norm(A[:, q * FS:(q + 1) * FS]).reshape(N, 1, 10)).cuda()
                for u in range(FS):
                    for i, w in enumerate(W): (w.step if name == "replay" else lambda x: mv(w, x))(A[i, q * FS + u]); s = w.state(); b1[i], b2[i] = min(b1[i], far(s, K["goal"][i, 0])), min(b2[i], far(s, K["goal"][i, 1]))
                hz = torch.cat([hz[:, 1:], encode(np.stack([w.render() for w in W]))[:, None]], 1); ha = torch.cat([ha[:, 1:], bl], 1)
        end = [float(far(w.state(), G[0])) for w, G in zip(W, K["goal"])]; R[name] = dict(best=b1.tolist(), best_goal2=b2.tolist(), end=end, minutes=(time.time() - t) / 60); json.dump(R, open(OUT, "w"))
        say(f"{name:10s} goal 1: {summary(b1)} | goal 2: {100 * (b2 < 20).mean():.0f}% | {R[name]['minutes']:.1f} min")
    say("ROBOT DONE")
