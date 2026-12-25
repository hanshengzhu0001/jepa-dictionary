"""Films of robot step 2 for the README: same planner and messages as many_robot.py run, frames kept. usage: many_film.py TASKS.npz FE_DIR MSG.npy OUT.npz IDX,IDX,..  (env as queue_e028d.sh)"""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); s = open(f"{HERE}/many_robot.py").read(); TK, FE_, MSG, OUTF, IDX = sys.argv[1:6]; IDX = [int(i) for i in IDX.split(",")]
i = s.index("    R = json.load(open(OUT)) if os.path.exists(OUT)"); sys.argv = ["many_robot.py", "run", TK, FE_, "/dev/null", "own"]
s = s[:i].replace("K = {k: K[k][:int(os.environ.get(\"NT\", 10 ** 6))] for k in K.files}", "K = {k: K[k][IDX] for k in K.files}"); assert "[IDX]" in s; exec(compile(s, f"{HERE}/many_robot.py", "exec"))
goal = torch.tensor(np.load(MSG)[IDX].astype(np.float32)).cuda(); W = [start_at(int(q), K["pp"][i])[0] for i, q in enumerate(K["seed"])]; hz, ha = hist0.clone(), torch.tensor(norm(K["hact"]).reshape(N, 2, 10)).cuda(); g = np.random.default_rng(SEED); warm = None; Fr = [[w.render() for w in W]]; St = [[w.state() for w in W]]; D = [[far(w.state(), K["goal"][i, 0]) for i, w in enumerate(W)]]
for b in range(0, BUD // FS, RE):
    warm = cem(cost_fn(hz, ha, goal), N, g, warm); A = np.repeat(warm[:, :RE], FS, 1)
    for q in range(RE):
        for u in range(FS):
            for i, w in enumerate(W): w.step(A[i, q * FS + u])
            St.append([w.state() for w in W]); D.append([far(w.state(), K["goal"][i, 0]) for i, w in enumerate(W)])
            if u in (1, 4): Fr.append([w.render() for w in W])
        hz = torch.cat([hz[:, 1:], encode(np.stack([w.render() for w in W]))[:, None]], 1); ha = torch.cat([ha[:, 1:], torch.tensor(norm(A[:, q * FS:(q + 1) * FS]).reshape(N, 1, 10)).cuda()], 1)
np.savez_compressed(OUTF, frames=np.array(Fr), dist=np.array(D), states=np.array(St), goal_state=K["goal"][:, 0], goal=K["gpx"][:, 0], sender=K["s_hist"][:, -1], idx=IDX); say("FILM", np.array(D).min(0).round())
