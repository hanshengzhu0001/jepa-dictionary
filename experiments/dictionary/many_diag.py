"""Why do the robots miss their own goal (E028 step 1, dev tasks only)? For each task, at the start, 5 blocks ahead (= exactly the recorded solution's length):
imagined cost of the RECORDED solution vs imagined cost of the plan the search finds (several search sizes), and what those plans really do in the simulator.
Search at fault: found cost > recorded cost. Model or cost at fault: found cost <= recorded cost, but the piece really ends far away.
usage: many_diag.py TASKS.npz FE_DIR OUT.json"""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); s = open(f"{HERE}/many_robot.py").read(); TK, FE_, OUTJ = sys.argv[1:4]
i = s.index('if __name__ == "__main__" and mode == "run":'); j = s.index("    R = json.load(open(OUT)) if os.path.exists(OUT)"); sys.argv = ["many_robot.py", "run", TK, FE_, OUTJ, "own"]; exec(compile(s[:j], f"{HERE}/many_robot.py", "exec"))
ha = torch.tensor(norm(K["hact"]).reshape(N, 2, 10)).cuda(); goal = own[:, 0]
def imagine(blk):   # blk (N, H, 10) normalised
    z = hist0; act = wm.action_encoder(torch.cat([ha, torch.tensor(blk).cuda()], 1))
    for q in range(H): z = torch.cat([z, wm.predict(z, act[:, q:q + 3])[:, -1:]], 1)[:, -3:]
    return z[:, -1]
def real(A):   # A (N, 25, 2) -> worst piece px, moved piece px, encoded end
    W = [(start_at(int(q), K["pp"][i]) if "pp" in K else start(int(q)))[0] for i, q in enumerate(K["seed"])]
    for u in range(A.shape[1]): [w.step(A[i, u]) for i, w in enumerate(W)]
    S = np.stack([w.state() for w in W]); return np.array([far(a, g[0]) for a, g in zip(S, K["goal"])]), np.linalg.norm(S[:, :2] - K["goal"][:, 0, :2], axis=1), encode(np.stack([w.render() for w in W]))
d2 = lambda a, b: ((a - b) ** 2).mean(1).cpu().numpy(); med = lambda x: round(float(np.median(x)), 3); R = {}
B = lambda A: norm(A).reshape(N, H, 10); rec = K["gact"][:, 0]; held = np.repeat(rec.reshape(N, 5, FS, 2).mean(2), FS, 1); still = np.zeros((N, H * FS, 2))
say("imagined cost of doing nothing", med(d2(imagine(B(still)), goal)))
def show(n, A, sec=0):
    im = imagine(B(A)); c = d2(im, goal); px, pu, z = real(A); R[n] = dict(cost=c.tolist(), px=px.tolist(), pusher=pu.tolist(), real_cost=d2(z, goal).tolist(), im_err=d2(im, z).tolist())
    say(f"{n:18s} imagined cost {med(c)} | real cost {med(d2(z, goal))} | imagination error {med(d2(im, z))} | worst piece {np.median(px):.0f} px, within 20: {100 * (px < 20).mean():.0f}% | pusher {np.median(pu):.0f} px | {sec:.0f}s")
if "pp" not in K and H == 5: show("recorded", rec); show("recorded, held", held)
f_ = cost_fn(hist0, ha, goal)
for ns, ni, nk in [tuple(map(int, q.split("x"))) for q in os.environ.get("SIZES", "128x5x16,256x6x25").split(",")]:
    NS, NI, NK = ns, ni, nk; t = time.time(); A = np.repeat(cem(f_, N, np.random.default_rng(0), None), FS, 1); n = f"search {ns}x{ni}"; show(n, A, time.time() - t)
    if "recorded, held" in R: say("   found a plan that looks better than the held recorded one in", round(100 * float((np.array(R[n]["cost"]) < np.array(R["recorded, held"]["cost"])).mean())), "% of tasks")
json.dump(R, open(OUTJ, "w")); say("DIAG DONE")
