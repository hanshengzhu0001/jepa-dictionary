"""E013: the robot test without twins, 300 tries per condition (repeat of E007 + zero-match dictionaries).
Starts, goals and wrong goals come ONLY from the split's 45 test demonstrations, which no dictionary saw.
  own_goal  receiver's own latent (ceiling)     zero  zero-match dictionary     plain1024 / plain64  true matches
  none      average latent (floor)              raw   untranslated              wrong_zero / wrong_own  a different goal
Run from le-wm:  closed_loop_tf.py <sender> <receiver> <n> <maps.npz> <f|g> <outdir> <name=ckpt ...> [conds=a,b]
"""
import json, os, sys, time
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from encode_pair import ROOT
from load_lewm import load_lewm
import h5py, hdf5plugin
import stable_pretraining as spt, stable_worldmodel as swm
from sklearn.preprocessing import StandardScaler
from torchvision.transforms import v2 as T
from stable_worldmodel.solver import CEMSolver
torch.set_num_threads(2)

snd, rcv, N, M, DR, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), np.load(sys.argv[4]), sys.argv[5], sys.argv[6]
KV = dict(x.split("=") for x in sys.argv[7:]); CONDS = KV.pop("conds", "own_goal,zero,none,plain1024,wrong_zero,plain64,wrong_own,raw").split(",")
OFF, BUDGET = 25, 50
os.makedirs(OUT, exist_ok=True)
path = f"{OUT}/{snd}_to_{rcv}_n{N}.json"

# --- official starts (same sampling as le-wm/eval.py, seed 42) ---
f = h5py.File(f"{ROOT}/datasets/pusht_expert_train.h5", "r")
ep, st, ln, S = f["episode_idx"][:], f["step_idx"][:], f["ep_len"][:], f["state"][:]
valid = np.nonzero(st <= ln[ep] - OFF - 1)[0]
TEST = np.isin(M["fam"], M["test"]); fam = M["fam"]; valid = valid[TEST[ep[valid]]]; rows = []      # test demonstrations only
wr = lambda a, b: np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)
for q in np.random.default_rng(42).permutation(valid):                                          # keep goals distinguishable from each other
    G_ = S[np.array(rows, int) + OFF]
    if not len(rows) or ((np.linalg.norm(G_[:, :4] - S[q + OFF, :4], axis=1) > 4) | (wr(G_[:, 4], S[q + OFF, 4]) > .05)).all(): rows.append(q)
    if len(rows) == N: break
rows = np.sort(np.array(rows)); assert len(rows) == N and TEST[ep[rows]].all(); print(N, "tries from", len(np.unique(fam[ep[rows]])), "test demonstrations", flush=True)
start, goal = S[rows], S[rows + OFF]
pos = lambda a, b: np.linalg.norm(a[..., :4] - b[..., :4], axis=-1)
ang = lambda a, b: np.abs((a[..., 4] - b[..., 4] + np.pi) % (2 * np.pi) - np.pi)
hit = lambda s, g: (pos(s, g) < 20) & (ang(s, g) < np.pi / 9)          # PushT's own success rule

# --- wrong goals: close to the start, clearly different from the true goal and from the start ---
cand = np.nonzero(TEST[ep])[0]; cand = np.sort(np.random.default_rng(8).choice(cand, min(60000, len(cand)), replace=False))
wrong = []
for s, g, fm in zip(start, goal, fam[ep[rows]]):
    c = S[cand]; far = np.minimum(pos(c, g), pos(c, s))
    cost = pos(c, s) + 60 * ang(c, s) + 1e6 * ((far < 60) | np.isin(cand, wrong) | (fam[ep[cand]] == fm))
    wrong.append(cand[np.argmin(cost)])
wrong = np.array(wrong); wgoal = S[wrong]
print("wrong goal: distance to start %.0f, to true goal %.0f (true goal to start %.0f)" % (
    np.median(pos(wgoal, start)), np.median(pos(wgoal, goal)), np.median(pos(goal, start))), flush=True)

# --- messages ---
tf = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(**spt.data.dataset_stats.ImageNet), T.Resize(224)])
def load(n): c, _, w = KV[n].partition(":"); return load_lewm(f"{ROOT}/checkpoints/{c}", *([w] if w else [])).cuda().eval().requires_grad_(False)
A, B = load(snd), load(rcv)
B.interpolate_pos_encoding = True
@torch.no_grad()
def enc(m, idx): return torch.cat([m.encode({"pixels": tf(f["pixels"][i])[None, None].cuda()})["emb"][:, 0] for i in idx]).cpu().numpy().astype(np.float64)
tr = lambda k, z: z @ M[f"{DR}_{k}_W"] + M[f"{DR}_{k}_b"]
own, a_goal, a_wrong = enc(B, rows + OFF), enc(A, rows + OFF), enc(A, wrong)
MSG = {"own_goal": own, "zero": tr("zero", a_goal), "plain1024": tr("plain1024", a_goal), "plain64": tr("plain64", a_goal), "raw": a_goal,
       "none": np.repeat(M[f"{DR}_mean"][None], N, 0), "wrong_zero": tr("zero", a_wrong), "wrong_own": enc(B, wrong)}

if "POS" in os.environ:                                             # E018: send only positions and angle; the receiver turns them into its own latent
    Q_ = np.load(os.environ["POS"]); y6 = lambda s: np.c_[s[:, :4], np.sin(s[:, 4]), np.cos(s[:, 4])]
    def to_lat(y):
        h = (y - Q_["ym"]) / Q_["ys"]; g = lambda v: v / (1 + np.exp(-v))                     # SiLU
        for i in range(3): h = h @ Q_[f"{rcv}_w{i}"].T + Q_[f"{rcv}_b{i}"]; h = g(h) if i < 2 else h
        return h * Q_[f"{rcv}_s"] + Q_[f"{rcv}_m"]
    MSG["pos_exact"], MSG["pos_read"] = to_lat(y6(goal)), to_lat(a_goal @ Q_[f"{snd}_P"] + Q_[f"{snd}_p0"])

# --- replace the goal latent inside the planning cost; the try is recognised by its goal picture ---
table, state = torch.tensor(own, dtype=torch.float32).cuda(), {"msg": None, "worst": 0.0, "seen": set()}
enc0 = B.encode
def encode(info):
    is_goal = "goal" in info and info["pixels"] is info["goal"]
    out = enc0(info)
    if is_goal:
        z = out["emb"]; dist = torch.cdist(z[:, -1].float(), table); v, i = dist.min(1)
        state["worst"] = max(state["worst"], v.max().item()); state["seen"] |= set(i.tolist())
        out["emb"] = state["msg"][i][:, None].to(z.dtype).expand_as(z)
    return out
B.encode = encode
gap = torch.cdist(table, table).fill_diagonal_(1e9).min().item(); print("smallest gap between goal latents %.2f" % gap, flush=True); assert gap > .2

f.close()
ds = swm.data.HDF5Dataset("pusht_expert_train", keys_to_cache=["action", "proprio", "state"], cache_dir=ROOT)
process = {}
for col in ("action", "proprio", "state"):
    c = ds.get_col_data(col); process[col] = StandardScaler().fit(c[~np.isnan(c).any(1)])
    if col != "action": process[f"goal_{col}"] = process[col]
call = [{"method": "_set_state", "args": {"state": {"value": "state"}}}, {"method": "_set_goal_state", "args": {"goal_state": {"value": "goal_state"}}}]

res = json.load(open(path)) if os.path.exists(path) else {}
res["demo"] = fam[ep[rows]].tolist()
for c in CONDS:
    if c in res: continue
    state.update(msg=torch.tensor(MSG[c], dtype=torch.float32).cuda(), worst=0.0, seen=set()); t = time.time()
    world = swm.World(env_name="swm/PushT-v1", num_envs=N, max_episode_steps=2 * BUDGET, image_shape=(224, 224))
    solver = CEMSolver(model=B, batch_size=1, num_samples=300, var_scale=1.0, n_steps=30, topk=30, device="cuda", seed=42)
    pol = swm.policy.WorldModelPolicy(solver=solver, config=swm.PlanConfig(horizon=5, receding_horizon=5, action_block=5),
                                      process=process, transform={"pixels": tf, "goal": tf})
    log, ga = [], pol.get_action
    grab = lambda info: log.append(np.asarray(info["state"]).reshape(N, -1)[:, :7].copy())
    def get_action(info, **k): grab(info); return ga(info, **k)
    pol.get_action = get_action
    world.set_policy(pol)
    m = world.evaluate(dataset=ds, start_steps=st[rows].tolist(), goal_offset=OFF, eval_budget=BUDGET, episodes_idx=ep[rows].tolist(), callables=call)
    grab(world.infos); L = np.stack(log)                                  # (steps, N, 7)
    assert pos(L[0], start).max() < 5, "start states do not match the dataset"
    assert state["worst"] < gap / 2, f"goal pictures not recognised: {state['worst']} vs gap {gap}"
    res[c] = {"true": np.asarray(m["episode_successes"]).astype(int).tolist(), "sent": hit(L, wgoal[None]).any(0).astype(int).tolist(),
              "true_posthoc": hit(L, goal[None]).any(0).astype(int).tolist(),
              "end_to_true": pos(L[-1], goal).tolist(), "end_to_wrong": pos(L[-1], wgoal).tolist(), "minutes": (time.time() - t) / 60}
    json.dump(res, open(path, "w"))
    r = res[c]; print(f"{snd}->{rcv} {c:11s} reached true {np.mean(r['true'])*100:5.1f}% (posthoc {np.mean(r['true_posthoc'])*100:.0f}) reached wrong {np.mean(r['sent'])*100:5.1f}% "
          f"median end->true {np.median(r['end_to_true']):.0f} ->wrong {np.median(r['end_to_wrong']):.0f}  goals seen {len(state['seen'])} match {state['worst']:.2f}/{gap:.2f}  {r['minutes']:.1f} min", flush=True)
print("DONE", flush=True)
