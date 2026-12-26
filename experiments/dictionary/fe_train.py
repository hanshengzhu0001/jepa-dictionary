"""Route 3 training: predictor on frozen-encoder latents (fe_encode.py output). Teacher-forced next-latent MSE, history 3, frameskip 5 (one stored frame = 5 steps).
usage: fe_train.py FE_DIR STEPS [SEED]   -> FE_DIR/pred.pt (state_dict + config), log every 500 steps with held-out-episode loss"""
import os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from fe_common import FEPredictor
FE, STEPS = sys.argv[1], int(sys.argv[2]); SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 5001; NAME = sys.argv[4] if len(sys.argv) > 4 else 'pred.pt'; torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
Z = torch.from_numpy(np.load(f"{FE}/d1.npy")).cuda()                 # (n, 4096) fp16, fits in GPU memory (~0.8 GB for 96k frames)
M = np.load(f"{FE}/d1_meta.npz"); ep, A = M["ep"], torch.from_numpy(M["act"]).cuda()
st = np.nonzero((ep[3:] == ep[:-3]))[0]                               # window = stored frames s..s+3, one episode
hold = np.isin(ep[st], np.unique(ep)[-200:]); tr, va = st[~hold], st[hold]   # last 200 episodes: loss check only (G0 uses test_main)
CH = Z.shape[1] // 64; net = FEPredictor(c=CH).cuda()
if os.environ.get('INIT'): net.load_state_dict(torch.load(os.environ['INIT'], map_location='cpu', weights_only=True)['state_dict']); print('starts from', os.environ['INIT'], flush=True)   # E032: a model that moves to a new place and keeps learning
LR = float(os.environ.get("LR", 3e-4)); opt = torch.optim.AdamW(net.parameters(), LR, weight_decay=1e-3)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=STEPS, pct_start=.05)
def batch(pool, n=128):
    s = torch.from_numpy(rng.choice(pool, n)).cuda()[:, None] + torch.arange(4, device="cuda"); return Z[s].float(), A[s]
def loss(z, a): p = net.predict(z[:, :3], net.action_encoder(a[:, :3])); return ((p - z[:, 1:]) ** 2).mean(), ((z[:, :3] - z[:, 1:]) ** 2).mean()
ROLL = int(os.environ.get("ROLL", 1))   # E033 B: 2 = also predict from its own (detached) one-step prediction, as in planning (arXiv 2512.24497: 2 steps best in simulation)
def loss_roll(z, a):   # last frame forecast from [frame 1, predicted frame 2]: 2 steps in a row, scored on the last one
    e = net.action_encoder(a[:, :3]); p = net.predict(z[:, :3], e); h = torch.cat([z[:, :1], net.predict(z[:, :1], e[:, :1]).detach().float()], 1); q = net.predict(h, e[:, :2])[:, -1]; g = torch.cat([z[:, :2], p[:, 1:2].detach().float()], 1); r = net.predict(g, e)[:, -1]
    return ((p - z[:, 1:]) ** 2).mean() + .5 * ((q - z[:, 2]) ** 2).mean() + .5 * ((r - z[:, 3]) ** 2).mean()
RES, IT0 = f"{FE}/{NAME}.resume", 0   # saved every 1,000 steps (2026-12-25, after a power cut); a restarted run continues exactly where it was
if os.path.exists(RES):
    c = torch.load(RES, map_location="cpu", weights_only=False); assert (c["steps"], c["seed"], c["c"]) == (STEPS, SEED, CH), "resume file of another run"
    net.load_state_dict(c["net"]); opt.load_state_dict(c["opt"]); sch.load_state_dict(c["sch"]); rng.bit_generator.state = c["rng"]; IT0 = c["it"]; print("continues from step", IT0, flush=True)
t0 = time.time()
for it in range(IT0 + 1, STEPS + 1):
    z, a = batch(tr)
    with torch.autocast("cuda", torch.bfloat16): l = loss(z, a)[0] if ROLL == 1 else loss_roll(z, a)
    opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
    if it % 500 == 0 or it == STEPS:
        net.eval()
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16): lv, lc = map(float, loss(*batch(va, 512)))
        net.train(); print(f"step {it} train {l.item():.4f} heldout {lv:.4f} copy-last {lc:.4f} ({(time.time() - t0) / (it - IT0):.3f}s/it)", flush=True)
    if it % int(os.environ.get('SAVE', 1000)) == 0 and it < STEPS: torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), rng=rng.bit_generator.state, it=it, steps=STEPS, seed=SEED, c=CH), RES + ".part"); os.replace(RES + ".part", RES)
torch.save({"state_dict": net.state_dict(), "steps": STEPS, "seed": SEED, "c": CH}, f"{FE}/{NAME}"); print("FE TRAIN DONE", flush=True)
if os.path.exists(RES): os.remove(RES)
