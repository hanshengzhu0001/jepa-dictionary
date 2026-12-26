"""E038: a receiver that lives through only N scenes of the gliding world. few_train.py BASE_DIR SLIP_DIR N -> SLIP_DIR/pred_n{N}.pt. Best step on the last 200 gliding scenes (generous to the receiver)."""
import sys, numpy as np, torch; from fe_common import FEPredictor
B, R, N = sys.argv[1], sys.argv[2], int(sys.argv[3]); torch.manual_seed(0); rng = np.random.default_rng(0); M = np.load(f"{R}/d1_meta.npz"); ep = M["ep"]; Zm = np.load(f"{R}/d1.npy", mmap_mode="r"); A = torch.from_numpy(M["act"]).cuda(); mb = np.load(f"{B}/d1_meta.npz"); st = np.nonzero(ep[3:] == ep[:-3])[0]; va = st[ep[st] >= ep.max() - 199]; va = va[:: max(1, len(va) // 2000)]
tr = st[ep[st] < N]; Zt = torch.from_numpy(np.array(Zm[:np.nonzero(ep < N)[0][-1] + 1])).cuda(); lo = int(va.min()); Zv = torch.from_numpy(np.array(Zm[lo:])).cuda(); c = torch.load(f"{B}/pred.pt", map_location="cpu", weights_only=True); w = FEPredictor(c=c["c"]).cuda(); w.load_state_dict(c["state_dict"])
def loss(Z, s, o): s = torch.as_tensor(s).cuda()[:, None] + torch.arange(4, device="cuda"); z = Z[s - o].float(); return ((w.predict(z[:, :3], w.action_encoder(A[s][:, :3])) - z[:, 1:]) ** 2).mean()
def held():
    w.eval()
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16): v = float(np.mean([float(loss(Zv, va[i:i + 256], lo)) for i in range(0, len(va), 256)]))
    w.train(); return v
v0 = held(); best = (v0, 0, {k: x.detach().cpu().clone() for k, x in w.state_dict().items()}); op = torch.optim.AdamW(w.parameters(), 1e-4, weight_decay=1e-3)
for it in range(1, 2001):
    with torch.autocast("cuda", torch.bfloat16): l = loss(Zt, rng.choice(tr, 128), 0)
    op.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(w.parameters(), 1.); op.step()
    if it in (25, 50, 100) or it % 200 == 0:
        v = held()
        if v < best[0]: best = (v, it, {k: x.detach().cpu().clone() for k, x in w.state_dict().items()})
torch.save(dict(state_dict=best[2], c=c["c"], steps=best[1], seed=0), f"{R}/pred_n{N}.pt"); print(f"FEW {R.split('/')[-1]} N {N}: held-out {v0:.4f} -> {best[0]:.4f} at step {best[1]}", flush=True)
