"""E034 (2026-12-25): small messages trained for what the receiver DOES with them, not only for looking like the latent.
Same compressor, same picture clean-up network, same data, steps and size as fe_msg.py; one change, given to BOTH: the loss also asks that the frozen predictor, started from 3 message frames, forecasts the same change as from 3 full latents.
usage: fe_msg2.py comp K SEED | fix LIM SEED | seeds: 0, 1   (env FE_DIR = model, out = FE_DIR/msg2)"""
import os, sys, time, numpy as np, torch; from fe_msg import Comp, Fix, FEB, windows; from fe_common import FEPredictor
what, X, SD = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); IT = int(os.environ.get("IT", 2500)); MD = f"{FEB}/msg2"; os.makedirs(MD, exist_ok=True); M = np.load(f"{FEB}/d1_meta.npz"); ep = M["ep"]; Z = torch.from_numpy(np.load(f"{FEB}/d1.npy")).cuda(); I = Z if what == "comp" else torch.from_numpy(np.load(f"{FEB}/d1_webp_{X}B.npy")).cuda(); assert len(I) == len(Z); A = torch.from_numpy(M["act"]).cuda()
u = np.random.default_rng(0).permutation(np.unique(ep)); hold = np.isin(ep, u[3600:]); st = np.nonzero(ep[2:] == ep[:-2])[0]; tr, va = [torch.from_numpy(s).cuda() for s in (st[~hold[st]], st[hold[st]][::5])]   # same held-out scenes as fe_msg.py
c = torch.load(f"{FEB}/pred.pt", map_location="cpu", weights_only=True); wm = FEPredictor(c=c["c"]).cuda().eval(); wm.load_state_dict(c["state_dict"]); [p.requires_grad_(False) for p in wm.parameters()]; torch.manual_seed(SD); net = (Comp(X) if what == "comp" else Fix()).cuda(); START = f"{FEB}/msg/" + (f"comp_{X}{'_s1' if SD else ''}.pt" if what == "comp" else f"fix_{X}.pt"); net.load_state_dict(torch.load(START, map_location="cpu", weights_only=True)); torch.manual_seed(100 + SD); op = torch.optim.AdamW(net.parameters(), 2e-4, weight_decay=1e-3); sch = torch.optim.lr_scheduler.OneCycleLR(op, 2e-4, total_steps=IT, pct_start=.05); name = f"learned_{X * 32}B" if what == "comp" else f"webpfix_{X}B"
def losses(s):
    j = s[:, None] + torch.arange(3, device="cuda"); z = Z[j].float(); y = net(I[j].float().flatten(0, 1)).float().view_as(z); a = wm.action_encoder(A[j]); d = lambda h: wm.predict(h, a).float() - h   # forecast change, all 3 positions
    with torch.no_grad(): t = d(z)
    return ((y - z) ** 2).mean(), ((d(y) - t) ** 2).mean(), (t ** 2).mean()
t0 = time.time(); print("starts from", START, flush=True)
for it in range(1, IT + 1):
    with torch.autocast("cuda", torch.bfloat16): l, f, _ = losses(tr[torch.randint(0, len(tr), (64,), device="cuda")])
    op.zero_grad(); (l + 5 * f).backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); op.step(); sch.step()   # 5: the forecast change is about a fifth as large as the latent itself
    if it % 500 == 0 or it == 1:
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16): v = np.mean([[float(x) for x in losses(s)] for s in va.split(200)], 0)
        print(f"{name} seed {SD} step {it} latent error {v[0]:.4f} forecast-change error {v[1]:.4f} (of {v[2]:.4f}) ({(time.time() - t0) / it:.3f}s/it)", flush=True)
net.eval(); T = np.load(f"{FEB}/test.npy", mmap_mode="r")[windows()[:, :3].ravel()].astype(np.float32) if what == "comp" else np.load(f"{FEB}/msg/webp_{X}B.npy").astype(np.float32)
with torch.no_grad(): R = torch.cat([(net.back(net.code(x).round()) if what == "comp" else net(x)) for x in torch.from_numpy(T).cuda().split(500)])
np.save(f"{MD}/{name}_fc_s{SD}.npy", R.half().cpu().numpy()); torch.save(net.state_dict(), f"{MD}/{name}_fc_s{SD}.pt"); print("MSG2 DONE", name, SD, flush=True)
