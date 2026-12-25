"""E018: the simple-message baseline. The receiver learns (from its OWN frames, all 140 non-test demonstrations, true states) to turn positions + angle into its own latent.
pos_exact: true simulator positions (stronger than any real robot has). pos_read: positions the sender reads from its own latent (linear reader). Usage: e018_pos.py a b split out.npz"""
import sys; a, b, s, out = sys.argv[1:5]; from dense_dev import *
C = ctx(a, b, int(s)); fw, bw = C[:2]; p = np.random.default_rng(500 + int(s)).permutation(185); va = p[:14]; tr = p[14:140]; Y = Yof(MS); ym, ys = Y[np.isin(MF, tr)].mean(0), Y[np.isin(MF, tr)].std(0); o = dict(ym=ym, ys=ys)
for q in (fw, bw):                                        # q.rcv is the receiver
    m = q.rcv; Z = lat(m).astype(np.float64); i, j = np.isin(MF, tr), np.isin(MF, va); mz, sz = Z[i].mean(0), Z[i].std(0); x, z, xv, zv = t((Y[i] - ym) / ys), t((Z[i] - mz) / sz), t((Y[j] - ym) / ys), t((Z[j] - mz) / sz)
    torch.manual_seed(0); net = torch.nn.Sequential(torch.nn.Linear(6, 1024), torch.nn.SiLU(), torch.nn.Linear(1024, 1024), torch.nn.SiLU(), torch.nn.Linear(1024, 192)).to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); N_ = 20000; sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, N_); best = (9e9, None)
    for k in range(N_):
        r = torch.randint(0, len(x), (1024,), device=dev); l = ((net(x[r]) - z[r]) ** 2).mean(); opt.zero_grad(); l.backward(); opt.step(); sch.step()
        if k % 500 == 499:
            with torch.no_grad(): v = ((net(xv) - zv) ** 2).mean().item()
            if v < best[0]: best = (v, {n: w.clone() for n, w in net.state_dict().items()})
    net.load_state_dict(best[1]); print(f"{m}: positions explain {100 * (1 - best[0]):.0f}% of its latent variance on unseen demonstrations", flush=True); L_ = [net[0], net[2], net[4]]
    for n, w in enumerate(L_): o[f"{m}_w{n}"], o[f"{m}_b{n}"] = w.weight.detach().cpu().numpy().astype(float), w.bias.detach().cpu().numpy().astype(float)
    o[f"{m}_m"], o[f"{m}_s"] = mz, sz; p0 = q.read(np.zeros((1, 192)))[0]; o[f"{m}_P"], o[f"{m}_p0"] = q.read(np.eye(192)) - p0, p0; q.net = net; q.mz, q.sz = mz, sz
for q, back in ((fw, bw), (bw, fw)):
    f = lambda w: q.net(t((back.read(w) - ym) / ys)).detach().cpu().numpy() * q.sz + q.mz; r = q.score(f); print(f"{q.snd}->{q.rcv} pos_read offline Facts/Future {r['facts']:.0f}/{r['future']:.0f}", flush=True)
np.savez(out, **o); print("saved")
