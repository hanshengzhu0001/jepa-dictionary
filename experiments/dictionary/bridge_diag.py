"""E030 diagnosis of a model that missed its own-skill gate (once, no retuning on the test files). bridge_diag.py DIR
Same skill as bridge_eval.py, on three sets: training episodes, held-out episodes of the SAME files, test files (new). 1) seen vs new = overfitting; 2) by forecast step; 3) wrong actions: how different are they really; 4) gripper: are the errors at half-open readings?"""
import sys; R = sys.argv[1]; sys.argv = ["x", R, "none.json"]; import os; s = open(os.path.dirname(os.path.abspath(__file__)) + "/bridge_eval.py").read(); s = s[:s.index("P = lambda z")].replace("mot = fit(512", "mot = 0 and fit(512").replace("wrd = fit(256", "wrd = 0 and fit(256"); exec(s)
AC = torch.tensor(m["act"]).cuda(); g = np.random.default_rng(5); epn = m["ep"]; st = np.nonzero(epn[7:] == epn[:-7])[0]; ho = epn[st] > last; pick = lambda x: torch.tensor(np.sort(g.choice(x, min(1400, len(x)), False))).cuda()[:, None] + torch.arange(8, device="cuda")
def report(nm, Z8, A8, S8):
    n = len(Z8); pm = torch.randperm(n, generator=torch.Generator().manual_seed(1)).cuda(); H = Z8[:, :3]; V = lambda z: z.view(len(z), 256, 64)
    def steps(a):
        o = []
        for i in range(0, n, 128):
            z, e, q_ = H[i:i + 128].float(), wm.action_encoder(a[i:i + 128].float()), []
            for q in range(5): z = torch.cat([z, wm.predict(z, e[:, q:q + 3])[:, -1:]], 1)[:, -3:]; q_.append(z[:, -1])
            o.append(torch.stack(q_, 1))
        return torch.cat(o)
    T, W_, M0 = steps(A8), steps(A8[pm]), steps(torch.zeros_like(A8)); b = Z8[:, 2].float(); ln = []
    for q in range(5):
        d = V(Z8[:, 3 + q].float() - b); en = (d ** 2).sum(1); mk = (en >= en.quantile(.75, 1, keepdim=True)).float(); er = lambda X: (((V(X[:, q] - b) - d) ** 2).sum(1) * mk).sum(1); t_, w_, z_, dn = er(T), er(W_), er(M0), (en * mk).sum(1); ln.append((1 - t_.sum() / dn.sum(), 1 - w_.sum() / dn.sum(), 1 - z_.sum() / dn.sum(), 1 - t_.sum() / w_.sum()))
    print(f"{nm} n {n}: true actions / wrong actions / average action / 'shuffled' gate number, by step 1-5:", " | ".join(" ".join(f"{float(x):.3f}" for x in l) for l in ln), flush=True)
    ds = (A8[:, 2:7] - A8[pm][:, 2:7]).float().sum(1)[:, :].norm(dim=1); q4 = torch.bucketize(ds, ds.quantile(torch.tensor([.25, .5, .75], device="cuda"))); print(f"{nm} gate number by how different the wrong actions are (quarters):", [round(float(1 - t_[q4 == k].sum() / w_[q4 == k].sum()), 3) for k in range(4)], flush=True)
    x, y = Z8.float().reshape(n * 8, -1), S8.reshape(n * 8, 7)[:, 6]; pr = torch.cat([opn(c)[:, 0] > 0 for c in x.split(1024)]); lb = y > cut; ok = pr == lb; lo, hi = S[:, 6].quantile(.05), S[:, 6].quantile(.95); mid = (y - cut).abs() < .25 * (hi - lo); bal = lambda j: float(.5 * (pr[j & lb].float().mean() + (~pr[j & ~lb]).float().mean())); print(f"{nm} gripper: balanced {bal(torch.ones_like(lb)):.3f} | clear readings {bal(~mid):.3f} | half-open readings {bal(mid):.3f}, {float(mid.float().mean()):.2f} of frames, {float((~ok & mid).sum() / (~ok).sum()):.2f} of errors | read open when open {float(pr[lb].float().mean()):.3f}, closed when closed {float((~pr[~lb]).float().mean()):.3f}", flush=True)
for nm, j in (("train", pick(st[~ho])), ("same-files", pick(st[ho]))): report(nm, Z[j], AC[j], S[j])
report("test", own, A, St); print("DIAG DONE", flush=True)
