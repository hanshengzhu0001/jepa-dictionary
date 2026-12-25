"""vec2vec baseline (2505.12540), our own re-implementation from the paper and the published hyper-parameters (unsupervised.toml).
Unpaired: adapters + shared backbone (residual MLPs, width 1024), least-squares GANs on both outputs and on the shared latent, reconstruction 1, VSP 1, cycle 10, cycle-VSP 10,
Adam lr 2e-5 / 1e-5 (betas .5, .999), batch 256, embeddings on the unit sphere. No actions, no matches.
Our changes for 192-d world-model latents: centre first; put the sender's vector length back after translation (the method drops it).
Usage: vec2vec.py known|a:b:split steps seed [lrx=1]"""
import sys; args = sys.argv[1:]; from dense_dev import *
F_ = torch.nn.functional; nn = torch.nn; KV = dict(q.split("=") for q in args if "=" in q); LX = float(KV.get("lrx", 1)); torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 6)))
class Res(nn.Module):
    def __init__(s, depth, i, h, o):
        super().__init__(); L = [nn.Sequential(nn.Linear(i, h), nn.SiLU())]
        for _ in range(depth - 2): L.append(nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.BatchNorm1d(h), nn.Dropout(.1)))
        L.append(nn.Sequential(nn.Linear(h, h), nn.Dropout(.1), nn.SiLU(), nn.Linear(h, o))); s.L = nn.ModuleList(L); init(s)
    def forward(s, x):
        for l in s.L: y = l(x); k = min(x.shape[1], y.shape[1]); x = y + F_.pad(x[:, :k], (0, y.shape[1] - k))
        return x
def init(m):
    for q in m.modules():
        if isinstance(q, nn.Linear): nn.init.kaiming_normal_(q.weight, nonlinearity="relu"); nn.init.zeros_(q.bias)
        if isinstance(q, nn.BatchNorm1d): nn.init.normal_(q.weight, 1, .02); nn.init.normal_(q.bias, 0, .02)
def Disc(d, h=1024, depth=5):
    L = [nn.Linear(d, h)]
    for _ in range(depth - 2): L += [nn.SiLU(), nn.Linear(h, h), nn.LayerNorm(h)]
    m = nn.Sequential(*L, nn.SiLU(), nn.Linear(h, 1)); init(m); return m
unit = lambda x: x / (x.norm(dim=1, keepdim=True) + 1e-8); cosl = lambda a, b: 1 - F_.cosine_similarity(a, b, dim=1).mean()
def vsp(x, y): B = unit(x.detach()); A = unit(y); S = B @ B.T; return (S - A @ A.T).abs().mean() + (S - A @ B.T).abs().mean()
class V2V:
    def __init__(s, seed, h=1024):
        torch.manual_seed(seed); s.I = [Res(3, 192, h, h).to(dev) for _ in "ab"]; s.T = Res(4, h, h, h).to(dev); s.O = [Res(3, h, h, 192).to(dev) for _ in "ab"]; s.D = [Disc(192).to(dev), Disc(192).to(dev), Disc(h).to(dev)]
        g = [p for m in s.nets() for p in m.parameters()]; s.og = torch.optim.Adam(g, 2e-5 * LX, betas=(.5, .999)); s.od = torch.optim.Adam([p for m in s.D for p in m.parameters()], 1e-5 * LX, betas=(.5, .999))
    def nets(s): return s.I + [s.T] + s.O
    def rep(s, x, i): return s.T(s.I[i](x))
    def out(s, z, o): return unit(s.O[o](z))
    def tr(s, x, i): return s.out(s.rep(x, i), 1 - i)
    def step(s, x):
        for m in s.nets(): m.train()
        z = [s.rep(x[i], i) for i in (0, 1)]; rec = [s.out(z[i], i) for i in (0, 1)]; fk = [s.out(z[1], 0), s.out(z[0], 1)]          # fk[o]: translated INTO space o
        pairs = [(x[0], fk[0], s.D[0]), (x[1], fk[1], s.D[1]), (z[0], z[1], s.D[2])]
        ld = sum((d(r.detach()) ** 2).mean() + ((d(f.detach()) - 1) ** 2).mean() for r, f, d in pairs) / 2; s.od.zero_grad(); ld.backward(); s.od.step()
        for d in s.D: d.requires_grad_(False)
        lg = sum(.5 * (d(f) ** 2).mean() for _, f, d in pairs); cyc = [s.tr(fk[1].detach(), 1), s.tr(fk[0].detach(), 0)]                   # as in the published code: cycles start from detached translations
        l = lg + sum(cosl(x[i], rec[i]) + vsp(x[i], rec[i]) for i in (0, 1)) / 2 + 10 * sum(cosl(x[i], cyc[i]) + vsp(x[i], cyc[i]) for i in (0, 1)) / 2
        s.og.zero_grad(); l.backward(); s.og.step()
        for d in s.D: d.requires_grad_(True)
        return ld.item(), lg.item(), sum(cosl(x[i], cyc[i]).item() for i in (0, 1)) / 2
    @torch.no_grad()
    def apply(s, Q, i):
        for m in s.nets(): m.eval()
        q = t(Q); return (s.tr(unit(q), i) * q.norm(dim=1, keepdim=True)).cpu().numpy().astype(float)
def train(A, B, seed, steps, show, every):
    M_ = V2V(seed); a, b = t(A), t(B); t0 = time.time()
    for k in range(1, steps + 1):
        v = M_.step([unit(a[torch.randint(0, len(a), (256,), device=dev)]), unit(b[torch.randint(0, len(b), (256,), device=dev)])])
        if k % every == 0 or k == 200: print(f"step {k} disc {v[0]:.2f} gen {v[1]:.2f} cycle {v[2]:.3f} {time.time() - t0:.0f}s", end="  ", flush=True); show(M_)
    return M_
if __name__ == "__main__":
    key, steps, seed = args[0], int(args[1]), int(args[2])
    if key == "known":                                   # same frames on both sides, second side = secret rotation
        A = lat("ours")[np.random.default_rng(0).permutation(len(MF))[:40000]].astype(float); A -= A.mean(0); Q = np.linalg.qr(np.random.default_rng(1).standard_normal((192, 192)))[0]; B = (A @ Q)[np.random.default_rng(2).permutation(40000)]; te = A[:2000]
        def show(m): P = m.apply(te, 0); print(f"R2 {1 - ((P - te @ Q) ** 2).sum() / (te ** 2).sum():.3f}  top-1 {(near(P, te @ Q) == np.arange(2000)).mean():.3f}", flush=True)
        train(A, B, seed, steps, show, max(1, steps // 12)); sys.exit()
    a, b, s = key.split(":"); C = ctx(a, b, int(s)); fw, bw, mx, my = C[:4]; A, B, sa, sb = dense(a, b, int(s), 45000); log = {}
    def show(m):
        f, g = fw.score(lambda z: m.apply(z - mx, 0) + my), bw.score(lambda z: m.apply(z - my, 1) + mx); print(fm(f, g), flush=True); log[len(log)] = [float(v) for v in (f["facts"], f["future"], g["facts"], g["future"])]
    train(A - mx, B - my, seed, steps, show, max(1, steps // 12)); os.makedirs("../../results/vec2vec", exist_ok=True); json.dump(log, open(f"../../results/vec2vec/{a}_{b}_{s}_seed{seed}.json", "w")); print("V2V END")
