"""Second (nonlinear) Facts reader, frozen, for the fresh windows. ADR-0011 amendment."""
from final_avg_base import *
Yp = Yof(D["state_probe"]); Yt = Yof(N["state_fresh"][:, 2]); ym, ys = Yp.mean(0), Yp.std(0)
r2 = lambda p, g: 1 - ((p - Yt)[:, G[g]] ** 2).sum() / ((Yt - Yt.mean(0))[:, G[g]] ** 2).sum()
def mlp(X, seed=0):
    torch.manual_seed(seed); n = torch.nn.Sequential(torch.nn.Linear(192, 512), torch.nn.GELU(), torch.nn.Dropout(.1), torch.nn.Linear(512, 6)).to(dev); x, y = t(X), t((Yp - ym) / ys); o = torch.optim.AdamW(n.parameters(), 1e-3, weight_decay=.05); best = (9e9, None)
    for s in range(4000):
        i = torch.randint(0, 5000, (256,), device=dev); n.train(); l = ((n(x[i] + .1 * torch.randn(256, 192, device=dev)) - y[i]) ** 2).mean(); o.zero_grad(); l.backward(); o.step()
        if s % 200 == 199:
            n.eval()
            with torch.no_grad(): v = ((n(x[5000:]) - y[5000:]) ** 2).mean().item()
            if v < best[0]: best = (v, {a: b.clone() for a, b in n.state_dict().items()})
    n.load_state_dict(best[1]); n.eval(); return lambda Q: n(t(Q)).detach().cpu().numpy() * ys + ym
def worst(f, msg, own): return min(100 * r2(f(msg), e) / r2(f(own), e) for e in G)
