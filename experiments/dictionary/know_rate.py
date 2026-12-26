"""Theory check (docs/theory.md): what is a forecast message worth, and how many bytes does it need?  usage: E025_FE=1 E025_DS=e032 know_rate.py SENDER_BASE RECEIVER_BASE OUT.json
Same data, models and dictionary as many_know.py. p = receiver's own forecast (sender's pictures + plan), m = translated forecast of the experienced sender, u = translated forecast of the same sender before the experience.
Codes: full = send m | innov = send m - p (sender must hold the receiver's model) | change = send m - u (sender needs only its own two models; receiver adds it to p).
Bytes = ideal arithmetic-code length, Laplace per channel, scale and weights from the even scenes; every number from the odd scenes."""
import os, sys; OUT_ = sys.argv[3]; s0 = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "many_know.py")).read(); exec(s0[:s0.index("C = dict(nothing_moves")])
y, now_ = [torch.tensor(hr[:, k]).cuda() for k in (7, 2)]; p = roll(RB, hr); m, u = msg[0], msg[1]; cal = torch.arange(n).cuda() % 2 == 0; tst = ~cal; ms = lambda a, i: float((a[i] ** 2).mean()); J = {}
R = dict(nothing=ms(now_ - y, tst), p=ms(p - y, tst), m=ms(m - y, tst), u=ms(u - y, tst), translated_real=ms(msg[2] - y, tst), been_there=ms(roll(RS, hr) - y, tst))
def w(d): return float(((y - p)[cal] * d[cal]).sum() / (d[cal] ** 2).sum())   # best single weight for p + w d
A = dict(innov=w(m - p), change=w(m - u)); R.update(p_plus_innov=ms(p + A["innov"] * (m - p) - y, tst), p_plus_change=ms(p + A["change"] * (m - u) - y, tst), p_plus_change_w1=ms(p + m - u - y, tst))
R["energy_innov"], R["energy_change"], R["energy_m"] = ms(m - p, tst), ms(m - u, tst), ms(m, tst); R["cross"] = float(((y - m)[tst] * (m - p)[tst]).mean()); J["risk"] = R; J["weight"] = A; print("RISK", {k: round(v, 4) for k, v in R.items()}, {k: round(v, 3) for k, v in A.items()}, flush=True)
ti = np.nonzero(np.isin(np.nonzero(mv)[0] // 2, np.nonzero(tst.cpu().numpy())[0]))[0]; E0 = er(now_)[ti].sum(); sk = lambda z: float(1 - er(z)[ti].sum() / E0)
J["skill"] = {k: sk(z) for k, z in dict(p=p, m=m, u=u, innov=p + A["innov"] * (m - p), change=p + A["change"] * (m - u), change_w1=p + m - u, mean_pm=(p + m) / 2).items()}; print("SKILL", {k: round(v, 3) for k, v in J["skill"].items()}, flush=True)
def code(x, q):   # uniform steps, Laplace per channel (64 positions share it)
    x = x.view(n, -1, 64); b = x[cal].abs().mean((0, 2)).clamp_min(1e-4)[None, :, None]; k = torch.round(x / q); a = k.abs(); f = lambda t: torch.exp(-t / b)
    pr = torch.where(a == 0, 1 - f(torch.tensor(q / 2).cuda()), .5 * (f((a - .5) * q) - f((a + .5) * q))).clamp_min(1e-30); return (k * q).view(n, -1), float(-torch.log2(pr)[tst].sum((1, 2)).mean() / 8)
J["curve"] = {}
for nm, x, back in (("full", m, lambda z: z), ("innov", m - p, lambda z: p + A["innov"] * z), ("change", m - u, lambda z: p + A["change"] * z), ("change_w1", m - u, lambda z: p + z)):
    J["curve"][nm] = []
    for q in (.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10): z, by = code(x, q); z = back(z); r = (q, by, ms(z - y, tst), sk(z)); J["curve"][nm].append(r); print(f"CURVE {nm:6s} step {q:4} bytes {by:8.0f} risk {r[2]:.4f} skill {r[3]:.3f}", flush=True)
from math import comb, log2   # patches: only the k of 64 places where the sender's experience changed its forecast most; the receiver keeps p elsewhere
rank = (m - u).view(n, -1, 64).pow(2).sum(1).argsort(1, descending=True).argsort(1)
def bits(x, q, keep):
    x = x.view(n, -1, 64); K_ = keep[:, None].float(); b = ((x.abs() * K_)[cal].sum((0, 2)) / K_[cal].sum((0, 2))).clamp_min(1e-4)[None, :, None]; a = torch.round(x / q).abs(); f = lambda t: torch.exp(-t / b)
    pr = torch.where(a == 0, 1 - f(torch.tensor(q / 2).cuda()), .5 * (f((a - .5) * q) - f((a + .5) * q))).clamp_min(1e-30); return torch.round(x / q) * q, float((-torch.log2(pr) * K_)[tst].sum((1, 2)).mean() / 8)
for nm, x, base in (("patch_m", m, torch.zeros_like(p)), ("patch_change", m - u, p)):
    J["curve"][nm] = []
    for k in (2, 4, 8, 16, 32):
        for q in (1, 1.5, 2):
            keep = rank < k; z, by = bits(x, q, keep); by += log2(comb(64, k)) / 8; P_ = p.view(n, -1, 64); z = torch.where(keep[:, None], base.view(n, -1, 64) + z, P_).reshape(n, -1); r = (k, q, by, ms(z - y, tst), sk(z)); J["curve"][nm].append(r); print(f"CURVE {nm} patches {k:2d} step {q} bytes {by:6.0f} risk {r[3]:.4f} skill {r[4]:.3f}", flush=True)
json.dump(J, open(OUT_, "w"), indent=1); torch.save(dict(y=y.half().cpu(), now=now_.half().cpu(), p=p.half().cpu(), m=m.half().cpu(), u=u.half().cpu()), OUT_.replace(".json", ".pt")); print("RATE DONE")
