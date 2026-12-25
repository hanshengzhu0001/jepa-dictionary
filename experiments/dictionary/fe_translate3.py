"""E027 follow-up: whole-latent linear map (dual ridge; can move information between spots, as INTACT's linear map can) and more seeds / a 3-seed average of the attention translator.
usage: fe_translate3.py SENDER_DIR RECEIVER_DIR TAG SENDER_CAM RECEIVER_CAM  -> RECEIVER_DIR/xl_TAG/*.npy (score with fe_msg.py eval)"""
import os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fe_translate2.py")).read(); assert src.count("torch.manual_seed(0); net") == 1
exec(src[:src.index('save("mean"')].replace("torch.manual_seed(0); net", "torch.manual_seed(SEED); net")); SEED = 0
def gridge(x, y, t):   # lambda chosen on a held-out quarter of the matches, then refit on all
    def sol(x, y, lam): mx, my = x.mean(0), y.mean(0); K = (x - mx).double() @ (x - mx).double().T; A = torch.linalg.solve(K + lam * K.trace() / len(K) * torch.eye(len(K), device="cuda", dtype=K.dtype), (y - my).double()).float(); W = (x - mx).T @ A; return lambda q: (q - mx) @ W + my
    h = len(x) // 4; e = {lam: float((sol(x[h:], y[h:], lam)(x[:h]) - y[:h]).pow(2).mean()) for lam in (1e-3, 1e-2, 1e-1, 1., 10.)}; lam = min(e, key=e.get)
    print("whole-latent ridge", len(x), "lambda", lam, "held-out variance kept %.3f" % (1 - e[lam] / float((y[:h] - y[h:].mean(0)).pow(2).mean())), flush=True); f = sol(x, y, lam); return torch.cat([f(q) for q in t.split(2000)])
for n in (1024, 3600, 14400): save(f"whole_linear_n{n:05d}", gridge(a[:n], b[:n], T)); torch.cuda.empty_cache()
for n in ((3600, 14400) if CS == "tilt" else (3600,)):
    s_ = 0
    for SEED in (0, 1, 2):
        z = fit(Attn, a[:n], b[:n], T, 5e-4); s_ = s_ + z / 3
        if SEED: save(f"attn_s{SEED}_n{n:05d}", z)
    save(f"attn_avg3_n{n:05d}", s_)
print("TRANSLATE3 DONE", flush=True)
