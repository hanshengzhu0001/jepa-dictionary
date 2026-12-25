"""E022: facts not on the E021 short list (fixture joints, object tilt and turn). Read from the latent vs guessed from the list. CPU.
usage: offlist_check.py DIR"""
import os, sys, numpy as np, torch
os.environ.setdefault("CUDA_VISIBLE_DEVICES", ""); torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4))); D = sys.argv[1]
sys.argv = [sys.argv[0], D]; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libero_check.py")).read().split("for sc in (")[0])   # rot(), lists()
def facts(q):
    S = q["S"]; i, F = 1, {}
    for nm, t in zip(q["jn"], q["jt"]):
        nm, t = str(nm), str(t); k = {"free": 7, "ball": 4}.get(t, 1)
        if t == "free":
            w, x, y, z = S[:, i + 3:i + 7].T; F[f"{nm} tilt (deg)"] = np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1))); a = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)); F[f"{nm} turn"] = np.c_[np.sin(a), np.cos(a)]
        elif not nm.startswith(("robot", "gripper", "mount")): F[f"{nm} ({'cm' if t == 'slide' else 'deg'})"] = S[:, i] * (100 if t == "slide" else 57.2958)
        i += k
    return F
def r2(X, Y, tr, va, te):
    X = X[:, X[tr].std(0) > 1e-6]; T = lambda v: torch.tensor(v, dtype=torch.float32); x = T(np.clip((X - X[tr].mean(0)) / X[tr].std(0), -8, 8)); ym, ys = Y[tr].mean(0), Y[tr].std(0) + 1e-9; y = T((Y - ym) / ys); I = [torch.tensor(np.nonzero(m)[0]) for m in (tr, va, te)]; best = (1e9, None)
    for wd, dr in ((1e-2, 0.), (1e-1, .2)):
        torch.manual_seed(0); L = torch.nn; n = L.Sequential(L.Linear(x.shape[1], 512), L.SiLU(), L.Dropout(dr), L.Linear(512, 512), L.SiLU(), L.Dropout(dr), L.Linear(512, y.shape[1])); op = torch.optim.AdamW(n.parameters(), 1e-3, weight_decay=wd); sc = torch.optim.lr_scheduler.CosineAnnealingLR(op, 3000)
        for k in range(3000):
            j = I[0][torch.randint(0, len(I[0]), (256,))]; l = ((n(x[j]) - y[j]) ** 2).mean(); op.zero_grad(); l.backward(); op.step(); sc.step()
            if k % 200 == 199:
                n.eval()
                with torch.no_grad(): v = ((n(x[I[1]]) - y[I[1]]) ** 2).mean().item(); p = n(x[I[2]]).numpy()
                n.train(); best = min(best, (v, p), key=lambda t: t[0])
    return best[1]
for sc in ("KITCHEN_SCENE4", "LIVING_ROOM_SCENE2", "STUDY_SCENE1"):
    q = np.load(f"{D}/dinov3_{sc}.npz"); d = q["demo"]; u = np.random.default_rng(0).permutation(np.unique(d)); a, b = int(.7 * len(u)), int(.85 * len(u)); tr, va, te = (np.isin(d, s) for s in (u[:a], u[a:b], u[b:]))
    F = facts(q); keep = {}
    for nm, v in F.items():
        sd = np.degrees(np.sqrt(-2 * np.log(np.clip(np.hypot(*v[tr].mean(0)), 1e-9, 1)))) if v.ndim == 2 else v[tr].std(); thr = 5 if ("deg" in nm or v.ndim == 2) else 1
        print(f"  {sc} {nm:40s} spread {sd:6.1f} {'KEPT' if sd > thr else 'too little change'}", flush=True)
        if sd > thr: keep[nm] = v.reshape(len(d), -1)
    if not keep: print(sc, "no fact varies; scene cannot count"); continue
    names = list(keep); Y = np.concatenate([keep[k] for k in names], 1); cols = np.cumsum([0] + [keep[k].shape[1] for k in names]); yt = Y[te]
    res = {}
    for src in ("list", "dinov3", "vjepa21"):
        X = lists(q)[0] if src == "list" else np.load(f"{D}/{src}_{sc}.npz")["Z"].astype(np.float32); P = r2(X, Y, tr, va, te) * (Y[tr].std(0) + 1e-9) + Y[tr].mean(0)
        res[src] = [1 - ((P[:, cols[k]:cols[k + 1]] - yt[:, cols[k]:cols[k + 1]]) ** 2).sum() / ((yt[:, cols[k]:cols[k + 1]] - yt[:, cols[k]:cols[k + 1]].mean(0)) ** 2).sum() for k in range(len(names))]
    for k, nm in enumerate(names):
        L_, A_, B_ = res["list"][k], res["dinov3"][k], res["vjepa21"][k]; ok = all(v >= .8 and v - L_ >= .3 for v in (A_, B_))
        print(f"{sc:20s} {nm:40s} list {L_:5.2f}  DINOv3 {A_:5.2f}  V-JEPA 2.1 {B_:5.2f}  {'LATENT ONLY' if ok else '-'}", flush=True)
print("E022 END")
