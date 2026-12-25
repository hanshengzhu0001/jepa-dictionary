"""Why does the tilted-camera V forecast worse (56% vs 82%)? Same reader and scoring as e025_finepos.py, split two ways:
memorised (scenes the predictor trained on) vs new scenes; and by how large the piece appears to the camera. No rule here, diagnosis only.
usage: as e025_finepos.py"""
import os
s_ = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "e025_finepos.py")).read(); exec(s_[:s_.index("res = dict(ckpt=CK")])
say("reader threshold", thr, "F1 test", round(float(F), 3)); span = FS * (HIST + FUT); T_ = lambda r: Zt[torch.tensor(r, device=DEV)]
A1n = np.nan_to_num((A1 - amu) / asd).astype(np.float32); K1 = (l1 - 4 + 4) // 5   # stored frames per D1 scene (every 5th)
row1 = {(e): np.nonzero(ep1 == e)[0] for e in np.unique(ep1)}; ue = np.unique(ep1)
def d1_windows(es):
    W, B = [], []
    for e in es:
        r = row1[e]; k = ue.searchsorted(e)
        for s in range(0, len(r) - (HIST + FUT) + 1, 2):
            a = o1[k] + 5 * s
            if a + span <= o1[k] + l1[k]: W.append(r[s:s + HIST + FUT]); B.append(A1n[a:a + span].reshape(HIST + FUT, FS * 2))
    return np.array(W), np.array(B)
st = np.concatenate([off[e] + np.arange(0, ln[e] - span + 1, 10) for e in range(len(off))])
sets = {"test (new)": (st[:, None] + FS * np.arange(HIST + FUT) + n1, act[st[:, None] + np.arange(span)].reshape(len(st), HIST + FUT, FS * 2)), "D1 not trained on": d1_windows(ue[-200:]), "D1 trained on": d1_windows(ue[:600])}
@torch.no_grad()
def roll(W, B):
    out = []
    for i in range(0, len(W), 256):
        zz, aa = T_(W[i:i + 256, :HIST]).float(), m.action_encoder(torch.tensor(B[i:i + 256], device=DEV))
        for s in range(FUT): zz = torch.cat([zz, m.predict(zz[:, -HIST:], aa[:, s:s + HIST])[:, -1:]], 1)
        out.append(zz[:, -1])
    return torch.cat(out)
def scale(xy):   # camera pixels per table pixel at each place, as the square root of the area ratio
    from fe_view import to_cam as c
    q = c(xy); a = c(xy + np.array([1., 0])) - q; b = c(xy + np.array([0, 1.])) - q; return np.sqrt(np.abs(a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]))
for name, (W, B) in sets.items():
    now, fut = W[:, HIST - 1], W[:, -1]; P0, P1 = to_table(O[now, :, 1:3]), to_table(O[fut, :, 1:3]); mv = (np.linalg.norm(P1 - P0, axis=-1) > 5) & pres[now] & pres[fut]
    E = {k: np.minimum(match(detect(net, z, thr), fut)[mv], 64) for k, z in dict(still=T_(now), forecast=roll(W, B), real=T_(fut)).items()}
    sk = lambda g, k="forecast": round(100 * (1 - (E[k][g] ** 2).mean() / (E["still"][g] ** 2).mean()), 1); al = np.ones(mv.sum(), bool)
    say(name, "| moving pieces", int(mv.sum()), "| skill", sk(al), "| ceiling", sk(al, "real"), "| median px", round(float(np.median(E["forecast"])), 1), "| missed by reader %", round(100 * float((E["forecast"] >= 64).mean()), 1))
    sc = scale(P1[mv]); q = np.quantile(sc, [0, .25, .5, .75, 1])
    if CAM: say("   by apparent size, small to large:", [(round(float(sc[(sc >= a) & (sc <= b)].mean()), 2), sk((sc >= a) & (sc <= b))) for a, b in zip(q[:-1], q[1:])])
    else:
        import fe_view; h = fe_view.H; pc = fe_view._ap; qf = lambda x: pc(h, x); a = qf(P1[mv] + np.array([1., 0])) - qf(P1[mv]); b = qf(P1[mv] + np.array([0, 1.])) - qf(P1[mv]); sc = np.sqrt(np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])); q = np.quantile(sc, [0, .25, .5, .75, 1])
        say("   same places, seen from above:", [(round(float(sc[(sc >= a_) & (sc <= b_)].mean()), 2), sk((sc >= a_) & (sc <= b_))) for a_, b_ in zip(q[:-1], q[1:])])
