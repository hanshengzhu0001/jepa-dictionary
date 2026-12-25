"""Checks of many_world.py that do not need any model."""
import numpy as np, sys, cv2, time; from many_world import *
t0 = time.time(); a, b = scene((7, "main", 4)), scene((7, "main", 4)); assert (a[0] == b[0]).all() and (a[1] == b[1]).all(); print("same seed, same scene: ok; %.2f s per scene" % ((time.time() - t0) / 2))
mv, bad, hit, tot, cnt = [], 0, 0, 0, []
for k in range(60):
    F, S = scene((1000 + k, "main", 4)); O = S[:, 2:38].reshape(4, 6, 6); P = O[0, :, 0] > 0; cnt.append(P.sum()); mv.append(np.linalg.norm(O[-1, P, 1:3] - O[0, P, 1:3], axis=1)); assert len(set(O[0, P, 5])) == P.sum()
    assert not any((int(c), int(s)) in HELD for c, s in O[0, P][:, [5, 4]]); bad += int(((O[:, P, 1:3] < 0) | (O[:, P, 1:3] > SZ)).any() | (S[:, :2] < 0).any() | (S[:, :2] > SZ).any())
    for t in range(4):
        for o in O[t, P]:
            x, y = (o[1:3] * OUT_PX / SZ).astype(int); 
            if np.hypot(*(S[t, :2] - o[1:3])) > 32: tot += 1; hit += np.abs(F[t, min(y, 223), min(x, 223)].astype(int) - RGB[int(o[5])]).max() < 12
m = np.concatenate(mv); print(f"objects out of bounds: {bad}; drawn colour matches recorded colour and place: {hit}/{tot}; counts {np.bincount(cnt)[3:]}; objects moved >5 px: {100 * (m > 5).mean():.0f}%, median of moved {np.median(m[m > 5]):.0f} px")
for k in range(20):
    O = scene((k, "heldout", 1))[1][0, 2:38].reshape(6, 6); assert any((int(o[5]), int(o[4])) in HELD for o in O if o[0]); assert len({o[5] for o in O if o[0]}) == (O[:, 0] > 0).sum()
    O = scene((k, "twins", 1))[1][0, 2:38].reshape(6, 6); assert (O[0, 4:] == O[1, 4:]).all()
print("held-out and look-alike sets: ok"); g = np.concatenate([np.concatenate(scene((2000 + k, "main", 4))[0], 1) for k in range(3)]); cv2.imwrite(sys.argv[1], g[..., ::-1])
