"""E019: episodes of two disjoint sets of 70 demonstrations (split 7). The 45 test demonstrations are seen by NEITHER model."""
from twinfree import *
p = np.random.default_rng(507).permutation(185); d = os.path.expanduser("~/jepa_data/splits"); os.makedirs(d, exist_ok=True)
for n, q in (("halfA", p[:70]), ("halfB", p[70:140])): e = np.nonzero(np.isin(FAM, q))[0]; np.save(f"{d}/{n}.npy", e); print(n, len(q), "demonstrations", len(e), "episodes")
assert not set(p[:70]) & set(p[70:140]) | (set(p[:140]) & set(p[140:]))
