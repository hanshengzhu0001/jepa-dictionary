"""Data-only part of final_avg.py (fresh windows), for analysis scripts."""
from action_dictionary import *
N = np.load(f"{W_}/latents_e010.npz")
for k in N.files:
    if k.startswith(("ours2", "half")): D[k] = N[k]
