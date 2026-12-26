"""Encode only the test frames that many_know.py reads (8 per window) of a fresh data set; other rows stay 0. usage: E025_DS=e041 e041_encode.py ENC OUT_DIR"""
import os, sys; ENC, OD = sys.argv[1:3]; H_ = os.path.dirname(os.path.abspath(__file__)); s = open(f"{H_}/fe_encode.py").read(); sys.argv = ["x", ENC, OD, "4000", "256"]; __file__ = f"{H_}/fe_encode.py"; exec(s[:s.index("with h5py.File(")])
P = {k: torch.tensor(v).cuda() for k, v in np.load(f"{OD}/pca.npz").items() if k != "var_kept"}
with h5py.File(f"{DS}/test_main.h5") as h:
    off, ln = h["ep_offset"][:], h["ep_len"][:]; W = np.concatenate([o + np.linspace(0, l - 40, 4)[1:3].astype(int) for o, l in zip(off, ln)])[:, None] + 5 * np.arange(8); q = np.unique(W); assert not os.path.exists(f"{OD}/test.npy")
    Z = np.lib.format.open_memmap(f"{OD}/part.npy", "w+", np.float16, (len(h["pixels"]), C * 64))
    for i in range(0, len(q), 32):
        j = q[i:i + 32]; g = grid(h["pixels"][j]); z = (torch.einsum("nchw,ck->nkhw", g - P["mu"][None, :, None, None], P["W"]) - P["m"][None, :, None, None]) / P["s"][None, :, None, None]; Z[j] = z.reshape(len(z), -1).half().cpu().numpy()
    Z.flush(); os.rename(f"{OD}/part.npy", f"{OD}/test.npy"); print("ENCODED", ENC, len(q), flush=True)
