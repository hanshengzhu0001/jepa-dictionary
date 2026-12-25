"""Whole-latent linear (INTACT-type) messages for robot step 2, 3,600 shared moments. usage: many_whole.py ENC_SENDER.npz SENDER_DIR RECEIVER_DIR OUT_DIR"""
import os, sys, numpy as np, torch
EN, S, R, OUT = sys.argv[1:5]; s = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fe_translate3.py")).read(); exec(s[s.index("def gridge("):s.index("for n in (1024")])
a, b = [torch.from_numpy(np.load(f"{d}/pool.npy")[:3600]).cuda().float() for d in (S, R)]; Z = np.load(EN); np.save(f"{OUT}/imag1_whole.npy", gridge(a, b, torch.tensor(Z["imag"][:, 0]).cuda().float()).cpu().numpy()); print("WHOLE DONE")
