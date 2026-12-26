"""E030 repair, step 1: more real footage. Next files of the same fixed random order as bridge_get.py: 16 more for D, 16 more for V, 3 NEW test files (the first test files have been used for a gate and its diagnosis). Same size check as bridge_fix.py. Writes only new files: more.parquet, raw/v_*.mp4."""
import os, re, subprocess, numpy as np, pandas as pd; from concurrent.futures import ThreadPoolExecutor
O = os.path.expanduser("~/jepa_data/bridge"); v = "videos/observation.images.image_0/"; e = pd.read_parquet(f"{O}/raw/ep_000.parquet")[["episode_index", "tasks", "length", "dataset_from_index", v + "chunk_index", v + "file_index", v + "from_timestamp"]]; e.columns = ["ep", "task", "len", "row", "chunk", "file", "t0"]; e["task"] = e.task.map(lambda x: x[0] if len(x) else "")
F = sorted(set(zip(e.chunk, e.file))); p = np.random.default_rng(30).permutation(len(F)); old = pd.read_parquet(f"{O}/episodes.parquet"); assert set(zip(old.chunk, old.file)) == {F[i] for i in p[:39]}, "file order changed"; print("files in all", len(F)); S = dict(test2=p[39:42], D=p[42:58], V=p[58:74]); e["split"] = ""
for k, q in S.items():
    for i in q: e.loc[(e.chunk == F[i][0]) & (e.file == F[i][1]), "split"] = k
e = e[(e.split != "") & (e.len >= 17)]; e.to_parquet(f"{O}/more.parquet"); print(e.groupby("split").agg(eps=("ep", "size"), frames=("len", "sum")))
L = [(f"https://huggingface.co/datasets/nvidia/bridge_lerobot_v3/resolve/main/{v}chunk-{F[i][0]:03d}/file-{F[i][1]:03d}.mp4", f"{O}/raw/v_{F[i][0]:03d}_{F[i][1]:03d}.mp4") for k in S for i in S[k]]; s = open(os.path.dirname(os.path.abspath(__file__)) + "/bridge_fix.py").read(); exec(s[s.index("def one"):s.index("with Thread")])
with ThreadPoolExecutor(3) as t: r = list(t.map(one, L))
print("files", len(r), "good", r.count("ok"), [x for x in r if x != "ok"]); print("MORE", "DONE" if r.count("ok") == len(L) else "FAILED", flush=True)
