"""E030: choose and download BridgeData V2 video files (camera image_0) and list their episodes. Files are spread over the whole set; D and V train on DIFFERENT files, the dictionary pool and the test set are files neither model has seen."""
import os, subprocess, numpy as np, pandas as pd
O = os.path.expanduser("~/jepa_data/bridge"); e = pd.read_parquet(f"{O}/raw/ep_000.parquet"); v = "videos/observation.images.image_0/"; e = e[["episode_index", "tasks", "length", "dataset_from_index", v + "chunk_index", v + "file_index", v + "from_timestamp"]]; e.columns = ["ep", "task", "len", "row", "chunk", "file", "t0"]
e["task"] = e.task.map(lambda x: x[0] if len(x) else ""); F = sorted(set(zip(e.chunk, e.file))); n = len(F); print("video files", n, "episodes", len(e), "length pct 5 50 95", np.percentile(e.len, [5, 50, 95]))
p = np.random.default_rng(30).permutation(n); S = dict(D=p[:16], V=p[16:32], pool=p[32:36], test=p[36:39]); e["split"] = ""
for k, q in S.items():
    for i in q: e.loc[(e.chunk == F[i][0]) & (e.file == F[i][1]), "split"] = k
e = e[(e.split != "") & (e.len >= 17)]; e.to_parquet(f"{O}/episodes.parquet"); print(e.groupby("split").agg(eps=("ep", "size"), frames=("len", "sum"), tasks=("task", "nunique"), files=("file", "nunique")))
T = {k: set(e[(e.split == k)].task) - {""} for k in S}; print("share of test episodes whose instruction also occurs in training", {k: round(float(e[e.split == "test"].task.isin(T[k]).mean()), 2) for k in ("D", "V", "pool")})
L = "".join(f'url = "https://huggingface.co/datasets/nvidia/bridge_lerobot_v3/resolve/main/{v}chunk-{F[i][0]:03d}/file-{F[i][1]:03d}.mp4"\noutput = "{O}/raw/v_{F[i][0]:03d}_{F[i][1]:03d}.mp4"\n' for k in S for i in S[k]); open(f"{O}/get.txt", "w").write(L)
r = subprocess.run(["curl", "-sSLf", "-Z", "--parallel-max", "4", "--retry", "5", "-C", "-", "-K", f"{O}/get.txt"]); print("DOWNLOAD", "DONE" if r.returncode == 0 else f"FAILED {r.returncode}", flush=True)
