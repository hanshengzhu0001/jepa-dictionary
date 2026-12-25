"""Generates repro/lewm_pusht_colab.ipynb. Edit here, then re-run."""
import json, pathlib
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip()})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip()})

md("""
# Reproduce LeWorldModel on PushT (Colab A100)
Target (LeWM paper, Table 5): **96.0 ± 2.83 % success**, 3 training seeds, 50 eval episodes, CEM, budget 50.
Protocol: docs/adr/0006-lewm-reproduction-protocol.md.

- **Stage A** evaluates the released HF checkpoint. That validates the env, data and planner with zero training.
- **Stage B** trains from scratch (seed 3072) and evaluates.
- **Pinned versions:** le-wm `8edfeb3`, stable-worldmodel `0.1.1`.
- Data lives on local disk (fast). Checkpoints live on Drive. Training resumes from the last **completed epoch** after a disconnect (via `train_resume.py`).
- The resume logic was crash-tested on the Jetson, **not yet on Colab**.
""")
code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
from google.colab import drive; drive.mount('/content/drive')
import os
os.environ['STABLEWM_HOME'] = '/content/drive/MyDrive/jepa/stablewm'   # checkpoints + results (persistent)
os.environ['LOCAL_DATASET_DIR'] = '/content/swm'                        # datasets (fast local disk)
os.environ['MUJOCO_GL'] = 'egl'
for p in [os.environ['STABLEWM_HOME'], '/content/swm/datasets']: os.makedirs(p, exist_ok=True)
""")
code("""
%cd /content
!git clone -q https://github.com/lucas-maes/le-wm && cd le-wm && git checkout -q 8edfeb3 && git log -1 --oneline
!pip -q install "stable-worldmodel[train,env,format]==0.1.1" zstandard huggingface_hub
""")
md("## Data (13 GB compressed). Download to local disk, decompress, then delete the archive.")
code("""
%cd /content/swm/datasets
!test -f pusht_expert_train.h5 || (hf download quentinll/lewm-pusht --repo-type dataset --local-dir . && zstd -d --rm pusht_expert_train.h5.zst)
!ls -lh
""")
md("## Stage A: evaluate the released checkpoint (expected ≈ 96%)")
code("""
%cd /content/le-wm
# swm 0.1.1 load_pretrained() fetches HF repos directly (the README's object-ckpt conversion is outdated).
# eval.py reads the dataset from cfg.cache_dir/datasets/<name>.h5
!python eval.py --config-name=pusht.yaml policy=quentinll/lewm-pusht cache_dir=/content/swm \\
    output.filename=stageA_released.txt 2>&1 | tail -20
""")
code("%%writefile /content/train_resume.py\n" + pathlib.Path(__file__).with_name("train_resume.py").read_text())
md("""
## Stage B: train from scratch
- `train_resume.py` makes a restarted cell **resume**; plain `train.py` would start over. `SPT_CACHE_DIR` must be on Drive and unique to the run.
- The dataset name points at the `.h5` file, because the repo config says `.lance` but HF ships h5.
- 10 epochs, as in the paper (the repo config says 100; see ADR-0007). Re-run this cell after a disconnect.
""")
code("""
%cd /content/le-wm
SEED = 3072
os.environ['SPT_CACHE_DIR'] = f"{os.environ['STABLEWM_HOME']}/spt/pusht_seed{SEED}"
os.makedirs(os.environ['SPT_CACHE_DIR'], exist_ok=True)
!PYTHONPATH=. python /content/train_resume.py data=pusht seed={SEED} subdir=pusht_seed{SEED} output_model_name=lewm_seed{SEED} \\
    data.dataset.name=pusht_expert_train.h5 num_workers=8 trainer.max_epochs=10 2>&1 | tail -30
""")
code("""
import os, glob; H=os.environ['STABLEWM_HOME']
ck = sorted(glob.glob(f'{H}/checkpoints/lewm_seed{SEED}/weights_epoch_*.pt'), key=lambda p:int(p.split('_')[-1][:-3]))
print(ck[-3:])
last = os.path.basename(ck[-1])
# path is relative to $STABLEWM_HOME/checkpoints; config.json (target jepa.JEPA) sits beside it
!python eval.py --config-name=pusht.yaml policy=lewm_seed{SEED}/{last} cache_dir=/content/swm \\
    output.filename=stageB_seed{SEED}.txt 2>&1 | tail -20
""")
md("""
## Record results
Copy the success rates into `docs/experiments/E001-lewm-pusht-repro.md`.
**Pass criterion:** within 1σ of 96.0 (≥ 93%) on 50 episodes.
Then re-evaluate the *same* checkpoint with `eval.num_eval=200` and 3 eval seeds. That gives tight CIs, which we need later (ADR-0006).
""")
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100"},
      "kernelspec": {"name": "python3", "display_name": "Python 3"}}, "nbformat": 4, "nbformat_minor": 5}
p = pathlib.Path(__file__).with_name("lewm_pusht_colab.ipynb")
p.write_text(json.dumps(nb, indent=1)); print("wrote", p)
