# E001 note: evaluation on the Jetson (2026-12-17)

`repro/eval_compat.py` wraps le-wm `eval.py`:
- It monkeypatches `swm.wm.utils.load_pretrained` so it remaps transformers-4 → 5 ViT keys before a strict load.
- It runs `eval.py` via `runpy`, so Hydra still finds `config/eval`.

Usage, from `~/projects/jepa/le-wm`:
```
export STABLEWM_HOME=~/jepa_data SDL_VIDEODRIVER=dummy
PYTHONPATH=. ~/venvs/jepa/bin/python ../repro/eval_compat.py --config-name=pusht.yaml \
  policy=<hf repo | run/weights_epoch_N.pt> cache_dir=$HOME/jepa_data [eval.num_eval=50]
```

Smoke test: released `quentinll/lewm-pusht`, 3 episodes, gave **3/3 success** (CEM ~13 s/solve, GPU shared with training). This confirms the key remap is functionally correct. The full 50-episode Stage A is still to run.
