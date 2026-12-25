# ADR-0006: LeWM PushT reproduction protocol

- Status: accepted; the **Resume** bullet is wrong and superseded by [ADR-0008](0008-resume-training.md); the pass criterion and statistics are superseded by [ADR-0009](0009-simulation-benchmark-suite.md)
- Date: 2026-12-17

## Context
Everything downstream compares against LeWM. Reading the code (le-wm `8edfeb3`, stable-worldmodel 0.1.1) turned up several traps.

## Decision
- **Pin** le-wm `8edfeb3` and `stable-worldmodel[train,env,format]==0.1.1`.
- **Data format:** `config/train/data/pusht.yaml` names `pusht_expert_train.lance`, but HF ships `pusht_expert_train.h5.zst` (13.1 GB). Decompress it and pass `data.dataset.name=pusht_expert_train.h5`. swm auto-detects HDF5.
- **Paths:** swm 0.1.1 reads datasets from `<root>/datasets/` and checkpoints from `$STABLEWM_HOME/checkpoints/`. The le-wm README (which says the datasets go directly under `$STABLEWM_HOME`) is outdated.
  - Datasets go on local disk (`LOCAL_DATASET_DIR=/content/swm` for training, `cache_dir=/content/swm` for eval).
  - Checkpoints go on Drive (`STABLEWM_HOME`).
- **Resume:** the default `subdir=${hydra:job.id}` changes on every launch, so a restart would begin training from scratch. Always pass a fixed `subdir=pusht_seed<SEED>`.
- **Checkpoint loading:** `eval.py` uses `swm.wm.utils.load_pretrained`, which loads HF repos (`quentinll/lewm-pusht`) and our `weights_epoch_N.pt` + `config.json` directly. The README's `_object.ckpt` conversion is not needed.
- **Pass criterion:** Stage B ≥ 93% (within 1σ of 96.0 ± 2.83) on the paper protocol: 50 episodes, goal 25 steps ahead, budget 50, CEM.
- **Statistics for our own claims:** 200 episodes × 3 eval seeds, bootstrap 95% CIs, and seed-paired comparisons.

## Consequences
If Stage A fails, the problem is the environment or eval, not training. If A passes and B fails, compare training configs against the HF `config.json` (it has `action_encoder.input_dim=10`, i.e. frameskip 5 × action dim 2).
