# ADR-0008: Resume through `repro/train_resume.py`

- Status: accepted. Supersedes the **Resume** bullet of ADR-0006.
- Date: 2026-12-17

## Context
ADR-0006 said a fixed `subdir` makes relaunches resume. That was never tested and is **wrong**:
- `train.py` looks for `<run_dir>/<name>_weights.ckpt`. The full checkpoint is written elsewhere, to `$SPT_CACHE_DIR/runs/<date>/<time>/<id>/checkpoints/last.ckpt` (default `~/.cache/stable-pretraining`, which Colab wipes).
- `spt.Manager` defaults to `weights_only=True`, documented as discarding optimizer and scheduler state.

## Decision
- Launch training through `repro/train_resume.py`. It loads the newest `last.ckpt` under `SPT_CACHE_DIR` with full state.
- Give every run its own persistent `SPT_CACHE_DIR`: `~/jepa_data/spt/<run>` on the Jetson, Drive on Colab.
- `train_jetson.sh` refuses to start a run that is already training.

## Evidence
`repro/test_resume.sh` on the Jetson: batch 8, 100 steps/epoch, `kill -9` in the third epoch. The relaunch started at epoch index 2, global step 200, lr 2.54e-05, Adam step 200, and finished. Not tested on Colab.

## Consequences
- An interruption loses the current partial epoch (up to ~2.9 h for PushT).
- The shuffle generator is not restored, so a resumed run repeats earlier shuffle orders. Record any resume in the experiment log.
- Seed 3072 was started with plain `train.py`. Its checkpoint folder is symlinked into `~/jepa_data/spt/pusht_seed3072`, so `train_jetson.sh 3072` will find it.
- **Side jobs on the Jetson:** the dataset fills the page cache, and a second GPU job can then stall in the kernel. Start side jobs with `python3 repro/free_cache.py <command>`. A full-batch (128) second training job stalled even so, with memory fragmented; avoid those.
