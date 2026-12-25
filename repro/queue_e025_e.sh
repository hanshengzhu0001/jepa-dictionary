#!/bin/bash
# Pilot E (only if pilot D's pusher read R2 < 0.5): 2 scenes x 64 per batch, no IDM. Fills the "batches only" cell. Rule written 2026-12-23 07:00.
say(){ echo "[$(date '+%a %H:%M')] $*"; }
while ! grep -q "E025 LONG DONE" ~/jepa_data/logs/e025_long.log; do sleep 60; done
J=~/jepa_data/results/e025/g0_e025v3_pilot_mixed_w1.json; [ -f $J ] || { say "no pilot D result; E not run"; exit 1; }
P=$(~/venvs/jepa/bin/python -c "import json; print(json.load(open('$J'))['read']['pusher'])"); say "pilot D pusher R2 $P"
~/venvs/jepa/bin/python -c "import sys; sys.exit(0 if $P < .5 else 1)" || { say "D high: IDM alone explains the pusher; E not needed"; exit 0; }
while pgrep -f "[t]rain_resume.py" >/dev/null; do sleep 30; done
cd ~/projects/jepa/le-wm; export STABLEWM_HOME=~/jepa_data LOCAL_DATASET_DIR=~/jepa_data SCENE_GROUP=64 IDM_W=0 IDM_PRED_W=0 IDM_LONG_W=0
R=e025v3_pilot_sg64_w0; W=~/jepa_data/checkpoints/lewm_$R; export SPT_CACHE_DIR=~/jepa_data/spt/$R; mkdir -p $SPT_CACHE_DIR $W; say "pilot E starts"
PYTHONPATH=. ~/venvs/jepa/bin/python ../repro/train_resume.py data=pusht seed=5001 subdir=$R output_model_name=lewm_$R data.dataset.name=e025v3/D1.h5 num_workers=10 trainer.max_epochs=10 +trainer.max_steps=15000 wandb.enabled=false >> ~/jepa_data/logs/$R.log 2>&1 && touch $W/DONE || { say "PILOT E FAILED"; exit 1; }
(cd ~/projects/jepa/experiments/dictionary && E025_DS=e025v3 PYTHONPATH=~/projects/jepa/le-wm ~/venvs/jepa/bin/python e025_g0.py $W $(ls -v $W/weights_epoch_*.pt | tail -1 | xargs basename) ~/jepa_data/results/e025/g0_$R.json > ~/jepa_data/logs/g0_$R.log 2>&1) && say "G0 $R: $(grep 'read R2\|gates' ~/jepa_data/logs/g0_$R.log | tr '\n' ' ')"
say "E025 E DONE"
