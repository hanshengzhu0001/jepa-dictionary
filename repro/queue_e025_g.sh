#!/bin/bash
# Option 1 (2026-12-23): pilot G = v4 plain world + pilot B recipe (2 scenes x 64 per batch, IDM 1). One change vs v4 plain: the B recipe.
# Pre-registered: pusher >=.85 & objects >=.5 -> diagnosis confirmed; pusher high, objects <.5 -> IDM itself suppresses objects.
# Waits until the pilot E watcher has finished (run or skipped), so only one training job runs at a time.
say(){ echo "[$(date '+%a %H:%M')] $*"; }
while ! grep -q "E not needed\|E025 E DONE\|E not run\|PILOT E FAILED" ~/jepa_data/logs/e025_e.log 2>/dev/null; do sleep 60; done
while pgrep -f "[t]rain_resume.py" >/dev/null; do sleep 30; done
cd ~/projects/jepa/le-wm; export STABLEWM_HOME=~/jepa_data LOCAL_DATASET_DIR=~/jepa_data SCENE_GROUP=64 IDM_W=1 IDM_PRED_W=0 IDM_LONG_W=0 WS_SIGREG_W=0
R=e025v4_pilot_sg64_w1; W=~/jepa_data/checkpoints/lewm_$R; export SPT_CACHE_DIR=~/jepa_data/spt/$R; mkdir -p $SPT_CACHE_DIR $W; say "pilot G $R starts"
(while [ ! -f $W/weights_epoch_1.pt ]; do sleep 30; done; sleep 20; cd ~/projects/jepa/experiments/dictionary && E025_DS=e025v4 PYTHONPATH=~/projects/jepa/le-wm ~/venvs/jepa/bin/python e025_g0.py $W weights_epoch_1.pt ~/jepa_data/results/e025/g0_${R}_ep1.json > ~/jepa_data/logs/g0_${R}_ep1.log 2>&1 && say "G0 ${R}_ep1: $(grep 'read R2\|gates' ~/jepa_data/logs/g0_${R}_ep1.log | tr '\n' ' ')") &
PYTHONPATH=. ~/venvs/jepa/bin/python ../repro/train_resume.py data=pusht seed=5001 subdir=$R output_model_name=lewm_$R data.dataset.name=e025v4/D1.h5 num_workers=10 trainer.max_epochs=10 +trainer.max_steps=15000 wandb.enabled=false >> ~/jepa_data/logs/$R.log 2>&1 && touch $W/DONE && say "pilot G finished" || { say "PILOT G FAILED"; exit 1; }
(cd ~/projects/jepa/experiments/dictionary && E025_DS=e025v4 PYTHONPATH=~/projects/jepa/le-wm ~/venvs/jepa/bin/python e025_g0.py $W $(ls -v $W/weights_epoch_*.pt | tail -1 | xargs basename) ~/jepa_data/results/e025/g0_$R.json > ~/jepa_data/logs/g0_$R.log 2>&1) && say "G0 $R: $(grep 'read R2\|gates' ~/jepa_data/logs/g0_$R.log | tr '\n' ' ')"
wait; say "E025 G DONE"
