#!/bin/bash
# E025 pilot: three 15,000-step runs on D1 (seed 5001), inverse-dynamics weight 0, 0.1, 1. One GPU job at a time. Log: ~/jepa_data/logs/e025_pilot.log
say(){ echo "[$(date '+%a %H:%M')] $*"; }
while ! grep -q "E025 DATA DONE" ~/jepa_data/logs/e025_data.log; do grep -q "E025 DATA FAILED" ~/jepa_data/logs/e025_data.log && { say "data failed, pilot not started"; exit 1; }; sleep 60; done
cd ~/projects/jepa/le-wm; export STABLEWM_HOME=~/jepa_data LOCAL_DATASET_DIR=~/jepa_data
for w in 0 0.1 1; do
  R=e025_pilot_w$w; W=~/jepa_data/checkpoints/lewm_$R; [ -f $W/DONE ] && { say "$R done before"; continue; }
  export SPT_CACHE_DIR=~/jepa_data/spt/$R IDM_W=$w; mkdir -p $SPT_CACHE_DIR $W; say "pilot $R starts"
  PYTHONPATH=. ~/venvs/jepa/bin/python ../repro/train_resume.py data=pusht seed=5001 subdir=$R output_model_name=lewm_$R data.dataset.name=e025/D1.h5 num_workers=10 trainer.max_epochs=10 +trainer.max_steps=15000 wandb.enabled=false >> ~/jepa_data/logs/$R.log 2>&1 && touch $W/DONE && say "pilot $R finished" || say "PILOT $R FAILED"
done; say "E025 PILOT DONE"
