#!/bin/bash
# E025 pilot 4: encoder IDM 0.1 + predicted-latent IDM 0.1 (SLIM style), same settings as pilots 1-3. Waits for those to finish (one GPU job at a time).
say(){ echo "[$(date '+%a %H:%M')] $*"; }
while ! grep -q "E025 PILOT DONE" ~/jepa_data/logs/e025_pilot.log; do sleep 60; done
cd ~/projects/jepa/le-wm; export STABLEWM_HOME=~/jepa_data LOCAL_DATASET_DIR=~/jepa_data
R=e025_pilot_w0.1_pred0.1; W=~/jepa_data/checkpoints/lewm_$R; [ -f $W/DONE ] && { say "$R done before"; exit 0; }
export SPT_CACHE_DIR=~/jepa_data/spt/$R IDM_W=0.1 IDM_PRED_W=0.1; mkdir -p $SPT_CACHE_DIR $W; say "pilot $R starts"
PYTHONPATH=. ~/venvs/jepa/bin/python ../repro/train_resume.py data=pusht seed=5001 subdir=$R output_model_name=lewm_$R data.dataset.name=e025/D1.h5 num_workers=10 trainer.max_epochs=10 +trainer.max_steps=15000 wandb.enabled=false >> ~/jepa_data/logs/$R.log 2>&1 && touch $W/DONE && say "pilot $R finished" || say "PILOT $R FAILED"
say "E025 PILOT4 DONE"
