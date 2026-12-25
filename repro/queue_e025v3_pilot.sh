#!/bin/bash
# E025 world v3 pilots: 15,000 steps on e025v3/D1 (seed 5001); after each, the G0/G2 check on its final weights. One GPU job at a time.
say(){ echo "[$(date '+%a %H:%M')] $*"; }
while ! grep -q "E025V3 DATA DONE" ~/jepa_data/logs/e025v3_data.log; do grep -q "E025V3 DATA FAILED" ~/jepa_data/logs/e025v3_data.log && { say "data failed"; exit 1; }; sleep 60; done
cd ~/projects/jepa/le-wm; export STABLEWM_HOME=~/jepa_data LOCAL_DATASET_DIR=~/jepa_data
for spec in "w0 0 0" "w1 1 0" "w1p1 1 1"; do
  set -- $spec; R=e025v3_pilot_$1; W=~/jepa_data/checkpoints/lewm_$R; [ -f $W/DONE ] && { say "$R done before"; continue; }
  export SPT_CACHE_DIR=~/jepa_data/spt/$R IDM_W=$2 IDM_PRED_W=$3; mkdir -p $SPT_CACHE_DIR $W; say "pilot $R starts"
  PYTHONPATH=. ~/venvs/jepa/bin/python ../repro/train_resume.py data=pusht seed=5001 subdir=$R output_model_name=lewm_$R data.dataset.name=e025v3/D1.h5 num_workers=10 trainer.max_epochs=10 +trainer.max_steps=15000 wandb.enabled=false >> ~/jepa_data/logs/$R.log 2>&1 && touch $W/DONE && say "pilot $R finished" || { say "PILOT $R FAILED"; continue; }
  WT=$(ls -v $W/weights_epoch_*.pt | tail -1 | xargs basename)
  (cd ../experiments/dictionary && E025_DS=e025v3 PYTHONPATH=~/projects/jepa/le-wm ~/venvs/jepa/bin/python e025_g0.py $W $WT ~/jepa_data/results/e025/g0_$R.json > ~/jepa_data/logs/g0_$R.log 2>&1) && say "G0 $R: $(grep gates ~/jepa_data/logs/g0_$R.log | tail -1)" || say "G0 $R FAILED"
done; say "E025V3 PILOT DONE"
