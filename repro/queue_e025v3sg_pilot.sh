#!/bin/bash
# E025 world v3 pilots with same-scene batches (8 scenes x 16 windows): IDM 0, IDM 1. 15,000 steps on e025v3/D1, seed 5001.
# Early G0 check on the first pilot's epoch-1 weights; full G0/G2 check after each pilot. One GPU training job at a time.
say(){ echo "[$(date '+%a %H:%M')] $*"; }
g0(){ (cd ~/projects/jepa/experiments/dictionary && E025_DS=e025v3 PYTHONPATH=~/projects/jepa/le-wm ~/venvs/jepa/bin/python e025_g0.py $1 $2 ~/jepa_data/results/e025/g0_$3.json > ~/jepa_data/logs/g0_$3.log 2>&1) && say "G0 $3: $(grep gates ~/jepa_data/logs/g0_$3.log | tail -1)" || say "G0 $3 FAILED"; }
cd ~/projects/jepa/le-wm; export STABLEWM_HOME=~/jepa_data LOCAL_DATASET_DIR=~/jepa_data SCENE_GROUP=16
for spec in "sg_w0 0" "sg_w1 1"; do
  set -- $spec; R=e025v3_pilot_$1; W=~/jepa_data/checkpoints/lewm_$R; [ -f $W/DONE ] && { say "$R done before"; continue; }
  export SPT_CACHE_DIR=~/jepa_data/spt/$R IDM_W=$2 IDM_PRED_W=0; mkdir -p $SPT_CACHE_DIR $W; say "pilot $R starts"
  if [ $1 = sg_w0 ]; then (while [ ! -f $W/weights_epoch_1.pt ]; do sleep 30; done; sleep 20; g0 $W weights_epoch_1.pt ${R}_ep1) & fi
  PYTHONPATH=. ~/venvs/jepa/bin/python ../repro/train_resume.py data=pusht seed=5001 subdir=$R output_model_name=lewm_$R data.dataset.name=e025v3/D1.h5 num_workers=10 trainer.max_epochs=10 +trainer.max_steps=15000 wandb.enabled=false >> ~/jepa_data/logs/$R.log 2>&1 && touch $W/DONE && say "pilot $R finished" || { say "PILOT $R FAILED"; continue; }
  g0 $W $(ls -v $W/weights_epoch_*.pt | tail -1 | xargs basename) $R
done; wait; say "E025V3SG PILOT DONE"
