#!/bin/bash
# E025 world v3, two pilots, 15,000 steps each on e025v3/D1, seed 5001; full G0/G2 check after each.
#   C (the proposed fix): 2 scenes x 64 per batch + IDM 1 + multi-step IDM 1 (k = 2, 3; AC-State)
#   D (de-confounding pilot B): mixed batches + IDM 1 -> tells whether IDM alone made the pusher visible, or the batches did
say(){ echo "[$(date '+%a %H:%M')] $*"; }
g0(){ (cd ~/projects/jepa/experiments/dictionary && E025_DS=e025v3 PYTHONPATH=~/projects/jepa/le-wm ~/venvs/jepa/bin/python e025_g0.py $1 $2 ~/jepa_data/results/e025/g0_$3.json > ~/jepa_data/logs/g0_$3.log 2>&1) && say "G0 $3: $(grep 'read R2\|gates' ~/jepa_data/logs/g0_$3.log | tr '\n' ' ')" || say "G0 $3 FAILED"; }
while pgrep -f "[t]rain_resume.py" >/dev/null; do sleep 30; done
cd ~/projects/jepa/le-wm; export STABLEWM_HOME=~/jepa_data LOCAL_DATASET_DIR=~/jepa_data IDM_PRED_W=0
for spec in "sg64_w1_long1 64 1 1" "mixed_w1 0 1 0"; do
  set -- $spec; R=e025v3_pilot_$1; W=~/jepa_data/checkpoints/lewm_$R; [ -f $W/DONE ] && { say "$R done before"; continue; }
  export SPT_CACHE_DIR=~/jepa_data/spt/$R SCENE_GROUP=$2 IDM_W=$3 IDM_LONG_W=$4; mkdir -p $SPT_CACHE_DIR $W; say "pilot $R starts"
  PYTHONPATH=. ~/venvs/jepa/bin/python ../repro/train_resume.py data=pusht seed=5001 subdir=$R output_model_name=lewm_$R data.dataset.name=e025v3/D1.h5 num_workers=10 trainer.max_epochs=10 +trainer.max_steps=15000 wandb.enabled=false >> ~/jepa_data/logs/$R.log 2>&1 && touch $W/DONE && say "pilot $R finished" || { say "PILOT $R FAILED"; continue; }
  g0 $W $(ls -v $W/weights_epoch_*.pt | tail -1 | xargs basename) $R
done; say "E025 LONG DONE"
