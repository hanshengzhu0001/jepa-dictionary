#!/bin/bash
# E025 world v3, pilot B: two scenes per batch (SCENE_GROUP=64; a scene has only about 105 windows, so 128 from one scene is impossible) + IDM 1; starts after pilot A's full G0 check. Full G0/G2 after.
say(){ echo "[$(date '+%a %H:%M')] $*"; }
while pgrep -f "[t]rain_resume.py" >/dev/null; do sleep 30; done
cd ~/projects/jepa/le-wm; export STABLEWM_HOME=~/jepa_data LOCAL_DATASET_DIR=~/jepa_data SCENE_GROUP=64 IDM_W=1 IDM_PRED_W=0
R=e025v3_pilot_sg64_w1; W=~/jepa_data/checkpoints/lewm_$R; export SPT_CACHE_DIR=~/jepa_data/spt/$R; mkdir -p $SPT_CACHE_DIR $W; say "pilot $R starts"
PYTHONPATH=. ~/venvs/jepa/bin/python ../repro/train_resume.py data=pusht seed=5001 subdir=$R output_model_name=lewm_$R data.dataset.name=e025v3/D1.h5 num_workers=10 trainer.max_epochs=10 +trainer.max_steps=15000 wandb.enabled=false >> ~/jepa_data/logs/$R.log 2>&1 && touch $W/DONE && say "pilot $R finished" || { say "PILOT $R FAILED"; exit 1; }
WT=$(ls -v $W/weights_epoch_*.pt | tail -1 | xargs basename)
(cd ~/projects/jepa/experiments/dictionary && E025_DS=e025v3 PYTHONPATH=~/projects/jepa/le-wm ~/venvs/jepa/bin/python e025_g0.py $W $WT ~/jepa_data/results/e025/g0_$R.json > ~/jepa_data/logs/g0_$R.log 2>&1) && say "G0 $R: $(grep gates ~/jepa_data/logs/g0_$R.log | tail -1)" || say "G0 $R FAILED"
