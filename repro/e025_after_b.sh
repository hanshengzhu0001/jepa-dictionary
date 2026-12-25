#!/bin/bash
# E025 decision chain after pilot B (rules written 2026-12-23 00:30, before pilot B's result).
#   Read R2 = min(pusher, objects sorted) from pilot B's G0 check.
#   PASS:  all of G0a, G0b, G0c, G2 pass, or read R2 >= 0.5  -> train M1 with pilot B's recipe (2 scenes x 64 + IDM 1), 100,000 steps on e025v3/D1, seed 5001; then G0 on M1. Stop there (M2/M3 after review).
#   FAIL:  read R2 < 0.5 -> plain-world diagnostic: train the PushT recipe (mixed batches, no IDM) on world v4 for 15,000 steps; G0 on it. Stop there.
#          v4 read R2 >= 0.5 means the model can learn this world's motion and scene variety is the obstacle; < 0.5 means the model or world rendering is the obstacle (-> GOLeWM). Either way the next step needs review.
say(){ echo "[$(date '+%a %H:%M')] $*"; }
L=~/jepa_data/logs/e025v3sg128.log; J=~/jepa_data/results/e025/g0_e025v3_pilot_sg64_w1.json
while ! grep -q "G0 e025v3_pilot_sg64_w1\|PILOT e025v3_pilot_sg64_w1 FAILED" $L; do sleep 60; done
while pgrep -f "[t]rain_resume.py" >/dev/null; do sleep 30; done
[ -f $J ] || { say "pilot B has no G0 result; stopping"; exit 1; }
V=$(~/venvs/jepa/bin/python -c "import json; r=json.load(open('$J')); g=r['gates']; m=min(r['read']['pusher'], r['read']['objects_sorted']); print('PASS' if all(g.values()) or m >= .5 else 'FAIL', round(m, 3))")
say "pilot B verdict: $V"
cd ~/projects/jepa/le-wm; export STABLEWM_HOME=~/jepa_data LOCAL_DATASET_DIR=~/jepa_data
g0(){ (cd ~/projects/jepa/experiments/dictionary && E025_DS=$4 PYTHONPATH=~/projects/jepa/le-wm ~/venvs/jepa/bin/python e025_g0.py $1 $2 ~/jepa_data/results/e025/g0_$3.json > ~/jepa_data/logs/g0_$3.log 2>&1) && say "G0 $3: $(grep 'read R2\|gates' ~/jepa_data/logs/g0_$3.log | tr '\n' ' ')" || say "G0 $3 FAILED"; }
if [ "${V%% *}" = PASS ]; then
  R=e025v3_M1; W=~/jepa_data/checkpoints/lewm_$R; export SPT_CACHE_DIR=~/jepa_data/spt/$R SCENE_GROUP=64 IDM_W=1 IDM_PRED_W=0; mkdir -p $SPT_CACHE_DIR $W; say "M1 starts (100,000 steps)"
  PYTHONPATH=. ~/venvs/jepa/bin/python ../repro/train_resume.py data=pusht seed=5001 subdir=$R output_model_name=lewm_$R data.dataset.name=e025v3/D1.h5 num_workers=10 trainer.max_epochs=20 +trainer.max_steps=100000 wandb.enabled=false >> ~/jepa_data/logs/$R.log 2>&1 && touch $W/DONE && say "M1 finished" || { say "M1 FAILED"; exit 1; }
  g0 $W $(ls -v $W/weights_epoch_*.pt | tail -1 | xargs basename) $R e025v3
else
  while ! grep -q "E025V4 DATA DONE\|E025V4 DATA FAILED" ~/jepa_data/logs/e025v4_data.log; do sleep 60; done
  grep -q "E025V4 DATA FAILED" ~/jepa_data/logs/e025v4_data.log && { say "v4 data failed"; exit 1; }
  R=e025v4_pilot_plain; W=~/jepa_data/checkpoints/lewm_$R; export SPT_CACHE_DIR=~/jepa_data/spt/$R SCENE_GROUP=0 IDM_W=0 IDM_PRED_W=0; mkdir -p $SPT_CACHE_DIR $W; say "plain-world pilot starts"
  PYTHONPATH=. ~/venvs/jepa/bin/python ../repro/train_resume.py data=pusht seed=5001 subdir=$R output_model_name=lewm_$R data.dataset.name=e025v4/D1.h5 num_workers=10 trainer.max_epochs=10 +trainer.max_steps=15000 wandb.enabled=false >> ~/jepa_data/logs/$R.log 2>&1 && touch $W/DONE && say "plain-world pilot finished" || { say "PLAIN PILOT FAILED"; exit 1; }
  g0 $W $(ls -v $W/weights_epoch_*.pt | tail -1 | xargs basename) $R e025v4
fi
say "E025 AFTER-B DONE"
