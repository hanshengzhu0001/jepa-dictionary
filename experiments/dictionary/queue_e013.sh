#!/bin/bash
# E013: robot test, 300 tries per condition, after E012 finishes. Resumable: rerun this script and finished conditions are skipped.
# Jetson: nohup bash queue_e013.sh > ~/jepa_data/logs/e013.log 2>&1 &
R=~/projects/jepa; PY=~/venvs/jepa/bin/python; OUT=~/jepa_data/results/e013; Z=$R/results/e012/final_ours2_released_split1.npz; mkdir -p $OUT
until grep -q "E012 DONE" ~/jepa_data/logs/e012.log; do
  if ! pgrep -f "[q]ueue_e012.sh" >/dev/null; then sleep 5; grep -q "E012 DONE" ~/jepa_data/logs/e012.log || { echo "E012 stopped without finishing; E013 not started"; exit 1; }; fi; sleep 60; done
date; export STABLEWM_HOME=~/jepa_data OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
cd $R/experiments/dictionary; JEPA_LOCAL=~/jepa_data/local12 $PY e013_maps.py ours2 released 1 $Z $OUT/maps.npz || exit 1
cd $R/le-wm; ck="released=models--quentinll--lewm-pusht ours2=lewm_seed3073:weights_epoch_10.pt"
run(){ PYTHONPATH=. python3 ../repro/free_cache.py $PY ../experiments/dictionary/closed_loop_tf.py $1 $2 300 $OUT/maps.npz $3 $OUT $ck conds=$4; }
for c in own_goal,zero,none,plain1024 wrong_zero,wrong_own,plain64,raw; do run ours2 released f $c; run released ours2 g $c; done
date; echo E013 FINISHED
