#!/bin/bash
# E016: robot test with the E015 dictionary on split 4, after E013. Resumable. Jetson: nohup bash queue_e016.sh > ~/jepa_data/logs/e016.log 2>&1 &
R=~/projects/jepa; PY=~/venvs/jepa/bin/python; OUT=~/jepa_data/results/e016; Z=$R/results/e015/final_ours2_released_split4.npz; L=~/jepa_data/logs/e013.log; mkdir -p $OUT; [ -f $Z ] || { echo "no dictionary"; exit 1; }
export STABLEWM_HOME=~/jepa_data OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4; cd $R/experiments/dictionary
[ -f $OUT/maps.npz ] || CUDA_VISIBLE_DEVICES="" JEPA_LOCAL=~/jepa_data/local12 $PY e013_maps.py ours2 released 4 $Z $OUT/maps.npz || exit 1
until grep -q "E013 FINISHED" $L; do if ! pgrep -f "[q]ueue_e013.sh" >/dev/null; then sleep 5; grep -q "E013 FINISHED" $L || { echo "E013 stopped without finishing; E016 not started"; exit 1; }; fi; sleep 60; done
date; cd $R/le-wm; ck="released=models--quentinll--lewm-pusht ours2=lewm_seed3073:weights_epoch_10.pt"
run(){ PYTHONPATH=. python3 ../repro/free_cache.py $PY ../experiments/dictionary/closed_loop_tf.py $1 $2 300 $OUT/maps.npz $3 $OUT $ck conds=$4; }
for c in own_goal,zero,none,plain1024 wrong_zero,wrong_own; do run ours2 released f $c; run released ours2 g $c; done
date; echo E016 FINISHED
