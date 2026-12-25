#!/bin/bash
# Master queue from 2026-12-20: E018 (position message), E019 (models with disjoint demonstrations), then E017 part 2. Starts after E016. Every stage is resumable: rerun this script.
# Jetson: nohup bash queue_main.sh >> ~/jepa_data/logs/main.log 2>&1 &
R=~/projects/jepa; PY=~/venvs/jepa/bin/python; J=~/jepa_data; X=$R/experiments/dictionary; export STABLEWM_HOME=$J OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
say(){ echo "[$(date '+%a %H:%M')] $*"; }
while pgrep -f "[q]ueue_e016.sh" >/dev/null; do sleep 60; done
grep -q "E016 FINISHED" $J/logs/e016.log && say "E016 finished" || say "WARNING: E016 ended without finishing"
# --- E018: same starts, goals and planner as E016; results are added to the same files
cd $R/le-wm; ck="released=models--quentinll--lewm-pusht ours2=lewm_seed3073:weights_epoch_10.pt"; O=$J/results/e016
loop(){ PYTHONPATH=. python3 ../repro/free_cache.py $PY ../experiments/dictionary/closed_loop_tf.py "$@"; }
export POS=$J/results/e018/pos.npz; loop ours2 released 300 $O/maps.npz f $O $ck conds=pos_exact,pos_read; loop released ours2 300 $O/maps.npz g $O $ck conds=pos_exact,pos_read; unset POS; say "E018 DONE"
# --- vec2vec: does our re-implementation pass a known answer (same frames, secret rotation)? Two learning rates side by side, about 1 hour at most
cd $X; if [ ! -f $J/logs/v2v_known_done ]; then for l in 1 5; do JEPA_LOCAL=$J/local12 timeout 5400 $PY -u vec2vec.py known 60000 0 lrx=$l > $J/logs/v2v_known_$l.log 2>&1 & V="$V $!"; done; wait $V; touch $J/logs/v2v_known_done; say "VEC2VEC KNOWN-ANSWER DONE"; tail -n 1 $J/logs/v2v_known_1.log $J/logs/v2v_known_5.log; fi
# --- E019: two models, 70 demonstrations each, none shared; 14 epochs is about as many training steps as 5.3 epochs of the full set
unset OPENBLAS_NUM_THREADS OMP_NUM_THREADS
train(){ W=$J/checkpoints/lewm_$1/weights_epoch_14.pt; for try in 1 2 3; do [ -f $W ] && break; say "training $1, attempt $try"; TRAIN_EPS=$J/splits/$1.npy RUN=pusht_$1 bash $R/repro/train_jetson.sh $2 trainer.max_epochs=14; sleep 60
  while pgrep -f "[t]rain_resume.py .*subdir=pusht_$1 " >/dev/null; do sleep 60; done; done; [ -f $W ] && say "$1 trained" || { say "TRAINING $1 FAILED"; return 1; }; }
if train halfA 4001 && train halfB 4002; then
  sleep 30; export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4; E=$J/results/e019; D=$J/local19/data; mkdir -p $E $D; cd $R/le-wm; H="halfA=lewm_halfA:weights_epoch_14.pt halfB=lewm_halfB:weights_epoch_14.pt"
  [ -f $E/latents.npz ] || PYTHONPATH=. python3 ../repro/free_cache.py $PY ../experiments/dictionary/encode_fresh.py $E/latents.npz $H
  [ -f $E/many.npz ] || PYTHONPATH=. python3 ../repro/free_cache.py $PY ../experiments/dictionary/encode_many.py $E/many.npz $H
  for f in latents.npz bank.npy module.py eps.npz; do ln -sf $J/local/data/$f $D/$f; done; ln -sf $E/latents.npz $D/latents_e010.npz; for m in halfA halfB; do ln -sf $E/pred_$m.pt $D/pred_$m.pt; done
  cd $X; export JEPA_LOCAL=$J/local19 MANY=$E/many.npz DENSE_OUT=../../results/e019; [ -f $DENSE_OUT/final_halfA_halfB_split7.npz ] || $PY -u dense_final.py halfA:halfB:7:new:zero
  Z=$R/results/e019/final_halfA_halfB_split7.npz; [ -f $E/maps.npz ] || $PY e013_maps.py halfA halfB 7 $Z $E/maps.npz; unset JEPA_LOCAL MANY DENSE_OUT; say "E019 offline part done"
  cd $R/le-wm; loop halfA halfB 300 $E/maps.npz f $E $H conds=own_goal,zero,none,plain1024,wrong_zero; loop halfB halfA 300 $E/maps.npz g $E $H conds=own_goal,zero,none,plain1024,wrong_zero; say "E019 DONE"
fi
# --- E017 part 2, last
export OPENBLAS_NUM_THREADS=6 OMP_NUM_THREADS=6 JEPA_LOCAL=$J/local12; cd $X; K=""; for a in x y; do for d in low high; do for p in ours2:released:1 ours:ours2:2 ours:released:3; do K="$K $p:$a:$d"; done; done; done
$PY -u region_fix.py $K out=../../results/e017/actions; say "ALL FINISHED"
