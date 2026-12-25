#!/bin/bash
# E017 GPU part: do actions add anything to the new-region repair? After E016. Jetson: nohup bash queue_e017.sh > ~/jepa_data/logs/e017.log 2>&1 &
R=~/projects/jepa; PY=~/venvs/jepa/bin/python; L=~/jepa_data/logs/e016.log; cd $R/experiments/dictionary
until grep -q "E016 FINISHED" $L; do if ! pgrep -f "[q]ueue_e016.sh" >/dev/null; then sleep 5; grep -q "E016 FINISHED" $L || echo "E016 stopped early; GPU is free, continuing"; break; fi; sleep 60; done
date; export JEPA_LOCAL=~/jepa_data/local12 OPENBLAS_NUM_THREADS=6 OMP_NUM_THREADS=6; K=""
for a in x y; do for d in low high; do for p in ours2:released:1 ours:ours2:2 ours:released:3; do K="$K $p:$a:$d"; done; done; done
$PY -u region_fix.py $K out=../../results/e017/actions; date; echo E017 FINISHED
