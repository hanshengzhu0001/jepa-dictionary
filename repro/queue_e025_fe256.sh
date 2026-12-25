#!/bin/bash
# Route 3, 256 PCA channels (2026-12-24: 64 channels lost colour, local colour 76% -> 97% at 256). FE-D then FE-V: encode -> train 20k -> G0 v2 (+ old G0 for continuity).
say(){ echo "[$(date '+%a %H:%M')] $*"; }
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm
for e in dinov3 vjepa21; do
  O=~/jepa_data/fe/${e}_c256; mkdir -p $O; say "FE256 $e encode starts"
  $PY -u fe_encode.py $e $O 4000 256 >> ~/jepa_data/logs/fe256_$e.log 2>&1 || { say "FE256 $e ENCODE FAILED"; continue; }
  say "FE256 $e encoded ($(grep 'var kept' ~/jepa_data/logs/fe256_$e.log))"
  $PY -u fe_train.py $O 20000 5001 >> ~/jepa_data/logs/fe256_$e.log 2>&1 || { say "FE256 $e TRAIN FAILED"; continue; }
  say "FE256 $e trained: $(grep '^step' ~/jepa_data/logs/fe256_$e.log | tail -1)"
  E025_FE=1 E025_DS=e025v3 $PY e025_g0v2.py $O pred.pt ~/jepa_data/results/e025/g0v2_fe256_$e.json > ~/jepa_data/logs/g0v2_fe256_$e.log 2>&1 && say "G0v2 fe256_$e: $(grep 'G0a\|G0b\|gates' ~/jepa_data/logs/g0v2_fe256_$e.log | tr '\n' ' ')" || say "G0v2 fe256_$e FAILED"
done
say "E025 FE256 DONE"
