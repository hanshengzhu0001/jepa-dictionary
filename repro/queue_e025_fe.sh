#!/bin/bash
# Route 3 (2026-12-24): two separately trained world models on frozen encoders: FE-D (DINOv3 ViT-L) and FE-V (V-JEPA 2.1 ViT-L).
# Each: encode (8x8 grid, PCA 64 ch) -> train predictor 20k steps (seed 5001) -> G0 on test_main. Runs beside pilot K (GPU shared).
say(){ echo "[$(date '+%a %H:%M')] $*"; }
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm
for e in dinov3 vjepa21; do
  O=~/jepa_data/fe/$e; mkdir -p $O; say "FE $e encode starts"
  $PY -u fe_encode.py $e $O 4000 >> ~/jepa_data/logs/fe_$e.log 2>&1 || { say "FE $e ENCODE FAILED"; continue; }
  say "FE $e encoded ($(grep 'var kept' ~/jepa_data/logs/fe_$e.log))"
  $PY -u fe_train.py $O 20000 5001 >> ~/jepa_data/logs/fe_$e.log 2>&1 || { say "FE $e TRAIN FAILED"; continue; }
  say "FE $e trained: $(grep '^step' ~/jepa_data/logs/fe_$e.log | tail -1)"
  E025_FE=1 E025_DS=e025v3 $PY e025_g0.py $O pred.pt ~/jepa_data/results/e025/g0_fe_$e.json > ~/jepa_data/logs/g0_fe_$e.log 2>&1 && say "G0 fe_$e: $(grep 'read R2\|identity\|gates' ~/jepa_data/logs/g0_fe_$e.log | tr '\n' ' ')" || say "G0 fe_$e FAILED"
done
say "E025 FE DONE"
