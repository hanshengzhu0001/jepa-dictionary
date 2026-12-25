#!/bin/bash
# Re-score earlier models with the G0 v2 readers (2026-12-24)
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm E025_DS=e025v3; K=~/jepa_data/checkpoints; R=~/jepa_data/results/e025
last(){ ls -v $1/weights_epoch_*.pt | tail -1 | xargs basename; }
one(){ n=$1; shift; env "$@" > ~/jepa_data/logs/g0v2_$n.log 2>&1 && echo "[$(date '+%a %H:%M')] $n $(grep -E 'G0a|G0b|G0c|gates' ~/jepa_data/logs/g0v2_$n.log)" || echo "$n FAILED"; }
one knowngrid E025_KNOWN=grid $PY e025_g0v2.py none none $R/g0v2_known_grid.json
one D64 E025_FE=1 $PY e025_g0v2.py ~/jepa_data/fe/dinov3 pred.pt $R/g0v2_fe64_dinov3.json
B=$K/lewm_e025v3_pilot_sg64_w1; one B $PY e025_g0v2.py $B $(last $B) $R/g0v2_B.json
W=$K/golewm_pilot-e025v3; one J E025_GOLEWM=1 $PY e025_g0v2.py $W $(last $W) $R/g0v2_J.json
echo "RESCORE DONE"
