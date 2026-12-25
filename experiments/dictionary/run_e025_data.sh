#!/bin/bash
# E025 data on the Jetson CPU (no GPU). Resumable: finished files are skipped. Log: ~/jepa_data/logs/e025_data.log
export MW_VERSION=2; PY=~/venvs/jepa/bin/python; O=~/jepa_data/datasets/e025; mkdir -p $O; cd ~/projects/jepa/experiments/dictionary
for spec in "D1 main 8000 100000" "D2 main 8000 200000" "test_main main 600 300000" "test_heldout heldout 600 310000" "test_twins twins 600 320000"; do
  set -- $spec; [ -f $O/$1.h5 ] && { echo "$1 exists"; continue; }; date; $PY -u many_make.py $O/$1.h5 $2 $3 $4 10 || { echo "E025 DATA FAILED: $1"; exit 1; }
done; date; echo "E025 DATA DONE"
