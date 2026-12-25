#!/bin/bash
# E025 diagnostic plain world v4 (same pieces and zones in every scene). D1 and test_main only. Log: ~/jepa_data/logs/e025v4_data.log
export MW_VERSION=4; PY=~/venvs/jepa/bin/python; O=~/jepa_data/datasets/e025v4; mkdir -p $O; cd ~/projects/jepa/experiments/dictionary
for spec in "D1 main 8000 100000" "test_main main 600 300000"; do
  set -- $spec; [ -f $O/$1.h5 ] && { echo "$1 exists"; continue; }; date; $PY -u many_make.py $O/$1.h5 $2 $3 $4 6 || { echo "E025V4 DATA FAILED: $1"; exit 1; }
done; date; echo "E025V4 DATA DONE"
