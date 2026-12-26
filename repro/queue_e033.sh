#!/bin/bash
# E033 change A, offline check (2026-12-25), then E032 (moved behind it)
say(){ echo "[$(date '+%a %H:%M')] $*"; }
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm MW_VERSION=3; LG=~/jepa_data/logs; R=~/jepa_data/results/e033; mkdir -p $R
for e in dinov3 vjepa21; do $PY -u many_imag.py enc $e > $LG/e033_enc_$e.log 2>&1 || { say "enc $e FAILED"; exit 1; }; done; say "windows encoded"
export E025_FE=1 E025_DS=e025v3
for q in "vjepa21 dinov3" "dinov3 vjepa21"; do set -- $q; $PY -u many_imag.py eval $1 $2 $R/${1}_to_$2.json > $LG/e033_$1.log 2>&1 || say "$q FAILED"; grep IMAGFIT $LG/e033_$1.log; done; say "E033 OFFLINE DONE"
