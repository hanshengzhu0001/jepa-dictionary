#!/bin/bash
# E038 (2026-12-26): how many gliding scenes of its own does the receiver need to equal the experienced sender's message?
say(){ echo "[$(date '+%a %H:%M')] $*"; }
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm MW_VERSION=3; F=~/jepa_data/fe; LG=~/jepa_data/logs; R=~/jepa_data/results/e032
for e in dinov3 vjepa21; do for n in 10 40 160 640; do $PY few_train.py $F/${e}_c256 $F/${e}_c256_slip $n 2>&1 | grep -E "FEW|Error"; done; done
export E025_FE=1 E025_DS=e032 FEW=10,40,160,640
for q in "vjepa21 dinov3" "dinov3 vjepa21"; do set -- $q; $PY -u many_know.py $F/${1}_c256 $F/${2}_c256 $R/few_${1}_to_${2}.json > $LG/e038_$1.log 2>&1 || say "$q FAILED"; grep -E "KNOW all|KNOW glid" $LG/e038_$1.log; done; say "E038 DONE"
