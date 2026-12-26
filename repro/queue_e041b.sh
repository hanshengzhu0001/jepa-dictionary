#!/bin/bash
# E041 hard rival: the forecast drawn as a picture (<= 512 bytes, more than the message uses). Rules: docs/decision-log.md 2026-12-26 08:05.
say(){ echo "[$(date '+%a %H:%M')] $*"; }
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm MW_VERSION=3; G=~/jepa_data/fe/e041; LG=~/jepa_data/logs; R=~/jepa_data/results/e041
for q in "vjepa21 dinov3" "dinov3 vjepa21"; do set -- $q; T=${1}_to_${2}
  $PY -u draw_make.py $1 $2 512 $R/draw_$T > $LG/e041b_$1.log 2>&1 || { say "draw $T FAILED"; continue; }; grep -E "TEST" $LG/e041b_$1.log
  E025_FE=1 E025_DS=e041 $PY -u draw_score.py $G/${1}_c256 $G/${2}_c256 $R/$T.pt $R/draw_$T $R/draw_$T.json > $LG/e041b_score_$1.log 2>&1 || say "score $T FAILED"; grep ^DRAWN $LG/e041b_score_$1.log; done; say "E041B DONE"
