#!/bin/bash
# E034 (2026-12-25): 1,024-byte messages and pictures, both trained for the forecast. Continues from the trained networks of 12-24 (2,500 steps each); one at a time, two seeds each. $1 = a job to wake up at the end.
say(){ echo "[$(date '+%a %H:%M')] $*"; }
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm E025_DS=e025v3; F=~/jepa_data/fe/dinov3_c256; LG=~/jepa_data/logs; M=$F/msg2; mkdir -p $M; WAKE=$1; trap 'kill -CONT $WAKE' EXIT
for s in 0 1; do for w in "comp 32" "fix 1024"; do set -- $w; $PY -u fe_msg2.py $1 $2 $s > $LG/e034_$1_s$s.log 2>&1 || { say "training FAILED $w seed $s"; exit 1; }; say "$(grep -h 'step 1 ' $LG/e034_$1_s$s.log) -> $(grep -h 'step 2500' $LG/e034_$1_s$s.log)"; done; done
for n in learned_1024B learned_1024B_s1 webpfix_1024B; do ln -sf $F/msg/$n.npy $M/$n.npy; done
MSG_DIR=$M $PY -u fe_msg.py eval > $LG/e034_eval.log 2>&1 || { say "eval FAILED"; exit 1; }; grep -E "learned|webpfix|full_latent" $LG/e034_eval.log; say "E034 DONE"
