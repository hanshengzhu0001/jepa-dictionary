#!/bin/bash
# E030 second attempt (2026-12-25): twice the real footage per model (bridge_more.py), same recipe, 3 NEW test files, same bars. Rules: docs/decision-log.md 19:00.
say(){ echo "[$(date '+%a %H:%M')] $*"; }
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm BR2=1; F=~/jepa_data/fe; LG=~/jepa_data/logs; R=~/jepa_data/results/e030
grep -q "FRAMES2 DONE" $LG/bridge_frames2.log || { say "new test pictures missing FAILED"; exit 1; }
while ! grep -q "E030 GATES DONE" $LG/e030.log; do pgrep -f "^bash queue_e030.s[h]" > /dev/null || { say "first queue ended early FAILED"; exit 1; }; sleep 10; done
for e in dinov3 vjepa21; do D=$F/${e}_bridge2
  [ -f $D/d1.npy ] || $PY -u bridge_encode.py $e > $LG/bridge2_enc_$e.log 2>&1 || { say "encode $e FAILED"; exit 1; }; say "$(tail -1 $LG/bridge2_enc_$e.log)"
  [ -f $D/pred.pt ] || $PY -u fe_train.py $D ${STEPS:-16000} 5001 > $LG/bridge2_train_$e.log 2>&1 || { say "train $e FAILED"; exit 1; }; say "$e trained: $(grep ^step $LG/bridge2_train_$e.log | tail -1)"
  $PY -u bridge_eval.py $D $R/gate2_$e.json > $LG/bridge2_gate_$e.log 2>&1 || say "gate $e FAILED"; grep OWN $LG/bridge2_gate_$e.log; done; say "E030C GATES DONE"
