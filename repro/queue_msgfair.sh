#!/bin/bash
# Fair image baseline for the small-message test, after E026: WebP latents of the training frames -> clean-up network; second compressor seed; score everything again.
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm E025_DS=e025v3; LG=~/jepa_data/logs; M=~/jepa_data/fe/dinov3_c256/msg
say(){ echo "[$(date '+%a %H:%M')] $*"; }
while ! grep -qE "E026 DONE|E026 not run" $LG/e026.log; do sleep 30; done
cp -n $M/eval.json $M/eval_first.json
for l in 512 1024; do say "webptrain $l"; $PY -u fe_msg.py webptrain $l > $LG/msgfair_webp$l.log 2>&1 || { say "webptrain $l FAILED"; exit 1; }; say "$(tail -1 $LG/msgfair_webp$l.log)"; done
P=()
for l in 512 1024; do $PY -u fe_msg.py fix $l > $LG/msgfair_fix$l.log 2>&1 & P+=($!); done
for p in ${P[@]}; do wait $p || { say "fix FAILED"; exit 1; }; done; say "clean-up networks trained"
P=()
for k in 16 32; do $PY -u fe_msg.py train $k 1 > $LG/msgfair_comp${k}_s1.log 2>&1 & P+=($!); done
for p in ${P[@]}; do wait $p || { say "compressor seed 1 FAILED"; exit 1; }; done; say "second compressor seed trained"
$PY -u fe_msg.py eval > $LG/msgfair_eval.log 2>&1 || { say "eval FAILED"; exit 1; }
say "MSGFAIR DONE"
