#!/bin/bash
# E030 translation on real footage, both directions, only if both models pass the own-skill gate
say(){ echo "[$(date '+%a %H:%M')] $*"; }
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm; F=~/jepa_data/fe; LG=~/jepa_data/logs; R=~/jepa_data/results/e030
while ! grep -q "E030 GATES DONE" $LG/e030.log; do pgrep -f "^bash queue_e030.s[h]" > /dev/null || { say "gate queue ended early"; exit 1; }; sleep 10; done
$PY -c "
import json,sys; g={e:json.load(open('$R/gate_%s.json'%e))['gates'] for e in ('dinov3','vjepa21')}; print(g); sys.exit(0 if all(all(x.values()) for x in g.values()) else 1)" || { say "E030 GATE NOT PASSED: diagnose first, no translation"; exit 1; }
for q in "dinov3 vjepa21" "vjepa21 dinov3"; do set -- $q; X=$F/${2}_bridge/xl_from_$1
  $PY -u bridge_xl.py $F/${1}_bridge $F/${2}_bridge $X > $LG/bridge_xl_$1.log 2>&1 && $PY -u bridge_eval.py $F/${2}_bridge $R/${1}_to_${2}.json $X/mean.npy $X/linear.npy $X/whole.npy $X/mlp.npy $X/attn.npy $X/wrongpairs.npy > $LG/bridge_eval_$1.log 2>&1 || say "$q FAILED"
  grep -E "Facts|held-out" $LG/bridge_xl_$1.log $LG/bridge_eval_$1.log | cut -d: -f2- | cut -c1-260; say "E030 $1 to $2 DONE"; done; say "E030 XL DONE"
