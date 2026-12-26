#!/bin/bash
# E031 (2026-12-26): 3D table with a wall, two robots on opposite sides. Order since 02:30: encode both, do they find the pieces they see, pieces hidden from the receiver (needs no predictor); then 2-step training and forecast skill. Rules: docs/decision-log.md 2026-12-25 23:55, 2026-12-26 00:05.
say(){ echo "[$(date '+%a %H:%M')] $*"; }
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm; F=~/jepa_data/fe; LG=~/jepa_data/logs; R=~/jepa_data/results/e031; mkdir -p $R
for e in dinov3 vjepa21; do
  grep -q "noise" $LG/e031_known_$e.log 2>/dev/null || $PY -u fe3d.py known $e 2>&1 | tee $LG/e031_known_$e.log | grep KNOWN || { say "known answers $e FAILED"; exit 1; }
  [ -f $F/${e}_3d/d1.npy ] || $PY -u fe3d.py enc $e > $LG/e031_enc_$e.log 2>&1 || { say "encode $e FAILED"; exit 1; }; say "$e encoded"
  [ -f $R/see_$e.json ] || $PY -u fe3d.py see $e $R/see_$e.json > $LG/e031_see_$e.log 2>&1 || { say "see $e FAILED"; exit 1; }; grep SEE3D $LG/e031_see_$e.log; done
if $PY -c "import json,sys; sys.exit(0 if all(json.load(open('$R/see_%s.json'%e))['gates']['now'] for e in ('dinov3','vjepa21')) else 1)"; then
  for q in "vjepa21 dinov3" "dinov3 vjepa21"; do set -- $q; $PY -u fe3d.py msg $1 $2 $R/msg_$1_to_$2.json > $LG/e031_msg_$1.log 2>&1 || say "msg $1 FAILED"; grep MSG3D $LG/e031_msg_$1.log; done
else say "E031: a model does not find the pieces it sees; no message test"; fi; say "E031 HIDDEN DONE"
for e in dinov3 vjepa21; do [ -f $F/${e}_3d/pred.pt ] || ROLL=2 $PY -u fe_train.py $F/${e}_3d 20000 5001 > $LG/e031_train_$e.log 2>&1 || { say "train $e FAILED"; exit 1; }; say "$e trained: $(grep ^step $LG/e031_train_$e.log | tail -1)"
  $PY -u fe3d.py skill $e $R/skill_$e.json > $LG/e031_skill_$e.log 2>&1 || { say "skill $e FAILED"; exit 1; }; grep SKILL3D $LG/e031_skill_$e.log; done; say "E031 DONE"
