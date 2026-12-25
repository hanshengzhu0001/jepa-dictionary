#!/bin/bash
# After V on D1 (queue_e025_fe256.sh): V on D2 ONLY if V on D1 passes all G0 v2 gates; fine position for each model; then repeat predictor seeds 5002, 5003.
say(){ echo "[$(date '+%a %H:%M')] $*"; }
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm E025_FE=1 E025_DS=e025v3; R=~/jepa_data/results/e025; LG=~/jepa_data/logs; F=~/jepa_data/fe
while ! grep -q "E025 FE256 DONE" $LG/e025_fe256.log; do sleep 60; done
passed(){ $PY -c "import json,sys; g=json.load(open('$1'))['gates']; sys.exit(0 if len(g)==4 and all(g.values()) else 1)" 2>/dev/null; }
gate(){ $PY e025_g0v2.py $1 $2 $R/g0v2_$3.json > $LG/g0v2_$3.log 2>&1 && say "G0v2 $3: $(grep -E 'G0a|G0b|gates' $LG/g0v2_$3.log | tr '\n' ' ')" || say "G0v2 $3 FAILED"; }
fine(){ $PY e025_finepos.py $1 $2 $R/fine_$3.json > $LG/fine_$3.log 2>&1 && say "FINE $3: $(grep -E 'NOW|FORECAST|gates' $LG/fine_$3.log | tr '\n' ' ')" || say "FINE $3 FAILED"; }
SEEDS="dinov3"
if passed $R/g0v2_fe256_vjepa21.json; then
  SEEDS="dinov3 vjepa21"; fine $F/vjepa21_c256 pred.pt fe256_vjepa21
  O=$F/vjepa21_c256_D2; mkdir -p $O; export E025_TRAIN=D2; say "V on D2 starts"
  $PY -u fe_encode.py vjepa21 $O 4000 256 > $LG/fe256_vjepa21_D2.log 2>&1 && $PY -u fe_train.py $O 20000 5001 >> $LG/fe256_vjepa21_D2.log 2>&1 && { say "V on D2 trained: $(grep '^step' $LG/fe256_vjepa21_D2.log | tail -1)"; gate $O pred.pt fe256_vjepa21_D2; fine $O pred.pt fe256_vjepa21_D2; } || say "V on D2 FAILED"
  unset E025_TRAIN
else say "V on D1 did not pass all gates: V on D2 SKIPPED, V seeds skipped"; fi
for s in 5002 5003; do for e in $SEEDS; do
  $PY -u fe_train.py $F/${e}_c256 20000 $s pred_s$s.pt > $LG/fe256_${e}_s$s.log 2>&1 && { gate $F/${e}_c256 pred_s$s.pt fe256_${e}_s$s; fine $F/${e}_c256 pred_s$s.pt fe256_${e}_s$s; } || say "$e seed $s FAILED"
done; done
say "E025 NEXT DONE"
