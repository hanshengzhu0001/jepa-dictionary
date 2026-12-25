#!/bin/bash
# Takes over from queue_e025_next.sh (stopped during the V-on-D2 encoding, which keeps running): V on D2 -> its translation; different-camera V -> its translation; then repeat seeds.
say(){ echo "[$(date '+%a %H:%M')] $*"; }
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm E025_FE=1 E025_DS=e025v3; R=~/jepa_data/results/e025; LG=~/jepa_data/logs; F=~/jepa_data/fe
gate(){ $PY e025_g0v2.py $1 $2 $R/g0v2_$3.json > $LG/g0v2_$3.log 2>&1 && say "G0v2 $3: $(grep -E 'G0a|G0b|gates' $LG/g0v2_$3.log | tr '\n' ' ')" || say "G0v2 $3 FAILED"; }
fine(){ $PY e025_finepos.py $1 $2 $R/fine_$3.json > $LG/fine_$3.log 2>&1 && say "FINE $3: $(grep -E 'NOW|FORECAST|gates' $LG/fine_$3.log | tr '\n' ' ')" || say "FINE $3 FAILED"; }
passed(){ $PY -c "
import json,sys
a=json.load(open('$R/g0v2_$1.json'))['gates']; b=json.load(open('$R/fine_$1.json'))['gates']
sys.exit(0 if len(a)==4 and len(b)==3 and all(a.values()) and all(b.values()) else 1)" 2>/dev/null; }
xl(){ # sender receiver tag sender_cam receiver_cam receiver_train_file
  local C=""; [ $5 = tilt ] && C=tilt
  $PY -u fe_translate2.py $F/$1 $F/$2 $3 $4 $5 > $LG/e027_$3.log 2>&1 && FE_CAM=$C E025_TRAIN=$6 FE_DIR=$F/$2 MSG_DIR=$F/$2/xl_$3 $PY -u fe_msg.py eval >> $LG/e027_$3.log 2>&1 && { say "XL $3 done"; $PY fe_score.py $F/$2/xl_$3; } || say "XL $3 FAILED"; }
while kill -0 $1 2>/dev/null; do sleep 20; done
O=$F/vjepa21_c256_D2; L=$LG/fe256_vjepa21_D2.log
if grep -q "FE ENCODE DONE" $L; then
  E025_TRAIN=D2 $PY -u fe_train.py $O 20000 5001 >> $L 2>&1 && { say "V on D2 trained: $(grep '^step' $L | tail -1)"; export E025_TRAIN=D2; gate $O pred.pt fe256_vjepa21_D2; fine $O pred.pt fe256_vjepa21_D2; unset E025_TRAIN; } || say "V on D2 training FAILED"
else say "V on D2 encoding FAILED"; fi
for p in "dinov3 dinov3_c256" "vjepa21 vjepa21_c256" "vjepa21 vjepa21_c256_D2"; do set -- $p; [ -f $F/$2/pca.npz ] && { $PY fe_pool.py $1 $F/$2 > $LG/pool_$2.log 2>&1 || say "pool $2 FAILED"; }; done; say "pools done"
if passed fe256_vjepa21_D2; then xl dinov3_c256 vjepa21_c256_D2 D_to_V2 top top D2; xl vjepa21_c256_D2 dinov3_c256 V2_to_D top top D1; else say "V on D2 did not pass: its translation SKIPPED"; fi
T=$F/vjepa21_c256_tilt; L=$LG/fe256_vjepa21_tilt.log; export FE_CAM=tilt; say "different-camera V starts"
$PY -u fe_encode.py vjepa21 $T 4000 256 > $L 2>&1 && $PY -u fe_train.py $T 20000 5001 >> $L 2>&1 && { say "different-camera V trained: $(grep '^step' $L | tail -1)"; gate $T pred.pt fe256_vjepa21_tilt; fine $T pred.pt fe256_vjepa21_tilt; $PY fe_pool.py vjepa21 $T > $LG/pool_tilt.log 2>&1 || say "pool tilt FAILED"; } || say "different-camera V FAILED"
unset FE_CAM
if passed fe256_vjepa21_tilt; then xl dinov3_c256 vjepa21_c256_tilt D_to_Vtilt top tilt D1; xl vjepa21_c256_tilt dinov3_c256 Vtilt_to_D tilt top D1; else say "different-camera V did not pass: its translation SKIPPED"; fi
xl dinov3_c256 vjepa21_c256 D_to_V_pool top top D1; xl vjepa21_c256 dinov3_c256 V_to_D_pool top top D1   # same pool, same data, same camera: the reference
say "E027 DONE"
for s in 5002 5003; do for e in dinov3 vjepa21; do
  $PY -u fe_train.py $F/${e}_c256 20000 $s pred_s$s.pt > $LG/fe256_${e}_s$s.log 2>&1 && { gate $F/${e}_c256 pred_s$s.pt fe256_${e}_s$s; fine $F/${e}_c256 pred_s$s.pt fe256_${e}_s$s; } || say "$e seed $s FAILED"
done; done; say "E025 SEEDS DONE"
