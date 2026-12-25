#!/bin/bash
# Replaces the waiting queue_e028.sh: adds the second try of the different-camera V. After E027 (takes over from queue_e027.sh before its repeat seeds): image baseline across cameras; E028 step 1 (own goal); step 2 (messages, receiver's pusher elsewhere); then the repeat seeds.
say(){ echo "[$(date '+%a %H:%M')] $*"; }
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm NS=128 NI=5 NK=16; O=~/jepa_data/robot; F=~/jepa_data/fe; LG=~/jepa_data/logs; R=~/jepa_data/results/e025
[ -f $O/test.npz ] || $PY many_robot.py tasks $O/test.npz 300000 100
[ -f $O/oracle_test.json ] || NW=4 $PY many_robot.py oracle $O/test.npz $O/oracle_test.json; say "oracle done"
while ! grep -q "E027 DONE" $LG/e027.log; do kill -0 $1 2>/dev/null || { say "E027 queue ended early"; break; }; sleep 5; done
C=$(pgrep -P $1); kill $1 2>/dev/null; [ -n "$C" ] && kill $C 2>/dev/null; sleep 5
# --- different-camera V, second try: twice the training scenes (D1 0-3999 + D2 0-3999), same camera, encoder, PCA, steps, gates
T=$F/vjepa21_c256_tilt; T2=$F/vjepa21_c256_tilt2; X=$F/vjepa21_c256_tiltD2; CL=$LG/e027b.log; L=$LG/fe256_vjepa21_tilt2.log; mkdir -p $X; export E025_FE=1 E025_DS=e025v3
say "more scenes for the different-camera V: start" >> $CL
( set -e; ln -sf $T/pca.npz $X/pca.npz; ln -sf $T/test.npy $X/test.npy; FE_CAM=tilt E025_TRAIN=D2 $PY -u fe_encode.py vjepa21 $X 4000 256 > $L 2>&1; $PY fe_merge.py $T $X $T2 >> $L 2>&1; $PY -u fe_train.py $T2 20000 5001 >> $L 2>&1
  say "trained: $(grep '^step' $L | tail -1)"; FE_CAM=tilt $PY e025_g0v2.py $T2 pred.pt $R/g0v2_fe256_vjepa21_tilt2.json > $LG/g0v2_fe256_vjepa21_tilt2.log 2>&1; FE_CAM=tilt $PY e025_finepos.py $T2 pred.pt $R/fine_fe256_vjepa21_tilt2.json > $LG/fine_fe256_vjepa21_tilt2.log 2>&1
  grep -hE "G0a|G0b|gates|NOW|FORECAST" $LG/g0v2_fe256_vjepa21_tilt2.log $LG/fine_fe256_vjepa21_tilt2.log ) >> $CL 2>&1
if $PY -c "
import json,sys
a=json.load(open('$R/g0v2_fe256_vjepa21_tilt2.json'))['gates']; b=json.load(open('$R/fine_fe256_vjepa21_tilt2.json'))['gates']
sys.exit(0 if len(a)==4 and len(b)==3 and all(a.values()) and all(b.values()) else 1)" 2>/dev/null; then
  xl(){ local C=""; [ $5 = tilt ] && C=tilt   # sender receiver tag sender_cam receiver_cam
    $PY -u fe_translate2.py $F/$1 $F/$2 $3 $4 $5 > $LG/e027_$3.log 2>&1 && FE_CAM=$C FE_DIR=$F/$2 MSG_DIR=$F/$2/xl_$3 $PY -u fe_msg.py eval >> $LG/e027_$3.log 2>&1 && { say "XL $3 done"; $PY fe_score.py $F/$2/xl_$3; } || say "XL $3 FAILED"; }
  xl dinov3_c256 vjepa21_c256_tilt2 D_to_Vtilt top tilt >> $CL 2>&1; xl vjepa21_c256_tilt2 dinov3_c256 Vtilt_to_D tilt top >> $CL 2>&1; say "CAMERA PASSED THE GATES; translation finished" >> $CL
else say "CAMERA DID NOT PASS (or crashed): translation skipped" >> $CL; fi
unset E025_FE E025_DS
if [ -f $F/vjepa21_c256_tilt2/xl_D_to_Vtilt/eval.json ] || [ -f $F/dinov3_c256/xl_Vtilt_to_D/eval.json ]; then   # the sender's full-quality picture, encoded by the RECEIVER, then the same learned translators
  see(){ # receiver out sender_cam receiver_cam tag
    local C="" SC=""; [ $4 = tilt ] && C=tilt; [ $3 = tilt ] && SC=tilt; local e=${1%%_*} L=$LG/e027_$5.log
    FE_CAM=$SC $PY fe_see.py $F/$1 $F/$2 > $L 2>&1 && FE_CAM=$SC $PY fe_pool.py $e $F/$2 >> $L 2>&1 && $PY -u fe_translate2.py $F/$2 $F/$1 $5 $3 $4 >> $L 2>&1 && FE_CAM=$C FE_DIR=$F/$1 MSG_DIR=$F/$1/xl_$5 $PY -u fe_msg.py eval >> $L 2>&1 && { say "XL $5 done"; $PY fe_score.py $F/$1/xl_$5; } || say "XL $5 FAILED"; }
  see dinov3_c256 dinov3_c256_seetilt tilt top img_tilt_to_D; see vjepa21_c256_tilt2 vjepa21_c256_tilt2_seetop top tilt img_top_to_Vtilt
else say "no different-camera translation to compare with: image baseline skipped"; fi
say "robot step 1 starts"
run(){ $PY -u many_robot.py run $O/$1.npz $F/$2 $O/$1_$2.json $3 > $LG/e028_$1_$2.log 2>&1 || say "ROBOT $1 $2 FAILED"; grep "goal 1:" $LG/e028_$1_$2.log | sed "s/^/$1 $2 /"; }
for m in dinov3_c256 vjepa21_c256; do run dev $m own; done
for m in dinov3_c256 vjepa21_c256; do
  if $PY -c "import json,sys,numpy as np; sys.exit(0 if (np.array(json.load(open('$O/dev_$m.json'))['own']['best'])<20).mean()>=.3 else 1)"; then run test $m replay,random,own,none,wrong; else say "$m reaches its own goal in < 30% of the dev tasks: test tasks not run, diagnose first"; fi
done; say "E028 STEP1 DONE"
ready(){ $PY -c "
import json,sys,numpy as np
r=json.load(open('$O/test_$1.json')); f=lambda c,k='best': 100*(np.array(r[c][k])<20).mean()
sys.exit(0 if f('own')>=60 and f('own')-f('none')>=40 and f('wrong','best_goal2')>f('wrong') and f('wrong')<=20 else 1)" 2>/dev/null; }
export BUD=75 NT=100; [ -f $O/oracle_test2.json ] || $PY many_robot.py oracle $O/test2.npz $O/oracle_test2.json
for m in dinov3_c256 vjepa21_c256; do $PY many_msgs.py enc $O/test2.npz $F/$m $O/enc_test2_$m.npz > $LG/e028_enc_$m.log 2>&1 || say "enc $m FAILED"; grep imagined $LG/e028_enc_$m.log; $PY -c "import numpy as np; np.save('$O/imgplan_$m.npy', np.load('$O/enc_test2_$m.npz')['imag'][:,0])"; done
step2(){ X=$O/xl_test2_$3; ready $2 || { say "$2 not ready by the step 1 rule: messages to it SKIPPED"; return; }
  $PY many_msgs.py xl $O/enc_test2_$1.npz $F/$1 $F/$2 $X > $LG/e028_xl_$3.log 2>&1 || { say "messages $3 FAILED"; return; }
  run test2 $2 own,none,replay,image_plan=$O/imgplan_$2.npy,imag_mlp=$X/imag1_mlp.npy,real_mlp=$X/real1_mlp.npy,imag2_mlp=$X/imag2_mlp.npy,imag_linear=$X/imag1_linear.npy; }
step2 vjepa21_c256 dinov3_c256 V_to_D; step2 dinov3_c256 vjepa21_c256 D_to_V; unset BUD NT; say "E028 STEP2 DONE"
export E025_FE=1 E025_DS=e025v3
gate(){ $PY e025_g0v2.py $1 $2 $R/g0v2_$3.json > $LG/g0v2_$3.log 2>&1 && say "G0v2 $3: $(grep -E 'G0a|G0b|gates' $LG/g0v2_$3.log | tr '\n' ' ')" || say "G0v2 $3 FAILED"; }
fine(){ $PY e025_finepos.py $1 $2 $R/fine_$3.json > $LG/fine_$3.log 2>&1 && say "FINE $3: $(grep -E 'NOW|FORECAST|gates' $LG/fine_$3.log | tr '\n' ' ')" || say "FINE $3 FAILED"; }
for s in 5002 5003; do for e in dinov3 vjepa21; do
  $PY -u fe_train.py $F/${e}_c256 20000 $s pred_s$s.pt > $LG/fe256_${e}_s$s.log 2>&1 && { gate $F/${e}_c256 pred_s$s.pt fe256_${e}_s$s; fine $F/${e}_c256 pred_s$s.pt fe256_${e}_s$s; } || say "$e seed $s FAILED"
done; done; say "E025 SEEDS DONE"
