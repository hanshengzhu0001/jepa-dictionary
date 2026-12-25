#!/bin/bash
# E028 final robot tests (2026-12-25) with the planner setting chosen on dev tasks: whole 5-block plan before replanning, 128 samples. Then the repeat seeds.
say(){ echo "[$(date '+%a %H:%M')] $*"; }
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm NS=128 NI=5 NK=16; O=~/jepa_data/robot; F=~/jepa_data/fe; LG=~/jepa_data/logs; R=~/jepa_data/results/e025
export RE=5
run(){ $PY -u many_robot.py run $O/$1.npz $F/$2 $O/re5_$1_$2.json $3 > $LG/e028_re5_$1_$2.log 2>&1 || say "ROBOT $1 $2 FAILED"; grep "goal 1:" $LG/e028_re5_$1_$2.log | sed "s/^/$1 $2 /"; }
say "robot step 1, final setting"
for m in dinov3_c256 vjepa21_c256; do run test $m replay,random,own,none,wrong; done; say "E028 STEP1 DONE"
ready(){ $PY -c "
import json,sys,numpy as np
r=json.load(open('$O/re5_test_$1.json')); f=lambda c,k='best': 100*(np.array(r[c][k])<20).mean()
sys.exit(0 if f('own')>=60 and f('own')-f('none')>=40 and f('wrong','best_goal2')>f('wrong') and f('wrong')<=20 else 1)" 2>/dev/null; }
export BUD=75 NT=100 
for m in dinov3_c256 vjepa21_c256; do $PY many_msgs.py enc $O/test2.npz $F/$m $O/enc_test2_$m.npz > $LG/e028_enc_$m.log 2>&1 || say "enc $m FAILED"; grep imagined $LG/e028_enc_$m.log; $PY -c "import numpy as np; np.save('$O/imgplan_$m.npy', np.load('$O/enc_test2_$m.npz')['imag'][:,0])"; done
step2(){ X=$O/xl_test2_$3; ready $2 || { say "$2 not ready by the step 1 rule: messages to it SKIPPED"; return; }
  $PY many_msgs.py xl $O/enc_test2_$1.npz $F/$1 $F/$2 $X > $LG/e028_xl_$3.log 2>&1 || { say "messages $3 FAILED"; return; }
  run test2 $2 own,none,replay,image_plan=$O/imgplan_$2.npy,imag_mlp=$X/imag1_mlp.npy,real_mlp=$X/real1_mlp.npy,imag2_mlp=$X/imag2_mlp.npy,imag_linear=$X/imag1_linear.npy; }
step2 vjepa21_c256 dinov3_c256 V_to_D; step2 dinov3_c256 vjepa21_c256 D_to_V; unset BUD NT RE; say "E028 STEP2 DONE"
export E025_FE=1 E025_DS=e025v3
gate(){ $PY e025_g0v2.py $1 $2 $R/g0v2_$3.json > $LG/g0v2_$3.log 2>&1 && say "G0v2 $3: $(grep -E 'G0a|G0b|gates' $LG/g0v2_$3.log | tr '\n' ' ')" || say "G0v2 $3 FAILED"; }
fine(){ $PY e025_finepos.py $1 $2 $R/fine_$3.json > $LG/fine_$3.log 2>&1 && say "FINE $3: $(grep -E 'NOW|FORECAST|gates' $LG/fine_$3.log | tr '\n' ' ')" || say "FINE $3 FAILED"; }
for s in 5002 5003; do for e in dinov3 vjepa21; do
  $PY -u fe_train.py $F/${e}_c256 20000 $s pred_s$s.pt > $LG/fe256_${e}_s$s.log 2>&1 && { gate $F/${e}_c256 pred_s$s.pt fe256_${e}_s$s; fine $F/${e}_c256 pred_s$s.pt fe256_${e}_s$s; } || say "$e seed $s FAILED"
done; done; say "E025 SEEDS DONE"
