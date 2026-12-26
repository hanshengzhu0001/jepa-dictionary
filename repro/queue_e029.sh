#!/bin/bash
# E029 (2026-12-25): receiver with different controls (two-link arm, joint speeds). Rules: docs/decision-log.md 2026-12-25 08:35. Step 1: two predictors, gates, own goal on dev tasks. Step 2: messages against the picture rival that learns the sender's controls.
say(){ echo "[$(date '+%a %H:%M')] $*"; }
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm NS=128 NI=5 NK=16 HZ=8 RE=8 BUD=80 CTRL=arm; O=~/jepa_data/robot; F=~/jepa_data/fe; LG=~/jepa_data/logs; R=~/jepa_data/results/e025
[ -f $O/oracle_dev2mid_arm.json ] || NW=5 $PY many_robot.py oracle $O/dev2mid.npz $O/oracle_dev2mid_arm.json
[ -f $O/test4a.npz ] || $PY many_robot.py tasks $O/test4a.npz 340000 145; [ -f $O/test4.npz ] || MIND=70 MAXD=110 CLR=78 $PY many_robot.py moved $O/test4a.npz $O/test4.npz
export NT=100; [ -f $O/oracle_test4_arm.json ] || NW=5 $PY many_robot.py oracle $O/test4.npz $O/oracle_test4_arm.json; say "E029 TASKS DONE"
for e in dinov3 vjepa21; do A=$F/${e}_c256_arm; T=fe256_${e}_arm
  [ -f $A/pred.pt ] || $PY -u fe_train.py $A 20000 5001 > $LG/$T.log 2>&1 || { say "$e training FAILED"; continue; }
  say "$e trained: $(grep ^step $LG/$T.log | tail -1)"
  E025_FE=1 E025_DS=e025v3 $PY e025_g0v2.py $A pred.pt $R/g0v2_$T.json > $LG/g0v2_$T.log 2>&1 || say "G0 $e FAILED"; E025_FE=1 E025_DS=e025v3 $PY e025_finepos.py $A pred.pt $R/fine_$T.json > $LG/fine_$T.log 2>&1 || say "FINE $e FAILED"
  grep -hE "G0a|G0b|gates|NOW|FORECAST" $LG/g0v2_$T.log $LG/fine_$T.log | cut -c1-300
  $PY -u many_robot.py run $O/dev2mid.npz $A $O/arm_dev2mid_$e.json own,none > $LG/e029_dev_$e.log 2>&1 || say "DEV $e FAILED"; grep "goal 1:" $LG/e029_dev_$e.log | sed "s/^/dev $e /"
done; say "E029 STEP1 DONE"
ready(){ $PY -c "
import json,sys,numpy as np
r=json.load(open('$O/arm_dev2mid_$1.json')); f=lambda c: 100*(np.array(r[c]['best'])<20).mean(); g=[json.load(open('$R/%s_fe256_$1_arm.json'%k))['gates'] for k in ('g0v2','fine')]
print('ready check $1: own %.0f none %.0f gates %s'%(f('own'),f('none'),g)); sys.exit(0 if f('own')>=50 and all(all(x.values()) for x in g) else 1)"; }
for q in "vjepa21 dinov3 V_to_D" "dinov3 vjepa21 D_to_V"; do set -- $q; A=$F/${2}_c256_arm; B=$F/${2}_c256; X=$O/xl_test4_$3; L=$LG/e029_$3.log
  ready $2 || { say "$2 NOT READY: messages to it not run, diagnose first"; continue; }
  ( set -e; [ -f $O/win_$2.npz ] || $PY many_rival.py windows $2 $O/win_$2.npz; $PY -u many_rival.py fit $O/win_$2.npz $A $B 3600 $O/rival_$2_3600.pt; $PY many_rival.py imagine $O/test4.npz $A $B $O/riv4_$2 learned=$O/rival_$2_3600.pt
    $PY many_msgs.py enc $O/test4.npz $F/${1}_c256 $O/enc_test4_$1.npz; $PY many_msgs.py xl $O/enc_test4_$1.npz $F/${1}_c256 $B $X mlp; $PY many_whole.py $O/enc_test4_$1.npz $F/${1}_c256 $B $X ) > $L 2>&1 || { say "$3 preparation FAILED"; continue; }
  grep -E "RIVAL|distance|held-out|imagined" $L
  $PY -u many_robot.py run $O/test4.npz $A $O/arm_test4_$2.json own,none,replay,imag_mlp=$X/imag1_mlp.npy,rival=$O/riv4_$2_learned.npy,plan_raw=$O/riv4_$2_raw.npy,plan_true=$O/riv4_$2_true.npy,imag2_mlp=$X/imag2_mlp.npy,imag_whole=$X/imag1_whole.npy > $LG/e029_test_$2.log 2>&1 || say "ROBOT $3 FAILED"
  grep "goal 1:" $LG/e029_test_$2.log | sed "s/^/$3 /"; say "E029 $3 DONE"
done; say "E029 DONE"
