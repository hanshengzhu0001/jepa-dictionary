#!/bin/bash
# E029, continued (2026-12-25 12:35): same steps and rules as queue_e029.sh, rearranged: V trains and is checked while D (ready first) already receives messages.
say(){ echo "[$(date '+%a %H:%M')] $*"; }
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm NS=128 NI=5 NK=16 HZ=8 RE=8 BUD=80 CTRL=arm; O=~/jepa_data/robot; F=~/jepa_data/fe; LG=~/jepa_data/logs; R=~/jepa_data/results/e025
[ -f $O/oracle_dev2mid_arm.json ] || NW=5 $PY many_robot.py oracle $O/dev2mid.npz $O/oracle_dev2mid_arm.json
export NT=100
check(){ local e=$1 A=$F/${1}_c256_arm T=fe256_${1}_arm; local P=()
  [ -f $R/g0v2_$T.json ] || { E025_FE=1 E025_DS=e025v3 $PY e025_g0v2.py $A pred.pt $R/g0v2_$T.json > $LG/g0v2_$T.log 2>&1 || say "G0 $e FAILED"; } & P+=($!)
  [ -f $R/fine_$T.json ] || pgrep -f "e025_finepos.py $A" > /dev/null || { E025_FE=1 E025_DS=e025v3 $PY e025_finepos.py $A pred.pt $R/fine_$T.json > $LG/fine_$T.log 2>&1 || say "FINE $e FAILED"; } & P+=($!)
  $PY -u many_robot.py run $O/dev2mid.npz $A $O/arm_dev2mid_$e.json own,none > $LG/e029_dev_$e.log 2>&1 || say "DEV $e FAILED"; grep "goal 1:" $LG/e029_dev_$e.log | sed "s/^/dev $e /"
  wait ${P[@]}; while pgrep -f "e025_finepos.py $A" > /dev/null; do sleep 3; done; grep -hE "G0a|G0b|G0c|gates|NOW|FORECAST" $LG/g0v2_$T.log $LG/fine_$T.log | cut -c1-300; }
ready(){ $PY -c "
import json,sys,numpy as np
r=json.load(open('$O/arm_dev2mid_$1.json')); f=lambda c: 100*(np.array(r[c]['best'])<20).mean(); g=[json.load(open('$R/%s_fe256_$1_arm.json'%k))['gates'] for k in ('g0v2','fine')]
print('ready check $1: own %.0f none %.0f gates %s'%(f('own'),f('none'),g)); sys.exit(0 if f('own')>=50 and all(all(x.values()) for x in g) else 1)"; }
one(){ A=$F/${2}_c256_arm; B=$F/${2}_c256; X=$O/xl_test4_$3; L=$LG/e029_$3.log
  ready $2 || { say "$2 NOT READY: messages to it not run, diagnose first"; return; }
  ( set -e; [ -f $O/win_$2.npz ] || $PY many_rival.py windows $2 $O/win_$2.npz; $PY -u many_rival.py fit $O/win_$2.npz $A $B 3600 $O/rival_$2_3600.pt; $PY many_rival.py imagine $O/test4.npz $A $B $O/riv4_$2 learned=$O/rival_$2_3600.pt
    $PY many_msgs.py enc $O/test4.npz $F/${1}_c256 $O/enc_test4_$1.npz; $PY many_msgs.py xl $O/enc_test4_$1.npz $F/${1}_c256 $B $X mlp; $PY many_whole.py $O/enc_test4_$1.npz $F/${1}_c256 $B $X ) > $L 2>&1 || { say "$3 preparation FAILED"; return; }
  grep -E "RIVAL|distance|held-out|imagined" $L
  $PY -u many_robot.py run $O/test4.npz $A $O/arm_test4_$2.json own,none,replay,imag_mlp=$X/imag1_mlp.npy,rival=$O/riv4_$2_learned.npy,plan_raw=$O/riv4_$2_raw.npy,plan_true=$O/riv4_$2_true.npy,imag2_mlp=$X/imag2_mlp.npy,imag_whole=$X/imag1_whole.npy > $LG/e029_test_$2.log 2>&1 || say "ROBOT $3 FAILED"
  grep "goal 1:" $LG/e029_test_$2.log | sed "s/^/$3 /"; say "E029 $3 DONE"
}
( A=$F/vjepa21_c256_arm; T=fe256_vjepa21_arm; $PY -u fe_train.py $A 20000 5001 > $LG/$T.log 2>&1 || { say "vjepa21 training FAILED"; exit 1; }; say "vjepa21 trained: $(grep -a ^step $LG/$T.log | tail -1)"; echo "E029 STEP1 DONE"; check vjepa21 ) & VJ=$!
check dinov3; one vjepa21 dinov3 V_to_D
wait $VJ; one dinov3 vjepa21 D_to_V; say "E029 DONE"
