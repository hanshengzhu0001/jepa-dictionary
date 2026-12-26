#!/bin/bash
# E029, V -> D after the tighter command limit (2026-12-25 13:00): waits for D's dev check and the simulator planner, then the same step as in queue_e029.sh.
say(){ echo "[$(date '+%a %H:%M')] $*"; }
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm NS=128 NI=5 NK=16 HZ=8 RE=8 BUD=80 CTRL=arm; O=~/jepa_data/robot; F=~/jepa_data/fe; LG=~/jepa_data/logs; R=~/jepa_data/results/e025
export NT=100
while pgrep -f "many_robot.py (run|oracle)" > /dev/null; do sleep 5; done
$PY -c "import json,sys,numpy as np; x=(np.array(json.load(open('$O/oracle_test4_arm.json'))['best'])<20).mean(); print('simulator planner %.0f'%(100*x)); sys.exit(0 if x>=.7 else 1)" || { say "SIMULATOR PLANNER BELOW 70 OR FAILED"; exit 1; }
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
one vjepa21 dinov3 V_to_D; say "E029C DONE"
