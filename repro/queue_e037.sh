#!/bin/bash
# E037 (2026-12-25): experience of a gliding world sent to a robot that has never been there. Runs after E032, only in directions where E032 is positive.
say(){ echo "[$(date '+%a %H:%M')] $*"; }
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm MW_SLIP=1 NS=128 NI=5 NK=16 HZ=8 RE=8 BUD=80 MIND=70 MAXD=110 CLR=78; unset CTRL; O=~/jepa_data/robot; F=~/jepa_data/fe; LG=~/jepa_data/logs; R=~/jepa_data/results/e032; T=$O/glide.npz
if [ ! -f $T ]; then for c in 0 1 2 3 4 5 6; do [ -f $O/glide_m$c.npz ] && continue; nice env NW=5 $PY many_robot.py tasks $O/glide_a$c.npz $((370000 + 600 * c)) 600 && nice env NW=5 $PY many_robot.py moved $O/glide_a$c.npz $O/glide_m$c.npz || { say "tasks FAILED"; exit 1; }; done
  $PY glide_robot.py pick $T 300 $O/glide_m0.npz $O/glide_m1.npz $O/glide_m2.npz $O/glide_m3.npz $O/glide_m4.npz $O/glide_m5.npz $O/glide_m6.npz || { say "pick FAILED"; exit 1; }; fi
[ -f $O/oracle_glide.json ] || NT=100 NW=5 nice $PY many_robot.py oracle $T $O/oracle_glide.json
$PY -c "import json,sys,numpy as np; x=(np.array(json.load(open('$O/oracle_glide.json'))['best'])<20).mean(); print('simulator planner %.0f'%(100*x)); sys.exit(0 if x>=.7 else 1)" || { say "SIMULATOR PLANNER BELOW 70: INVALID, STOP"; exit 1; }; say "E037 TASKS DONE"
while ! grep -qE "E032 DONE|FAILED" $LG/e032.log; do sleep 10; done
for q in "vjepa21 dinov3" "dinov3 vjepa21"; do set -- $q; S=$F/${1}_c256; V=$F/${2}_c256; X=$O/xl_glide_$1; L=$LG/e037_$1.log
  $PY glide_robot.py gate $R/${1}_to_${2}.json || { say "$1 to $2: E032 not positive, no robot test"; continue; }
  ( set -e; $PY many_msgs.py enc $T ${S}_slip $O/enc_glide_$1_slip.npz; $PY many_msgs.py enc $T $S $O/enc_glide_$1.npz; $PY many_msgs.py enc $T $V $O/enc_glide_$2.npz
    $PY many_msgs.py xl $O/enc_glide_$1_slip.npz $S $V ${X}_slip mlp; $PY many_msgs.py xl $O/enc_glide_$1.npz $S $V $X mlp; $PY -c "import numpy as np; np.save('$O/imgplan_glide_$2.npy', np.load('$O/enc_glide_$2.npz')['imag'][:,0])" ) > $L 2>&1 || { say "$1 messages FAILED"; continue; }; grep "imagined vs" $L | sed 's/^.*fe\///'
  J=$O/glide_$1_to_$2.json; NT=100 $PY -u many_robot.py run $T $V ${J%.json}_none.json none >> $L 2>&1 || { say "$1 none FAILED"; continue; }
  $PY -u many_robot.py run $T $V $J message=${X}_slip/imag1_mlp.npy,image_plan=$O/imgplan_glide_$2.npy,own,unknowing=$X/imag1_mlp.npy,replay >> $L 2>&1 || { say "$1 robot FAILED"; continue; }
  $PY glide_robot.py score $J ${J%.json}_none.json; say "E037 $1 to $2 DONE"; done; say "E037 DONE"
