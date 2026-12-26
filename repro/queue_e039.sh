#!/bin/bash
# E039 (2026-12-26): attention dictionary for the robot's goal message, 300 new gliding tasks. Rules: docs/decision-log.md 04:45.
say(){ echo "[$(date '+%a %H:%M')] $*"; }
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm MW_SLIP=1 NS=128 NI=5 NK=16 HZ=8 RE=8 BUD=80 MIND=70 MAXD=110 CLR=78; unset CTRL; O=~/jepa_data/robot; F=~/jepa_data/fe; LG=~/jepa_data/logs; T=$O/glide2.npz; M=""
for c in 0 1 2 3 4 5 6; do M="$M $O/glide2_m$c.npz"; [ -f $O/glide2_m$c.npz ] && continue; nice env NW=5 $PY many_robot.py tasks $O/glide2_a$c.npz $((374200 + 600 * c)) 600 > /dev/null && nice env NW=5 $PY many_robot.py moved $O/glide2_a$c.npz $O/glide2_m$c.npz || { say "tasks FAILED"; exit 1; }; done
[ -f $T ] || $PY glide_robot.py pick $T 300 $M || { say "pick FAILED"; exit 1; }
for q in "vjepa21 dinov3" "dinov3 vjepa21"; do set -- $q; S=$F/${1}_c256; V=$F/${2}_c256; X=$O/xl_glide2_$1; L=$LG/e039_$1.log
  ( set -e; $PY many_msgs.py enc $T ${S}_slip $O/enc_glide2_$1_slip.npz; $PY many_msgs.py enc $T $V $O/enc_glide2_$2.npz; $PY many_msgs.py xl $O/enc_glide2_$1_slip.npz $S $V $X mlp,attn; $PY -c "import numpy as np; np.save('$O/imgplan_glide2_$2.npy', np.load('$O/enc_glide2_$2.npz')['imag'][:,0])" ) > $L 2>&1 || { say "$1 messages FAILED"; continue; }
  C=message=$X/imag1_attn.npy,image_plan=$O/imgplan_glide2_$2.npy; [ $1 = vjepa21 ] && C=$C,mlp=$X/imag1_mlp.npy
  $PY -u many_robot.py run $T $V $O/glide2_$1_to_$2.json $C >> $L 2>&1 || { say "$1 robot FAILED"; continue; }
  $PY glide_robot.py score $O/glide2_$1_to_$2.json; say "E039 $1 to $2 DONE"; done; say "E039 DONE"
