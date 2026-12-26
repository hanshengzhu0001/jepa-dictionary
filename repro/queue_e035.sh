#!/bin/bash
# E035 (2026-12-25), development only: goals compared number by number according to trust. Table controls, V -> D, 100 new development tasks.
say(){ echo "[$(date '+%a %H:%M')] $*"; }
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm NS=128 NI=5 NK=16 HZ=8 RE=8 BUD=80; O=~/jepa_data/robot; F=~/jepa_data/fe; LG=~/jepa_data/logs; X=$O/xl_dev5_V_to_D
while pgrep -f "^bash queue_e029c.s[h]" > /dev/null; do sleep 5; done
set -e; trap 'say "E035 FAILED"' ERR
[ -f $O/dev5a.npz ] || $PY many_robot.py tasks $O/dev5a.npz 350000 145; [ -f $O/dev5.npz ] || MIND=70 MAXD=110 CLR=78 $PY many_robot.py moved $O/dev5a.npz $O/dev5.npz; export NT=100
$PY many_trust.py vjepa21 dinov3 $O/trust_V_to_D
for m in vjepa21 dinov3; do $PY many_msgs.py enc $O/dev5.npz $F/${m}_c256 $O/enc_dev5_$m.npz; done; $PY many_msgs.py xl $O/enc_dev5_vjepa21.npz $F/vjepa21_c256 $F/dinov3_c256 $X mlp; $PY -c "import numpy as np; np.save('$O/imgplan_dev5_dinov3.npy', np.load('$O/enc_dev5_dinov3.npz')['imag'][:,0])"
GW=msg_trust=$O/trust_V_to_D_msg.npy,plan_trust=$O/trust_V_to_D_rival.npy $PY -u many_robot.py run $O/dev5.npz $F/dinov3_c256 $O/dev5_dinov3.json msg=$X/imag1_mlp.npy,msg_trust=$X/imag1_mlp.npy,image_plan=$O/imgplan_dev5_dinov3.npy,plan_trust=$O/imgplan_dev5_dinov3.npy
say "E035 DONE"
