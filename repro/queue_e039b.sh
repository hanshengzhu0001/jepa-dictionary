#!/bin/bash
# E039 follow-up (2026-12-26): is it the forecast or the translation? Then the paused 3D training goes on.
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm MW_SLIP=1 NS=128 NI=5 NK=16 HZ=8 RE=8 BUD=80 MIND=70 MAXD=110 CLR=78; unset CTRL; O=~/jepa_data/robot; F=~/jepa_data/fe; LG=~/jepa_data/logs
while pgrep -f "^bash queue_e039.s[h]" > /dev/null; do sleep 10; done
$PY -u many_robot.py run $O/glide2.npz $F/dinov3_c256 $O/glide2_vjepa21_to_dinov3.json real=$O/xl_glide2_vjepa21/real1_attn.npy,own > $LG/e039b.log.run 2>&1 || echo "robot FAILED"
$PY glide_robot.py score $O/glide2_vjepa21_to_dinov3.json; echo "E039B DONE"; P=$(pgrep -f "fe_train.py $HOME/jepa_data/fe/dinov3_3[d]"); [ -n "$P" ] && kill -CONT $P; echo "3D training goes on: $P"
