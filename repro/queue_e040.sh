#!/bin/bash
# E040 (2026-12-26): forecasts as messages (rules 06:25), then the E039 follow-up (translated real future as goal), then the paused 3D training goes on.
say(){ echo "[$(date '+%a %H:%M')] $*"; }
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm MW_SLIP=1 NS=128 NI=5 NK=16 HZ=8 RE=8 BUD=80 MIND=70 MAXD=110 CLR=78; unset CTRL; O=~/jepa_data/robot; F=~/jepa_data/fe; LG=~/jepa_data/logs
while pgrep -f "^bash queue_e039.s[h]" > /dev/null; do sleep 5; done
$PY -u glide_advise.py $O/glide2.npz vjepa21 dinov3 $O/advise_vjepa21_to_dinov3.json advised,alone,unknowing > $LG/e040_vjepa21.log 2>&1 || say "advise FAILED"; grep ADVISE $LG/e040_vjepa21.log; $PY glide_robot.py advise $O/advise_vjepa21_to_dinov3.json; say "E040 DONE"
$PY -u many_robot.py run $O/glide2.npz $F/dinov3_c256 $O/glide2_vjepa21_to_dinov3.json real=$O/xl_glide2_vjepa21/real1_attn.npy,own > $LG/e039b_run.log 2>&1 || say "robot FAILED"
$PY glide_robot.py score $O/glide2_vjepa21_to_dinov3.json; say "E039B DONE"; P=$(pgrep -f "fe_train.py $HOME/jepa_data/fe/dinov3_3[d]"); [ -n "$P" ] && kill -CONT $P; say "3D training goes on: $P"
