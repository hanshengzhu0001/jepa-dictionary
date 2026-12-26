#!/bin/bash
# E036 (2026-12-25): how many shared windows does pictures + plan need to learn new controls? V -> D, test4.
say(){ echo "[$(date '+%a %H:%M')] $*"; }
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm NS=128 NI=5 NK=16 HZ=8 RE=8 BUD=80 CTRL=arm NT=100; O=~/jepa_data/robot; F=~/jepa_data/fe; A=$F/dinov3_c256_arm; B=$F/dinov3_c256; Q=""; C=""
for n in 16 64 256; do [ -f $O/rival_dinov3_$n.pt ] || ITS=400 $PY -u many_rival.py fit $O/win_dinov3.npz $A $B $n $O/rival_dinov3_$n.pt 2>&1 | grep -E "RIVAL|Error"; Q="$Q n$n=$O/rival_dinov3_$n.pt"; C="$C,rival$n=$O/riv4s_dinov3_n$n.npy"; done
$PY many_rival.py imagine $O/test4.npz $A $B $O/riv4s_dinov3 $Q 2>&1 | grep -E "distance|Error"
while pgrep -f "^bash queue_e029b.s[h]" > /dev/null; do sleep 10; done
$PY -u many_robot.py run $O/test4.npz $A $O/arm_test4_dinov3.json ${C#,} 2>&1 | grep --line-buffered -E "goal 1:|Error"; say "E036 DONE"
