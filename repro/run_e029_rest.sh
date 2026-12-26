#!/bin/bash
# E029 V -> D: the four remaining reference conditions (moved behind E035 on 2026-12-25 14:57); finished conditions are skipped.
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm NS=128 NI=5 NK=16 HZ=8 RE=8 BUD=80 CTRL=arm NT=100; O=~/jepa_data/robot; X=$O/xl_test4_V_to_D
while pgrep -f "^bash queue_e035.s[h]" > /dev/null; do sleep 5; done
$PY -u many_robot.py run $O/test4.npz ~/jepa_data/fe/dinov3_c256_arm $O/arm_test4_dinov3.json imag2_mlp=$X/imag2_mlp.npy,imag_whole=$X/imag1_whole.npy,plan_true=$O/riv4_dinov3_true.npy,plan_raw=$O/riv4_dinov3_raw.npy 2>&1 | grep -E "goal 1:|Error"; echo "E029 REST END"
