#!/bin/bash
# E028 step 2: whole-latent linear messages, same setting as queue_e028d.sh 8 8 80
cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm NS=128 NI=5 NK=16 HZ=8 RE=8 BUD=80 NT=100; O=~/jepa_data/robot; PY=~/venvs/jepa/bin/python; F=~/jepa_data/fe
$PY -u many_robot.py run $O/test3.npz $F/dinov3_c256 $O/re5_test3_dinov3_c256.json imag_whole=$O/xl_test3_V_to_D/imag1_whole.npy 2>&1 | grep -E "goal 1:|Error"
while ! grep -q "STEP2 DONE" ~/jepa_data/logs/e028d.log; do sleep 5; done
$PY -u many_robot.py run $O/test3.npz $F/vjepa21_c256 $O/re5_test3_vjepa21_c256.json imag_whole=$O/xl_test3_D_to_V/imag1_whole.npy 2>&1 | grep -E "goal 1:|Error"; echo WHOLE END
