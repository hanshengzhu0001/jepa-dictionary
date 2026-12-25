#!/bin/bash
# E028 dev tuning: blocks executed before planning again. args: MODEL TASKS TAG RE NS
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm NI=${6:-5} NK=16 RE=$4 NS=$5; O=~/jepa_data/robot
$PY -u many_robot.py run $O/$2.npz ~/jepa_data/fe/$1 $O/tune_$2_$1_$3.json own 2>&1 | grep -E "goal 1:|Error|DONE"
