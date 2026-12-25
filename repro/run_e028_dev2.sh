#!/bin/bash
# E028 dev tuning with the moved pusher: MODEL HZ RE BUD TAG
cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm NS=${NS:-128} NI=${NI:-5} NK=${NK:-16} HZ=$2 RE=$3 BUD=$4; O=~/jepa_data/robot
echo "$1 $5: $(~/venvs/jepa/bin/python -u many_robot.py run $O/${T:-dev2B}.npz ~/jepa_data/fe/$1 $O/tune_${T:-dev2B}_$1_$5.json own 2>&1 | grep -E "goal 1:|Error")"
