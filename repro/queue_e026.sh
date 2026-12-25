#!/bin/bash
# E026: first D <-> V translation (both on D1), as soon as V passes its G0 v2 gates. Runs beside the seed queue (short jobs).
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm E025_DS=e025v3; F=~/jepa_data/fe; R=~/jepa_data/results/e025; LG=~/jepa_data/logs
while ! grep -q "E025 FE256 DONE" $LG/e025_fe256.log; do sleep 30; done
$PY -c "import json,sys; g=json.load(open('$R/g0v2_fe256_vjepa21.json'))['gates']; sys.exit(0 if len(g)==4 and all(g.values()) else 1)" || { echo "V DID NOT PASS: E026 not run"; exit 1; }
one(){ $PY -u fe_translate.py $F/$1 $F/$2 $3 > $LG/e026_$3.log 2>&1 && FE_DIR=$F/$2 MSG_DIR=$F/$2/xl_$3 $PY -u fe_msg.py eval >> $LG/e026_$3.log 2>&1; echo "$3 EXIT $?"; }
one dinov3_c256 vjepa21_c256 D_to_V; one vjepa21_c256 dinov3_c256 V_to_D; echo "E026 DONE"
