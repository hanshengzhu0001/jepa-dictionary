#!/bin/bash
# E024 GPU part. Waits until stage 1 (queue_main.sh) has ended and no training runs, then encodes and checks. Jetson: nohup setsid bash run_e024.sh > ~/jepa_data/logs/e024.log 2>&1 &
J=~/jepa_data; PY=~/venvs/jepa/bin/python; O=$J/results/e024; export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4; cd ~/projects/jepa/experiments/dictionary
while pgrep -f "^bash queue_main.sh" >/dev/null || pgrep -f "[t]rain_resume.py" >/dev/null; do sleep 60; done
date; for e in dinov3 vjepa21; do for k in heldout twins main; do [ -f $O/${e}_$k.npy ] || nice -n 10 python3 ../../repro/free_cache.py $PY -u many_encode.py $e $O/$k.h5 $O/${e}_$k.npy || { echo "E024 FAILED: $e $k"; exit 1; }; done; done
nice -n 10 $PY -u many_check.py $O dinov3,vjepa21 || { echo "E024 FAILED: check"; exit 1; }; date; echo E024 DONE
