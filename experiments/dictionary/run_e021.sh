#!/bin/bash
# E021 after the downloads. Short GPU jobs, run beside the robot test but never beside training.
J=~/jepa_data; PY=~/venvs/jepa/bin/python; O=$J/results/e021; export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4; cd ~/projects/jepa/experiments/dictionary
until grep -q "PHASE2 DOWNLOAD DONE" $J/logs/phase2_get.log; do pgrep -f "^bash get_phase2.sh" >/dev/null || { sleep 5; grep -q "PHASE2 DOWNLOAD DONE" $J/logs/phase2_get.log || { echo "E021 FAILED: download stopped"; exit 1; }; }; sleep 20; done
pgrep -f "[t]rain_resume.py" >/dev/null && { echo "E021 FAILED: training is running, not started"; exit 1; }
for e in dinov3 vjepa21; do [ -f $O/${e}_CUBE.npz ] || nice -n 10 python3 ../../repro/free_cache.py $PY -u libero_encode.py $e $O || { echo "E021 FAILED: $e"; exit 1; }; done
nice -n 10 $PY -u libero_check.py $O || { echo "E021 FAILED: check"; exit 1; }; echo E021 DONE
