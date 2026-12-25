#!/bin/bash
# Jetson: nohup bash run_encode_many.sh > ~/jepa_data/logs/e014_encode.log 2>&1 &
export STABLEWM_HOME=~/jepa_data PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2; cd ~/projects/jepa/le-wm; date
nice -n 10 python3 ../repro/free_cache.py ~/venvs/jepa/bin/python -u ../experiments/dictionary/encode_many.py ~/jepa_data/results/e014/many.npz ours2=lewm_seed3073:weights_epoch_10.pt ours=lewm_seed3072:weights_epoch_10.pt released=models--quentinll--lewm-pusht; echo "exit $?"; date
