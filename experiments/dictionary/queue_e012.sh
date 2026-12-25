#!/bin/bash
# E012: the real ours #2 test. Waits for epoch 10 of seed 3073 AND for training to exit, then runs the frozen recipe (no tuning).
# Jetson: nohup bash queue_e012.sh > ~/jepa_data/logs/e012.log 2>&1 &
set -e
CK=~/jepa_data/checkpoints/lewm_seed3073/weights_epoch_10.pt; PY=~/venvs/jepa/bin/python; R=~/projects/jepa
while [ ! -f $CK ] || pgrep -f "[t]rain.*3073" >/dev/null; do sleep 120; done
sleep 60; date; export STABLEWM_HOME=~/jepa_data OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
mkdir -p ~/jepa_data/results/e012 ~/jepa_data/local12/data; cd $R/le-wm
PYTHONPATH=. python3 ../repro/free_cache.py $PY ../experiments/dictionary/encode_fresh.py ~/jepa_data/results/e012/latents.npz ours2=lewm_seed3073:weights_epoch_10.pt ours=lewm_seed3072:weights_epoch_10.pt released=models--quentinll--lewm-pusht
D=~/jepa_data/local12/data; for f in latents.npz bank.npy module.py eps.npz pred_ours.pt pred_released.pt; do ln -sf ~/jepa_data/local/data/$f $D/$f; done
ln -sf ~/jepa_data/results/e012/latents.npz $D/latents_e010.npz; ln -sf ~/jepa_data/results/e012/pred_ours2.pt $D/pred_ours2.pt
cd $R/experiments/dictionary; export JEPA_LOCAL=~/jepa_data/local12
$PY twinfree.py ours2 released 1 ours zero; $PY twinfree.py ours ours2 2 ours
sed 's/"ours2e4"/"ours2"/g; s#e011/final#e012/final#g; s/, ("ours", "released", 3)/,/' twinfree_final.py > twinfree_final_e012.py; grep -n '"ours2"' twinfree_final_e012.py
mkdir -p $R/results/e012; $PY twinfree_final_e012.py; date; echo E012 DONE
