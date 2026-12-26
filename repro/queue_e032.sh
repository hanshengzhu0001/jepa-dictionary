#!/bin/bash
# E032 (2026-12-25): the sender knows something the picture does not show (some colours glide on after a push). Rules: docs/decision-log.md. Data on the CPU at once; encoding and training after E029 step 1.
say(){ echo "[$(date '+%a %H:%M')] $*"; }
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm MW_VERSION=3; F=~/jepa_data/fe; LG=~/jepa_data/logs; R=~/jepa_data/results/e032; O=~/jepa_data/datasets/e032; mkdir -p $R $O
for s in "D1 4000 400000" "test_main 600 410000"; do set -- $s; [ -f $O/$1.h5 ] || MW_SLIP=1 $PY -u many_make.py $O/$1.h5 main $2 $3 6 > $LG/e032_data_$1.log 2>&1 || { say "data $1 FAILED"; exit 1; }; done; say "E032 DATA DONE"
while ! grep -q "E029 STEP1 DONE" $LG/e029.log; do sleep 10; done
export E025_FE=1 E025_DS=e032
for e in vjepa21 dinov3; do D=$F/${e}_c256_slip; mkdir -p $D; ln -sf $F/${e}_c256/pca.npz $D/pca.npz
  [ -f $D/d1.npy ] || $PY -u fe_encode.py $e $D 4000 256 > $LG/e032_enc_$e.log 2>&1 || { say "encode $e FAILED"; exit 1; }
  [ -f $D/pred.pt ] || INIT=$F/${e}_c256/pred.pt $PY -u fe_train.py $D 8000 5001 > $LG/e032_train_$e.log 2>&1 || { say "train $e FAILED"; exit 1; }; say "$e knows the gliding world: $(grep ^step $LG/e032_train_$e.log | tail -1)"; done
for q in "vjepa21 dinov3" "dinov3 vjepa21"; do set -- $q; $PY -u many_know.py $F/${1}_c256 $F/${2}_c256 $R/${1}_to_${2}.json > $LG/e032_$1.log 2>&1 || say "$q FAILED"; grep -E "KNOW" $LG/e032_$1.log; done; say "E032 DONE"
