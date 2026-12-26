#!/bin/bash
# E033 change B (2026-12-25): both predictors continue for 6,000 steps with 2-step training (ROLL=2) or, as control, unchanged 1-step training (ROLL=1). Then the offline check.
say(){ echo "[$(date '+%a %H:%M')] $*"; }
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm; F=~/jepa_data/fe; LG=~/jepa_data/logs; R=~/jepa_data/results/e033
while ! grep -qE "E034 DONE|FAILED" $LG/e034.log; do sleep 10; done
for r in 2 1; do for e in dinov3 vjepa21; do B=$F/${e}_c256; D=${B}_r$r; mkdir -p $D; for n in pca.npz d1.npy d1_meta.npz test.npy pool.npy; do ln -sf $B/$n $D/$n; done
  [ -f $D/pred.pt ] || INIT=$B/pred.pt ROLL=$r LR=1e-4 $PY -u fe_train.py $D 6000 5001 > $LG/e033b_${e}_r$r.log 2>&1 || { say "train $e r$r FAILED"; exit 1; }; say "$e r$r: $(grep -a ^step $LG/e033b_${e}_r$r.log | tail -1)"
  SFX=_r$r $PY -u many_imag.py enc $e > $LG/e033b_enc_${e}_r$r.log 2>&1 || { say "enc $e r$r FAILED"; exit 1; }; done
 for q in "vjepa21 dinov3" "dinov3 vjepa21"; do set -- $q; SFX=_r$r E025_FE=1 E025_DS=e025v3 $PY -u many_imag.py eval $1 $2 $R/r${r}_${1}_to_$2.json > $LG/e033b_$1_r$r.log 2>&1 || say "$q FAILED"; grep "^IMAGFIT" $LG/e033b_$1_r$r.log | sed "s/^/r$r /"; done; say "E033B r$r DONE"; done
