#!/bin/bash
# E041 (2026-12-26): the short forecast message on 600 fresh gliding scenes, both directions. Rules: docs/decision-log.md 08:05.
say(){ echo "[$(date '+%a %H:%M')] $*"; }
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm MW_VERSION=3 E025_FE=1 E025_DS=e041; F=~/jepa_data/fe; G=$F/e041; LG=~/jepa_data/logs; R=~/jepa_data/results/e041; DS=~/jepa_data/datasets; mkdir -p $R $G
while [ ! -f $DS/e041/test_main.h5 ]; do pgrep -f "many_make.p[y].*e041" > /dev/null || { sleep 3; [ -f $DS/e041/test_main.h5 ] || { say "data FAILED"; exit 1; }; }; sleep 3; done; ln -sfn $DS/e032/D1.h5 $DS/e041/D1.h5; say "data ready"
for e in vjepa21 dinov3; do ln -sfn $F/${e}_c256 $G/${e}_c256; D=$G/${e}_c256_slip; mkdir -p $D; for x in pca.npz d1.npy d1_meta.npz pred.pt; do ln -sfn $F/${e}_c256_slip/$x $D/$x; done
  [ -f $D/test.npy ] || $PY -u e041_encode.py $e $D > $LG/e041_enc_$e.log 2>&1 || { say "encode $e FAILED"; exit 1; }; say "$(tail -1 $LG/e041_enc_$e.log)"; done
for q in "vjepa21 dinov3" "dinov3 vjepa21"; do set -- $q; $PY -u know_confirm.py $G/${1}_c256 $G/${2}_c256 $R/${1}_to_${2}.json ~/jepa_data/results/e032/rate_${1}_to_${2}.pt > $LG/e041_$1.log 2>&1 || say "$q FAILED"; grep -E "^BYTES|^CONFIRM" $LG/e041_$1.log; done; say "E041 DONE"
