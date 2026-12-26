#!/bin/bash
# E030 (2026-12-25): real robot footage (BridgeData V2). Frames, encoding, two predictors on DIFFERENT scenes, own-skill gate. Rules: docs/decision-log.md.
say(){ echo "[$(date '+%a %H:%M')] $*"; }
PY=~/venvs/jepa/bin/python; cd ~/projects/jepa/experiments/dictionary; export PYTHONPATH=~/projects/jepa/le-wm; F=~/jepa_data/fe; LG=~/jepa_data/logs; R=~/jepa_data/results/e030; mkdir -p $R
for i in $(seq 1 360); do grep -q "DOWNLOAD" $LG/bridge_get.log && break; sleep 10; done; tail -1 $LG/bridge_get.log; grep -q "DOWNLOAD DONE" $LG/bridge_get.log || exit 1
[ -f ~/jepa_data/bridge/test.npz ] || $PY bridge_encode.py frames > $LG/bridge_frames.log 2>&1 || { say "frames FAILED"; exit 1; }; tail -1 $LG/bridge_frames.log
for e in dinov3 vjepa21; do [ -f $F/${e}_bridge/d1.npy ] || $PY -u bridge_encode.py $e > $LG/bridge_enc_$e.log 2>&1 || { say "encode $e FAILED"; exit 1; }; say "$(grep kept $LG/bridge_enc_$e.log) $(tail -1 $LG/bridge_enc_$e.log)"; done
while ! grep -q "E029 STEP1 DONE" $LG/e029.log; do sleep 10; done   # the controls test trains first
for e in dinov3 vjepa21; do D=$F/${e}_bridge; [ -f $D/pred.pt ] || $PY -u fe_train.py $D 8000 5001 > $LG/bridge_train_$e.log 2>&1 || { say "train $e FAILED"; exit 1; }; say "$e trained: $(grep ^step $LG/bridge_train_$e.log | tail -1)"; $PY -u bridge_eval.py $D $R/gate_$e.json > $LG/bridge_gate_$e.log 2>&1 || say "gate $e FAILED"; grep OWN $LG/bridge_gate_$e.log; done
say "E030 GATES DONE"
