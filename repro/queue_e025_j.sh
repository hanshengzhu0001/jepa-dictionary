#!/bin/bash
# Pilot J (2026-12-23): GOLeWM (arXiv 2611.41536, github JunkyByte/GOLeWM aaa800c, copied to ~/projects/golewm) on e025v3/D1, 8 slots, seed 5001, 15,000 steps, batch 128.
# Their recipe otherwise unchanged (no action-guessing). Compare with pilot A (plain LeWM) and B. Encoder compile off (Jetson). No resume wrapper: an interruption restarts.
# Pre-registered: objects >=.5 -> slots fix the object gap; pusher and objects both >=.85 -> passes G0a. Low objects -> slots do not separate our 3-6 pieces (check slot masks).
say(){ echo "[$(date '+%a %H:%M')] $*"; }
while ! grep -q "E025 I DONE\|PILOT I FAILED" ~/jepa_data/logs/e025_i.log 2>/dev/null; do sleep 60; done
while pgrep -f "[t]rain_resume.py\|[g]olewm.*train.py" >/dev/null; do sleep 30; done
R=golewm_pilot; W=~/jepa_data/checkpoints/$R-e025v3; say "pilot J $R starts"
G0(){ (cd ~/projects/jepa/experiments/dictionary && E025_GOLEWM=1 E025_DS=e025v3 PYTHONPATH=~/projects/jepa/le-wm ~/venvs/jepa/bin/python e025_g0.py $W $1 ~/jepa_data/results/e025/g0_${R}$2.json > ~/jepa_data/logs/g0_${R}$2.log 2>&1 && say "G0 ${R}$2: $(grep 'read R2\|gates' ~/jepa_data/logs/g0_${R}$2.log | tr '\n' ' ')"); }
(while [ ! -f $W/weights_epoch_1.pt ]; do sleep 30; done; sleep 20; G0 weights_epoch_1.pt _ep1) &
cd ~/projects/golewm && STABLEWM_HOME=~/jepa_data LOCAL_DATASET_DIR=~/jepa_data ~/venvs/jepa/bin/python train.py data=e025v3 model.encoder.corrector.num_slots=8 seed=5001 +trainer.max_steps=15000 num_workers=10 speed.compile_encoder=false wandb.enabled=false output_model_name=$R >> ~/jepa_data/logs/$R.log 2>&1 && touch $W/DONE && say "pilot J finished" || { say "PILOT J FAILED"; exit 1; }
G0 $(ls -v $W/weights_epoch_*.pt | tail -1 | xargs basename) ""
wait; say "E025 J DONE"
