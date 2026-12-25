#!/bin/bash
# Pilot K (2026-12-24): pilot J + GOLeWM's built-in RGB reconstruction loss (loss.rgb_recon.enabled=true, their weight 100, 64-px decoder). One change vs J.
# Why: J's slots grouped by feature type (edges / shape kind), not by object; reconstruction is the classic pressure for instance slots.
# Pre-registered (mask-centre reader e025_slotpos.py, epoch 1): objects found <=40px >=50% -> fix works, run to full gates; 30-50% -> run to end; <=30% -> reconstruction does not fix binding -> pretrained (DINO-style) features next.
say(){ echo "[$(date '+%a %H:%M')] $*"; }
while pgrep -f "[t]rain_resume.py\|[g]olewm.*train.py" >/dev/null; do sleep 30; done
R=golewm_recon; W=~/jepa_data/checkpoints/$R-e025v3; say "pilot K $R starts"
EV(){ (cd ~/projects/jepa/experiments/dictionary && E025_DS=e025v3 PYTHONPATH=~/projects/jepa/le-wm ~/venvs/jepa/bin/python e025_slotpos.py $W $1 ~/jepa_data/results/e025/slotpos_${R}$2.json > ~/jepa_data/logs/slotpos_${R}$2.log 2>&1 && say "SLOTPOS ${R}$2: $(~/venvs/jepa/bin/python -c "import json;r=json.load(open('$HOME/jepa_data/results/e025/slotpos_${R}$2.json'));print(r['affine_pusher'],r['affine_objects'])")"
  E025_GOLEWM=1 E025_DS=e025v3 PYTHONPATH=~/projects/jepa/le-wm ~/venvs/jepa/bin/python e025_g0.py $W $1 ~/jepa_data/results/e025/g0_${R}$2.json > ~/jepa_data/logs/g0_${R}$2.log 2>&1 && say "G0 ${R}$2: $(grep 'read R2\|gates' ~/jepa_data/logs/g0_${R}$2.log | tr '\n' ' ')"
  E025_VIEW=slots E025_GOLEWM=1 E025_DS=e025v3 PYTHONPATH=~/projects/jepa/le-wm ~/venvs/jepa/bin/python e025_diag.py $W $1 ~/jepa_data/results/e025/diag_${R}$2_slots.json > ~/jepa_data/logs/diag_${R}$2_slots.log 2>&1); }
(while [ ! -f $W/weights_epoch_1.pt ]; do sleep 30; done; sleep 20; EV weights_epoch_1.pt _ep1) &
cd ~/projects/golewm && STABLEWM_HOME=~/jepa_data LOCAL_DATASET_DIR=~/jepa_data ~/venvs/jepa/bin/python train.py data=e025v3 model.encoder.corrector.num_slots=8 seed=5001 +trainer.max_steps=15000 num_workers=10 speed.compile_encoder=false wandb.enabled=false loss.rgb_recon.enabled=true output_model_name=$R >> ~/jepa_data/logs/$R.log 2>&1 && touch $W/DONE && say "pilot K finished" || { say "PILOT K FAILED"; exit 1; }
EV $(ls -v $W/weights_epoch_*.pt | tail -1 | xargs basename) ""
wait; say "E025 K DONE"
