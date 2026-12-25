#!/usr/bin/env bash
# Train LeWM on the Jetson AGX Thor in the background. Re-run the same command to resume
# from the last completed epoch (see train_resume.py).
#   bash ~/projects/jepa/repro/train_jetson.sh <seed> [extra hydra overrides...]
#   RUN=<name> overrides the run name (default pusht_seed<seed>); use a new one per config.
# Log (appended): ~/jepa_data/logs/<run>.log   Weights: ~/jepa_data/checkpoints/<model>/
# Full checkpoints: ~/jepa_data/spt/<run>/
set -euo pipefail
SEED=${1:?seed}; shift || true
RUN=${RUN:-pusht_seed$SEED}
MODEL=${RUN/#pusht_/lewm_}
export STABLEWM_HOME=$HOME/jepa_data LOCAL_DATASET_DIR=$HOME/jepa_data
export SPT_CACHE_DIR=$STABLEWM_HOME/spt/$RUN
mkdir -p "$STABLEWM_HOME/logs" "$SPT_CACHE_DIR"
if pgrep -f "train.py .*subdir=$RUN( |\$)" >/dev/null || pgrep -f "train_resume.py .*subdir=$RUN( |\$)" >/dev/null; then
  echo "run $RUN is already training; not starting a second copy" >&2; exit 1
fi
cd "$HOME/projects/jepa/le-wm"
LOG=$STABLEWM_HOME/logs/$RUN.log
nohup env PYTHONPATH=. ~/venvs/jepa/bin/python ../repro/train_resume.py data=pusht \
  seed="$SEED" subdir="$RUN" output_model_name="$MODEL" \
  data.dataset.name=pusht_expert_train.h5 num_workers=12 trainer.max_epochs=10 "$@" \
  >> "$LOG" 2>&1 < /dev/null &
echo "started pid $! -> $LOG"
