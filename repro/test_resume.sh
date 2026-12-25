#!/usr/bin/env bash
# Crash/resume test for train_jetson.sh: train a tiny run, kill -9 it mid-epoch after 2 finished
# epochs, relaunch with the same command, and print both starts. Uses its own run name.
#   python3 free_cache.py bash test_resume.sh     (run on the Jetson)
set -uo pipefail
export RUN=resume_test
L=$HOME/jepa_data/logs/$RUN.log
rm -rf "$HOME/jepa_data/spt/$RUN" "$HOME/jepa_data/checkpoints/$RUN" "$L"
launch() { bash ~/projects/jepa/repro/train_jetson.sh 0 num_workers=2 loader.batch_size=8 \
  trainer.max_epochs=4 +trainer.limit_train_batches=100 +trainer.limit_val_batches=2 \
  | tee /dev/stderr | sed -E 's/started pid ([0-9]+).*/\1/'; }
lines() { tr "\r" "\n" < "$L" 2>/dev/null; }
P=$(launch)
for _ in $(seq 1 480); do
  lines | grep -qE "^\[Epoch 2/4\] step" && break
  kill -0 "$P" 2>/dev/null || { echo "run 1 ended early"; lines | tail -25; exit 1; }; sleep 0.5
done
lines | grep -qE "^\[Epoch 2/4\] step" || { echo "run 1 too slow"; lines | tail -5; kill -9 "$P"; exit 1; }
kill -9 "$P"; echo "--- killed pid $P in its third epoch ---"; sleep 6
P=$(launch)
for _ in $(seq 1 480); do kill -0 "$P" 2>/dev/null || break; sleep 0.5; done
kill -0 "$P" 2>/dev/null && { echo "run 2 too slow"; kill -9 "$P"; }
lines | grep -E "^\[(resume|Epoch)|Error|Traceback" | cut -c1-200
