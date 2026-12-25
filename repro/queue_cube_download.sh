#!/usr/bin/env bash
# Wait until a training run has finished (final weights exist and no process is left), then download
# the released LeWM Cube model and dataset, verify SHA-256, and unpack. Runs on the Jetson.
#   nohup setsid bash queue_cube_download.sh > ~/jepa_data/logs/cube_download.log 2>&1 < /dev/null &
# If training crashes, this keeps waiting until a resumed run finishes.
set -euo pipefail
ROOT=${ROOT:-$HOME/jepa_data}
RUN=${RUN:-lewm_seed3072}
FINAL=${FINAL:-$HOME/jepa_data/checkpoints/$RUN/weights_epoch_10.pt}
POLL=${POLL:-120}
HF=https://huggingface.co
say() { echo "$(date '+%F %T') $*"; }

fetch() {  # url dest sha256
  if [ -f "$2" ]; then say "already have $2"; return; fi
  for i in $(seq 1 30); do
    if curl -fsSL -C - --retry 5 -o "$2.part" "$1"; then break; fi
    say "attempt $i failed, retrying in 60 s"; sleep 60
  done
  if [ "$(sha256sum "$2.part" | cut -d' ' -f1)" != "$3" ]; then say "FAILED checksum: $2.part"; exit 1; fi
  mv "$2.part" "$2"; say "verified $2"
}

say "waiting for $RUN to finish"
until [ -s "$FINAL" ] && ! pgrep -f "output_model_name=$RUN( |$)" > /dev/null; do sleep "$POLL"; done
say "training finished; downloading"

M=$ROOT/checkpoints/models--quentinll--lewm-cube; mkdir -p "$M" "$ROOT/datasets/ogbench"
curl -fsSL --retry 5 -o "$M/config.json" "$HF/quentinll/lewm-cube/resolve/main/config.json"
fetch "$HF/quentinll/lewm-cube/resolve/main/weights.pt" "$M/weights.pt" \
  2839a907362f403f9136383016e91774373a295d958ae75121791f22a9fddf89
[ -n "${SKIP_DATA:-}" ] && { say "DONE (data skipped)"; exit 0; }

A=$ROOT/datasets/cube_single_expert.tar.zst
fetch "$HF/datasets/quentinll/lewm-cube/resolve/main/cube_single_expert.tar.zst" "$A" \
  3725d6a01abd492164441ef0a27e588f52b94a118fab56b96987b1a34a6c2600
tar --zstd -xf "$A" -C "$ROOT/datasets/ogbench" --no-same-owner --keep-old-files
say "DONE"; find "$ROOT/datasets/ogbench" -maxdepth 3 -printf '%s %p\n' | head -20; df -h "$ROOT" | tail -1
