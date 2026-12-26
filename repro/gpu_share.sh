#!/bin/bash
# 2026-12-25: at most two or three GPU jobs at once. $1 = real-footage encoding (waits for V's joint-control training), $2 = 2-step training (waits for the V -> D robot test). Both are always woken up again, also after a failure.
L=~/jepa_data/logs/e029.log; kill -STOP $1 $2; echo "[$(date '+%H:%M')] paused $1 $2"
while pgrep -f "^bash queue_e029b.s[h]" > /dev/null; do grep -qE "vjepa21 (trained|training FAILED)" $L && break; sleep 5; done; kill -CONT $1; echo "[$(date '+%H:%M')] resumed $1"
while pgrep -f "^bash queue_e029b.s[h]" > /dev/null; do grep -qE "V_to_D (DONE|preparation FAILED)|dinov3 NOT READY" $L && break; sleep 5; done; kill -CONT $2; echo "[$(date '+%H:%M')] resumed $2"
