#!/usr/bin/env bash
# E005: evaluate our epoch-10 PushT model and the released LeWM on the same 300 starts/goals
# (eval seed 42), then start the next training seed only if ours is at most MARGIN points lower.
#   nohup setsid bash queue_compare_then_seed.sh > ~/jepa_data/logs/e005_queue.log 2>&1 < /dev/null &
set -euo pipefail
N=${N:-300}; MARGIN=${MARGIN:-5}; NEXT_SEED=${NEXT_SEED:-3073}
ROOT=$HOME/jepa_data; OUT=$ROOT/logs
export STABLEWM_HOME=$ROOT SDL_VIDEODRIVER=dummy PYTHONPATH=. PYTHONUNBUFFERED=1
say() { echo "$(date '+%F %T') $*"; }
cd "$HOME/projects/jepa/le-wm"

evaluate() {  # tag policy
  say "eval $1 ($2), $N episodes"
  python3 ../repro/free_cache.py ~/venvs/jepa/bin/python ../repro/eval_compat.py \
    --config-name=pusht.yaml policy="$2" cache_dir="$ROOT" eval.num_eval="$N" \
    output.filename="e005_$1_n$N.txt" > "$OUT/e005_$1_n$N.log" 2>&1
  say "$1 success: $(rate "$1")"
}
rate() { grep -oP "'success_rate': (np\.float64\()?\K[0-9.]+" "$OUT/e005_$1_n$N.log" | tail -1; }

evaluate ours_epoch10 lewm_seed3072/weights_epoch_10.pt
evaluate released quentinll/lewm-pusht
A=$(rate ours_epoch10); B=$(rate released)
[ -n "$A" ] && [ -n "$B" ] || { say "STOP: missing score"; exit 1; }
if awk "BEGIN{exit !($A >= $B - $MARGIN)}"; then
  say "PASS: ours $A vs released $B (margin $MARGIN); training seed $NEXT_SEED"
  # start from clean variables, as a manual launch would
  env -u SDL_VIDEODRIVER -u PYTHONPATH bash ../repro/train_jetson.sh "$NEXT_SEED"
else
  say "STOP: ours $A is more than $MARGIN below released $B; not training"
fi
