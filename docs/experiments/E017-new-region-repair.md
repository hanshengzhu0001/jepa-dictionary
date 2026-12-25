# E017: repairing a dictionary in a new region without matches there

- Started 2026-12-20. Code: `experiments/dictionary/{region_fix.py,queue_e017.sh}`. Raw: `results/e017/`.
- Setting: 1,024 true matches from one side of the table (as in E014). On the other side only unmatched frames, about 15,000 to 18,000 per robot, from different demonstrations. Settings taken from E015; nothing tuned here. One trial on split 0 first, then 12 settings x 2 directions on splits 1 to 3.

## Part 1, CPU, done: neighbours only, **no actions**
| On the new side | Facts mean (worst) | Future mean (worst) | Passes |
|---|---|---|---|
| frozen old dictionary | -116 (-310) | -4 (-106) | 0/24 |
| ref: +256 true new matches | 95 (87) | 95 (88) | 24/24 |
| neighbours only, no actions | 92 (82) | 87 (77) | 22/24 |

- Control: the same refit from a random start fails in all 6 settings tried, both directions. So the old dictionary is needed.
- **The hypothesis "actions are needed to repair a new region" is not supported in this setting.** An old dictionary plus unmatched frames is enough.

## Part 2, GPU, queued last (after E019): do actions add anything?
Compare, with 3 starts each: old matches + actions, old matches + zero actions (control), and actions from scratch on the new side. Fixed in advance: actions help only if they beat **both** neighbours-only and zero actions, in paired mean of min(Facts, Future) and in number of passes. A 40-step smoke test showed no difference between right and zero actions; that is not evidence.

## Limits
- "New side" is mild: both encoders saw it in training, only one coordinate changes, and the sides are 40 px apart.
- Frames were assigned to the new side using the true block position, so both robots are known to be in the same region.
- Same camera, same dataset. The 24 tests are not independent.

## Part 2 result (2026-12-22, GPU, 12 cases)
Worst of new-side Facts/Future (both directions), median and passes (>= 80): neighbours only 84, 10/12; old matches + actions 91, 12/12; old matches + ZERO actions 91, 12/12; actions from scratch 86, 10/12 but breaks the old side (median -142, 0/12); frozen -149, 0/12; 256 true new matches 92, 12/12.
**Rule: actions help only if they beat both neighbours-only and zero actions. They tie with zero actions, so actions add nothing to extending a dictionary.** Refitting from old matches (with or without actions) before the neighbour step lifts 10/12 to 12/12. Actions remain needed to find a dictionary from nothing (E015).
