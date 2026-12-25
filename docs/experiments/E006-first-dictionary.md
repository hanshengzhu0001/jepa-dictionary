# E006: first dictionary between two separately trained PushT brains

> **Correction (2026-12-19, [E011](E011-twin-free.md)):** PushT is 185 demonstrations × 101 noisy replays, so "disjoint episodes" here are often near-copies. Plain-linear scores hold up without twins (93–99 at 1024 matches).

- Date: 2026-12-19, Jetson (beside seed 3073 training; speed stayed 1.4 it/s).
- Code: `experiments/dictionary/` (`encode_pair.py`, `translators.py`, `evaluate.py`). Raw: `results/e006/`.
- Brains: ours (seed 3072, epoch 10) and the released LeWM. Same camera, same dataset.
- Data: 2048 anchor frames, 6000 probe frames, 1000 test windows, from disjoint episodes. Dictionaries see anchors only. Both brains saw most episodes in their own training.
- Scores follow ADR-0011 (0 = floor, 100 = receiver's own latents). Reported score is the worst of agent position, block position and block angle. Mean of 5 anchor draws. Future = 25 env steps, on the 773 windows where the block moved.

## Linear map (Facts / Future)
| Matched frames | ours → released | released → ours |
|---|---|---|
| none (raw latents) | −950 / −80 | −1193 / −82 |
| 4 | −28 / −112 | −23 / −94 |
| 16 | −1 / −43 | 1 / −32 |
| 64 | 49 / 25 | 49 / 19 |
| 128 | 72 / 77 | 73 / 70 |
| 256 | 89 / 95 | 87 / 91 |
| 1024 | 98 / 99 | 96 / 95 |

At 1024, median block error is about 12 px (receiver's own reading: about 10) and angle error about 5° (own: 3–5°).

Other maps: the small adapter ties linear at 1024 and is lower on Facts from 64 to 256. Relative representations and orthogonal maps are lower on Facts from 64 up. Orthogonal is slightly higher on Future at 64 and 128. Relative representations needed a tuned pseudo-inverse cutoff; untuned they failed badly near 192 anchors.

## Planted faults (linear, 1024; ours → released, the other direction agrees)
| Message | Facts | Future | Flagged? |
|---|---|---|---|
| healthy | 98 | 99 | passes, as it should |
| average message | −1 | −46 | yes |
| swapped with another scene | −104 | −298 | yes |
| random noise | −1172 | −76 | yes |
| history reversed | 53 | −28 | yes |
| shuffled matches | −1 | −46 | yes |
| untrained sender | 8 | −47 | yes (but block position alone scores 68) |
| "angle erased" | −1 | 98 | **tests disagree** |

**The disagreement is a false alarm by Facts.** We removed the two directions our frozen angle reader uses. A fresh reader still recovers the angle (nonlinear R² 0.97 before and after), so the fact was never lost. Facts with one frozen linear reader can report a loss that did not happen.

## Conclusions
1. Stage 1's stop rule is cleared for this pair: the dictionary passes both tests at 1024. This confirms prior work (INTACT); it is not our contribution.
2. Linear passes the draft score of 80 somewhere between 128 and 256 frames, and fails at 64. That gap at ≤64 is the target for H3.
3. Change proposed to ADR-0011: confirm any Facts failure with a fresh or nonlinear reader, and always report the worst fact.

## Limits
One model pair; offline only. Usefulness and Listening need closed-loop runs and are untested, so Stage 0 is only partly done. HGA is not implemented. Anchors are single frames from different episodes, so counts are not comparable with INTACT's episodes.
