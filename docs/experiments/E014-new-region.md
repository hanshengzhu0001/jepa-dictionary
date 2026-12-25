# E014: does a dictionary fitted on one side of the table work on the other side?

- Date: 2026-12-20, Jetson CPU. Code: `experiments/dictionary/{region_test,region_why}.py`. Raw: `results/e014/`.
- Question: fit the map where the block is on one side, freeze it, use it where the block is on the other side.

## Design
Three pairs of models, both directions (6), split left/right and top/bottom, tested on each side: 24 tests. 40 px gap between sides. Linear map on true matches, 3 draws. Test demonstrations never used for fitting. Pass: Facts and Future both 80 or more.

## Result (mean over 24 tests; worst in brackets)
| Fitted on | Matches | Facts | Future | Passes |
|---|---|---|---|---|
| Same side | 1024 | 98 (90) | 96 (87) | 24/24 |
| Both sides | 1024 | 96 (92) | 96 (90) | 24/24 |
| **Other side only** | 1024 | **-113 (-292)** | **-2 (-94)** | **0/24** |
| Same side | 256 | 94 (85) | 94 (84) | 24/24 |
| Both sides | 256 | 82 (67) | 92 (84) | 16/24 |
| Other side only | 256 | -168 (-352) | -37 (-137) | 0/24 |

## Follow-up, exploratory (chosen after seeing the result; 1 draw)
- Not a weak-regularisation artefact: four ridge strengths, four rotation-pulled versions and a pure rotation all pass 0/24.
- Repair with matches from the new side, added to 1024 old ones (Facts/Future, passes): 16 -> 21/58, 0/24; 64 -> 78/88, 13/24; 256 -> 95/95, 24/24. The new-side matches alone: 64 -> 68/58, 0/24; 256 -> 95/94, 24/24.

## Reading
One linear map covers the whole table (both sides: 96/96), but examples from one side do not determine it. Coverage decides, not the number of matches.

## Limits
Both encoders saw the whole table in training; this tests the dictionary only, not new worlds. Same camera and training data, linear maps only. The 24 tests share models and data, so they are not independent. Not tested: whether unmatched frames from the new side, plus actions, repair the map without matches.
