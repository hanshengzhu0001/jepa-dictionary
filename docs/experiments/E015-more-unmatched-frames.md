# E015: improving the zero-match recipe with more unmatched frames

## Frozen on 2026-12-20, after tuning on split 0 (ours #1, released) only, before any test run
1. Average of 3 zero-match two-way starts (30, 31, 32), unchanged.
2. 3 rounds of mutual-nearest-neighbour ridge refit (1e-3), **no pull toward the start**, on up to **45,000 unmatched frames a side** (before: 3,000 with pull 1). Sender and receiver frames come from 70 different demonstrations each; none from test demonstrations.

Tests, all reported: (a) splits 1 to 3, same maps' starts as E011/E012 (old recipe's results were already known there); (b) **fresh splits 4 to 6**, one pair each; (c) zero-actions start on split 4. Second reader for every zero-match map. Pass: Facts and Future 80 or more.

## Results (2026-12-20, Facts / Future)
| Pair and split | forward | reverse | Facts, second reader |
|---|---|---|---|
| ours2 released split1 | 92 / 93 | 92 / 89 | 94, 89 |
| ours ours2 split2 | 96 / 93 | 97 / 89 | 96, 96 |
| ours released split3 | 93 / 87 | 86 / 88 | 92, 91 |
| ours2 released split4 | 94 / 90 | 91 / 88 | 95, 91 |
| ours ours2 split5 | 95 / 92 | 94 / 96 | 96, 97 |
| ours released split6 | 93 / 93 | 93 / 91 | 95, 94 |

- **All 12 directions pass**, including the 6 on fresh splits 4 to 6.
- Zero-actions control (split 4): -250/-198 and -154/-137.
- Cost: about 44,000 unmatched frames a side instead of 3,000. Both robots' frames come from the same dataset and camera.
- The robot test of this recipe is E016.
