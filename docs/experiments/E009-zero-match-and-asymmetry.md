# E009: why zero matches failed, why one direction lagged, and a two-way fix

> **Correction (2026-12-19, [E011](E011-twin-free.md)):** PushT is 185 demonstrations × 101 noisy replays, so "disjoint episodes" here are often near-copies. Zero-match results were re-run without twins; use E011's numbers.

- Date: 2026-12-19, MacBook. Code: `experiments/dictionary/{diagnose,sweep_iso,readers,twoway,final_twoway,hga,hga_check,hga_sanity}.py`. Raw: `results/e009/`.
- Same pair as E008: ours #1 and released LeWM.

## What the two models share
Same dataset (LeWM's public PushT data), architecture and training recipe. Weights are unrelated: cosine similarity within ±0.05 for every layer checked, against 0.65–0.99 between our own epochs 1 and 10. The released model's seed is not documented. So: separately trained, but on the same experience.

## Zero matches
E008's failures were search failures: label-free objective 0.11, against 0.06 at the true map. Learning both directions with one shared matrix (ADR-0012, section 5) fixes it.

**Locked check** (windows 500–999, new starts 10–14, **zero matched frames**; Facts / Future):
| Start | ours → released | released → ours |
|---|---|---|
| 10 | 80 / 93 | 70 / 87 |
| 11 | 71 / 93 | 74 / 88 |
| 12 | 76 / 94 | 70 / 88 |
| 13 | 73 / 94 | 67 / 88 |
| 14 | 68 / 94 | 72 / 88 |
| **mean** | **74 / 94** | **71 / 88** |
| rotation fitted on 1024 matches | 74 / 93 | 78 / 86 |

- Future passes 80 in both directions. **Facts does not.**
- Control: with all-zero actions, −88/−168 and −100/−172 (one tuning run).
- Extra matches do not help the two-way version (67/89 and 71/91 at 64): its limit is the rotation form.
- Freeing the map afterwards helped ours → released (69 → 81 Facts) but not the reverse (70 → 67). One run each.

## Why released → ours lagged in E008
- **Not simply a weaker LeWM.** With 1024 matches a linear map scores 96/93 in that direction. LeWM's own latents read out the angle almost as well (R² 0.98 vs 0.99, nonlinear reader).
- **Not a false alarm.** A second, nonlinear reader gives the same score (68 vs 67 at 4 matches).
- **The angle is present but misplaced.** A reader refitted on the translated messages gets R² 0.89, against 0.63 for the fixed one.
- **The one-way loss is biased** (ADR-0012, section 4). Adding a no-squash penalty alone did not fix the direction (70/87 and 68/90). Two-way learning shrank the Facts gap at zero matches to 74 vs 71, against 87 vs 67 for one-way at 4 matches, partly by lowering the better direction.
- Not fully explained: why the bias hurts this direction more.

## Unmatched frames needed (two-way, zero matches, one tuning run each)
| Unmatched frames per model | ours → released | released → ours |
|---|---|---|
| 300 | 57 / 90 | 60 / 90 |
| 1000 | 64 / 90 | 68 / 92 |
| 3000 | 69 / 91 | 70 / 93 |

## HGA: inconclusive
Our re-implementation from the paper fails here, but it also fails on a toy problem with a known answer. The failure is therefore ours until shown otherwise, and **must not be reported as HGA losing**. HGA's own objective does prefer the true rotation. Next: ask for or find the authors' code; add NGMA.

## Limits
One pair, same camera, same data. Both halves of the test windows have now been used at least once; the real confirmation is ours #2 with settings frozen as in `final_twoway.py`.
