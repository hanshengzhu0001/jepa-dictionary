# E012: zero-match dictionary on the finished ours #2

- Status: **done 2026-12-20 06:54 EST**. Frozen recipe from E011, no retuning. Training of ours #2 (seed 3073) ended cleanly at epoch 10, 06:22 EST.
- Code: `experiments/dictionary/{queue_e012.sh,twinfree.py,twinfree_final.py}`. Results: `results/e012/`.
- Splits by demonstration (no near-copies). Scores: worst of agent, block, angle; pass is 80.

## Zero matched frames
| Direction | Facts | Future | Facts, second reader | Epoch-4 version: Facts / Future / second |
|---|---|---|---|---|
| ours #2 -> released | **71** | 93 | 92 | 85 / 93 / 95 |
| released -> ours #2 | **70** | 82 | 81 | 73 / 86 / 85 |
| ours #1 -> ours #2 | 90 | 86 | 91 | 81 / 86 / 93 |
| ours #2 -> ours #1 | 80 | 92 | 93 | 88 / 88 / 90 |

Future passes 4/4. Facts passes 2/4 on the original reader and 4/4 on the second reader, so under ADR-0011 the two failures are not confirmed as lost content.

Zero-actions control (first start only, ours #2 and released): -115/-109 and -138/-101. Linear with 1024 matches: 94 to 99 everywhere.

## Few matches (Facts/Future, mean of 2 draws, second reader not run)
| True matches | ours #2 -> released | released -> ours #2 |
|---|---|---|
| 4 | 89/92 | 45/66 |
| 16 | 90/93 | 60/73 |
| 64 | 92/93 | 68/77 |

The reverse direction fails at every count, worse than with the epoch-4 model (74/86, 79/88, 82/90). It also scores below the zero-match recipe, which averages three starts and fits both directions.

## Reading
The zero-match result mostly holds on the finished model, but ours #2 -> released lost 14 Facts points. 1024 matches still give 98/97, so a good linear dictionary exists; the recipe does not fully find it. One split per pair, so split and model noise are not separated.
