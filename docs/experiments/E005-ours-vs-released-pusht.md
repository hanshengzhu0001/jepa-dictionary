# E005: our epoch-10 LeWM vs the released LeWM on PushT

- Date: 2026-12-18/19, Jetson AGX Thor. Script: `repro/queue_compare_then_seed.sh`. Logs: `results/e005/`.
- Setup: the same 300 starts and goals for both models (eval seed 42, official PushT config; checked that the start indices match).

| Model | Success | 95% CI (Wilson) |
|---|---|---|
| Ours, seed 3072, epoch 10 | 279/300 = 93.0% | 89.5–95.4 |
| Released `quentinll/lewm-pusht` | 261/300 = 87.0% | 82.7–90.3 |

Paired: both solve 250, only ours 29, only released 11, neither 10. Exact McNemar p = 0.006.

**Decision:** passes the preset rule (no more than 5 points below released). Seed 3073 started 2026-12-19 00:28 EST.

**Limits:** one training seed per model and one planner seed, so this does not show that our training recipe is better. The released checkpoint is loaded through our key remap (strict load), and its training seed and exact settings are not verified here.
