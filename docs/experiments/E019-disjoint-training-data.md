# E019: do the latents still match when the two models never saw the same data?

- Status: queued 2026-12-20 after E018. Rules fixed before training.
- **halfA** (seed 4001) and **halfB** (seed 4002): LeWM trained from scratch on 70 demonstrations each (7,070 episodes), none shared. The 45 test demonstrations of split 7 are seen by **neither** model.
- 14 epochs each, about 71,000 steps versus 139,000 for ours #2. Same camera, architecture and action scaling (the scaling uses whole-dataset statistics; this is shared on purpose).
- Dictionary: frozen E015 recipe. The sender's unmatched frames come only from its own training demonstrations, and the receiver's from its own. Zero-actions control included. Robot test: 300 tries, both directions, own goal / zero-match / no message / 1,024 matches / wrong goal.

## Rules
1. **Are the models good enough?** Own-goal success must be 70% or more for both; otherwise E019 is inconclusive, not negative.
2. Facts and Future 80 or more in both directions, and Usefulness 80 or more, as before.
3. Reading: passes -> shared training data is not needed (same world and camera still are). 1,024 matches pass but zero-match fails -> the latents match, the recipe is too weak. Both fail -> earlier results depended on shared data.

## Known confounds
Less data, fewer steps and different seeds change together with the disjoint data. If it fails, a same-half, two-seed pair is needed to separate them. One pair only.

## Result (2026-12-22)
Fails the fixed rule (Facts 57/53, Future -7/-128, Usefulness 71/71; 1,024 true matches also fail: 80/23, 76/4, Usefulness 76/76). Reading: **inconclusive**. The half-models are weak on the block angle (read R² 0.61-0.65 vs 0.92-0.93; own angle forecast 12-23% better than no-motion vs 86-87%), so less data, not disjoint data, may explain the failure. Next: disjoint but large data in the many-object world.
