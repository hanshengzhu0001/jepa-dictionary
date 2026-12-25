# ADR-0011: Evaluate robot messages with five questions, scored between a floor and a ceiling

- Status: **accepted** (approved by the user 2026-12-19). Pass scores are drafts; lock them after Stage 0/1 pilots, before the Cube test.
- Plain-language version: [JEPA-research-intro.docx](../JEPA-research-intro.docx).

## Context
Similar predictions or task success alone do not show that a message was understood.
- Lowe et al. (1903.05168): messages can carry information the receiver ignores; no single metric is enough.
- Smith et al. (ICML 2025): models can be stitched successfully while representing very different information.
- 2610.05550: low latent prediction error need not mean good action selection.

Every ingredient exists somewhere. LLM-side audits: LatentCommBench (2612.03355), 2607.26773, 2608.04893. Robots with a shared encoder: Latent Telepathy (2609.23269), including corruption controls. Cross-model maps: INTACT, SAPS, 2608.23720. We found no work applying all five to messages between separately trained world models (searched 2026-12-18; relevant sections read, not every paper in full).

## Decision
1. Score = 100 × (message − floor) / (ceiling − floor) for questions 1–3.

| Question | Measure | Floor | Ceiling | Draft pass |
|---|---|---|---|---|
| Facts | B's frozen state probe on translated A latents vs simulator state | mean predictor | probe on B's own latents | ≥80 |
| Future | state decoded from B's rollout vs true future | persistence | rollout from B's own latents | ≥80 |
| Use | success when B cannot observe the answer | no message | oracle message | ≥80 |
| Listening | deranged, zeroed, moment-matched messages | – | – | benefit vanishes; B mostly follows the deranged message |
| Dictionary | 0/4/16/64/256/1024 anchors; held-out scenes and model pairs | shuffled anchors; untrained encoder | – | exists: passes at 1024; findable: passes at ≤64 |

2. The translator is never fitted on test scenes or task reward.
3. Fault localization: replace sender latent, translator, predictor or planner with its oracle version, one at a time.
4. 300 paired episodes per condition (ADR-0009). Report every model pair; 3×3 Cube pairs share six models and are not independent, so resample models, not only episodes.
5. Stages: (0) planted faults must be detected; (1) PushT seed pairs; (2) Cube front/side; (3) K=4 scout/actor world.
6. Stop rules: Stage 0 misses faults → fix the test. Stage 1 fails at 1024 anchors → stop and diagnose. Stage 3 oracle message fails → fix the task.

7. Baselines. Beat at 4–64 anchors: linear map, relative representations, small adapter, HGA (also at zero anchors). Compare only: shared encoder, raw frames, exact positions, oracle. Full list in [research-plan.md](../research-plan.md), section 2.
8. Raw-frame baseline: send A's last three frames. Test both B's unchanged encoder and a small reader trained on the same anchors, so the baseline is not weakened by A's unfamiliar view. Report compressed size, not only raw size.

## Consequences
- The claim is the combination and the cross-camera, separately trained setting, not the individual controls.
- An untrained encoder can still carry some information (affine R² 0.28 in E003), so that control should be much worse, not zero.
- Re-run the novelty search before submission.

## Amendment (approved by the user 2026-12-19, from [E006](../experiments/E006-first-dictionary.md))
- Confirm a Facts failure with a fresh or nonlinear reader before calling a fact lost: the single frozen linear probe gave a false alarm.
- The headline score is the worst state group, not the average.
