# E025: world models in the many-object world, same vs separate experience

- Status: **approved 2026-12-22**; data generation started 11:45. Rules fixed before any training. Follows ADR-0013 Revision 3.
- Questions: (1) does a zero-match dictionary between two separately trained world models carry *which object is which*? (2) does it survive models trained on **separate** data, when both models are strong (the test E019 could not do)? (3) where identity matters, does a translated latent beat a position list?

## Step 0: world tuning (done 2026-12-22)
World v2 (`MW_VERSION=2` in many_world.py; v1, used in E024, is unchanged). 300 scenes per variant, `many_tune.py`:

| Variant | objects moved > 5 px | 5-step windows with motion | pixels changing per 5 steps |
|---|---|---|---|
| v1 (E024) | 38% | 25% | 0.6% |
| bigger bodies (object radius 22, pusher 18) | 55% | 48% | 1.1% |
| + push/graze moves only | 57% | 51% | 1.1% |
| **+ pusher speed 150, pushes last 20-50 steps (chosen)** | **60%** (62% in the test run) | **71%** | **1.2%** |

World tests pass on v2: deterministic, no object out of bounds, drawn colour matches recorded colour 1097/1097, held-out and look-alike sets OK. A full 120-step episode with every frame and action takes 0.43 s per core.
Still small: about 1% of pixels change per 5 steps. This is the SLIM regime, which is why the inverse-dynamics loss is part of the recipe.

## Data
- Episodes: 120 steps, every frame (224 px) and action stored, PushT h5 layout (pixels, action, proprio = pusher xy and velocity, state = 44 numbers, episode_idx, step_idx, ep_len, ep_offset), so the LeWM loader is unchanged.
- **D1** and **D2**: 8,000 episodes each (960,000 frames), different seeds, no shared scene. About 15 min each to generate on 4 cores; about 10 GB each.
- Test sets (shared by all models, seen by none): 600 main, 600 held-out colour-shape pairs, 600 look-alike scenes. Same scene split rules as E024.
- Unmatched pools for the dictionary: from D1 and D2 training scenes, never the test scenes.

## Models (same architecture and settings as our PushT LeWM; 192-d latent, history 3, frameskip 5)
Recipe: LeWM + inverse-dynamics loss (SLIM 2610.03137): a small MLP predicts the action chunk from (latent t, latent t+1), added to the loss with weight w. **w is chosen once on M1's pilot** (values 0, 0.1, 1; 15,000 steps each; pick by G0 on validation scenes, never by translation results), then frozen.

| Model | Data | Seed | Role |
|---|---|---|---|
| M1 | D1 | 5001 | first model; G0 checked before the others start |
| M2 | D1 | 5002 | same data, other seed |
| M3 | D2 | 5003 | separate data |

Pairs: **M1-M2 (same experience)** and **M1-M3, M2-M3 (separate experience)**. All three are equally strong by construction (same amount of data, same steps).
Training length: 100,000 steps each (PushT ours #2 had 139,000; halfA/halfB 71,000). At about 1.4 steps/s that is about 20 h per model on the Jetson, one at a time.

## Gates (in order; stop and report if one fails)
- **G0, each model on its own** (E019 lesson), on test scenes: reading from the latent with R² >= 0.85 for pusher position and object positions; colour and shape of each object by the local reader of E024 check 1b, accuracy >= 90%; the model's own 5-step forecast beats "nothing moves" by >= 60% for object positions.
- **G2, the model uses actions**: forecast error with true actions clearly below shuffled actions (at least 30% lower) on test scenes.
- **G3, a dictionary exists**: 1,024 true matches reach 80 in Facts and Future in every direction.

## Tests (only after G0, G2, G3)
- **Facts** (worst group): pusher position, object positions, object angles, **object identity** (colour and shape of each object, local reader, scored as 100 x accuracy above the positions-only reader / own model's accuracy above it).
- **Future**: same groups after a 5-step and a 25-step forecast from the translated latent plus actions (E020 message format).
- **Changes**: translated 25-step changes (E023 method).
- Recipe: E015 frozen recipe, zero matches, unchanged.
- Controls: untranslated latent, zero actions, other-window message.
- **Pass, per pair and direction**: Facts and Future >= 80 (worst group), as in PushT.

## Readings fixed in advance
| Same experience (M1-M2) | Separate experience (M1-M3, M2-M3) | Reading |
|---|---|---|
| pass | pass | dictionaries survive separate experience; main claim extends to Phase 2 |
| pass | fail, but 1,024 true matches pass | the latents still match; the zero-match recipe is too weak for separate data |
| pass | fail, 1,024 true matches also fail | separate experience breaks the shared code at this data size |
| fail | any | the world or the models are the problem; fix before claims |

## Later in E025 (only if the offline tests pass; separate approval)
- Identity goals: "push this red square to the green zone" with a look-alike red disc. Messages: translated latent + actions, exact position list, position + attribute list, blind message.
- Robot test only if a model reaches its own goals >= 50% of the time (ADR-0013 R3.6).

## Cost and order
Data 30 min, pilot 3 x 15,000 steps (about 9 h), M1 20 h, G0 check, then M2 and M3 (40 h). About 3 days of Jetson GPU in total; Colab is not needed. Offline tests take minutes.

## Limits
- One world, one camera, one architecture. The plain LeWM reference is skipped (SLIM already reports it); added only if the pilot with w = 0 is unexpectedly good.
- 1% of pixels changing is still little; if G0 or G2 fail, the next lever is a larger object scale or the GOLeWM object branch (2611.41536), not retuning on translation results.
