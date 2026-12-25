# E008: action-based dictionary (first test of H3)

> **Correction (2026-12-19, [E011](E011-twin-free.md)):** PushT is 185 demonstrations × 101 noisy replays, so "disjoint episodes" here are often near-copies. Few-match results were re-run without twins; use E011's numbers.

- Date: 2026-12-19, MacBook (M1). Code: `experiments/dictionary/action_dictionary.py`, `final_e008.py`. Raw: `results/e008/`.
- Brains: ours #1 (seed 3072, epoch 10) and the released LeWM. Same camera and training data. Seed 3073 is not used.

> **Update (same day, [E009](E009-zero-match-and-asymmetry.md)):** the zero-match failure below was a search problem. A two-way version works with zero matches.

## Method
A linear map T trained on three terms (weights 1/1/1, 1500 steps):
1. **anchor:** T matches the n paired frames;
2. **spread:** translated latents are distributed like the receiver's latents (no pairs, no actions);
3. **action:** imagine then translate = translate then imagine, T(f_A(z, a)) ≈ f_B(T(z), a), for 2 steps of recorded actions applied to unmatched frames.

Terms 2–3 use 3000 unmatched frames per model, from disjoint episodes, with no state labels. The method therefore needs few *matched* frames, not little data, and needs both predictors and a shared action space.

## Protocol
Tuned on ours → released, windows 0–499, draws 0–4. Then locked. Final numbers: windows 500–999, new draws 5–9, both directions (the reverse was never tuned on).

## Final results (Facts / Future, worst state group, mean of 5 draws)
| Matched frames | ours → released: linear | action-based | released → ours: linear | action-based |
|---|---|---|---|---|
| 4 | −42 / −96 | **87 / 88** | −37 / −99 | **67 / 74** |
| 16 | −2 / −38 | **91 / 92** | 2 / −26 | **74 / 81** |
| 64 | 38 / 14 | **91 / 94** | 43 / 20 | **79 / 85** |
| 256 | 88 / 95 | – | 85 / 88 | – |
| 1024 | 98 / 99 | – | 96 / 93 | – |

## Controls (tuning half, ours → released)
| Setting | Facts / Future |
|---|---|
| 8 frames, real actions | 88 / 93 |
| 8 frames, all-zero actions | −11 / −85 |
| 8 frames, mismatched actions (1 draw) | −25 / −129 |
| 32 frames, real actions | 89 / 94 |
| 32 frames, all-zero actions | 82 / 75 |
| 32 frames, spread term only | −244 / −32 |
| 2 frames, real actions (3 draws) | unstable: −56 to 63 |
| 0 frames, real actions (4 draws) | fails: −79 to −5 |

Zero actions at 4 frames also fail on the final half in both directions (about −80 / −180).

## Verdict on H3
- "Beats the baseline at 16 anchors": **met in both directions** against the linear map. The other E006 maps were also near zero at 16.
- "≥80 at ≤64 frames": **met for ours → released from 4 frames. Not met for released → ours**: Facts reaches 79 at 64.
- Actions matter when matches are scarce. By 32 frames, matching predictions without informative actions already gives much of the gain.

## Limits
- One model pair, same camera, same training data for both models. Different cameras are untested.
- Offline only: Usefulness and Listening not yet run for these maps (saved in `results/e008/maps.npz`).
- Linear is better at 1024, so the action term or the 3000-frame pools leave a ceiling. Cause not investigated.
- HGA and other semi-supervised baselines that use the same unmatched data are not implemented. This is the main missing comparison.
- Novelty: two searches on 2026-12-19 found no direct precedent; not a full review. Cycle-consistent world models (2110.00808) are the closest known idea.
