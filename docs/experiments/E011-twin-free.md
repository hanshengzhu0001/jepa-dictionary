# E011: the twin-free test (replaces the zero- and few-match numbers of E008–E010)

- Date: 2026-12-19, MacBook; NGMA on Jetson CPU. Code: `experiments/dictionary/{twinfree,twinfree_dev,twinfree_final}.py`. Raw: `results/e011/`.

## Why
PushT's 18,685 episodes are 185 original demonstrations × 101 noisy replays (checked: 185 unique block starts, every group a multiple of 101). Splitting by episode let the two robots hold near-copies of the same moments, and gave test scenes twins in the fitting data.

## Design
Split by whole demonstration: 70 for the sender's frames, 70 for the receiver's, 45 for testing (455–527 windows). About 3000 frames a side. The Facts reader never sees test demonstrations. The closest possible partner between the two sides now differs by about 21 px and 6–8° (median).
- **Split 0 (ours #1, released): tuning only.** Splits 1–3: tests with frozen settings.
- Recipe: 3 zero-match two-way starts, averaged, then 3 rounds of neighbour refit pulled toward the starting map (strength 1).
- Not removed: both world models were themselves trained on all demonstrations.

## Zero matched frames (Facts / Future; second reader = nonlinear Facts reader)
| Split, pair | forward | reverse | Facts, second reader |
|---|---|---|---|
| 1: ours #2 (epoch 4) → released | **85 / 93** | **73 / 86** | 95, 85 |
| 2: ours #1 → ours #2 (epoch 4) | **81 / 86** | **88 / 88** | 93, 90 |
| 3: ours #1 → released | **80 / 91** | **76 / 85** | 86, 87 |

- **Future passes 80 in all 6 directions. Facts passes in 4 of 6** with the main reader. The two misses (73, 76) are not confirmed by the second reader (85, 87), so under ADR-0011 they do not count as confirmed failures. Both numbers must be reported.
- References on the same splits, forward and reverse: plain linear, 1024 true matches: 96–99 / 96–99 and 94–99 / 93–97. Plain linear, 64 true matches: 19–40 / −3–19 and 35–39 / −2–31.

## Controls and rivals without twins
- **Zero actions** (split 3): −94 / −135 and −114 / −118.
- **NGMA** (splits 0, 1; 6 settings each, best by its own score): −253 / −81 and −260 / −108; −271 / −94 and −251 / −115. It uses shape only. So its success in E010 came from the twins.
- The **full-strength neighbour refit** was also feeding on twins: Future falls to 68–83 forward and 60–74 reverse. Hence the gentle version.

## Few matched frames
Mean of 2 draws, one-way recipe of E008 unchanged (Facts / Future).

| Split, pair | Matches | action: forward | action: reverse | plain: forward | plain: reverse |
|---|---|---|---|---|---|
| 1: ours #2 (epoch 4) → released | 4 | 87 / 92 | 74 / 86 | -30 / -51 | -36 / -45 |
| 1: ours #2 (epoch 4) → released | 16 | 88 / 93 | 79 / 88 | -9 / -43 | -14 / -39 |
| 1: ours #2 (epoch 4) → released | 64 | 92 / 94 | 82 / 90 | 32 / 10 | 30 / 17 |
| 3: ours #1 → released | 4 | 83 / 85 | 54 / 72 | -21 / -31 | -24 / -37 |
| 3: ours #1 → released | 16 | 86 / 92 | 70 / 82 | 7 / -27 | 9 / -20 |
| 3: ours #1 → released | 64 | 87 / 90 | 79 / 86 | 40 / 26 | 46 / 26 |

## Limits
- Three splits, two with a partly trained ours #2. Same camera, same training data.
- Pairs and splits are confounded (one split per pair). NGMA was run on two splits, HGA not at all here.
- E006 and E007 (true matches) also split by episode. Plain-linear scores hold up without twins; the closed-loop runs have not been repeated.
- Usefulness and Listening are untested for zero-match dictionaries.
