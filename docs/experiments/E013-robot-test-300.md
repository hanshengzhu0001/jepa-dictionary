# E013: the robot test, 300 tries, without twins

- Status: **done 2026-12-20 12:40 EST.** All 16 runs finished, 300 tries each. Design and rules below are unchanged since before the run.
- Code: `experiments/dictionary/{e013_maps,closed_loop_tf,analyse_e013}.py`, `queue_e013.sh`. Jetson log: `~/jepa_data/logs/e013.log`; results: `~/jepa_data/results/e013/`.

## Design
- Pair: finished ours #2 (epoch 10) and released, both directions.
- 300 tries from the 45 test demonstrations of split 1. No dictionary saw them; a wrong goal never comes from the same demonstration as its try. Same starts, goals, planner and planner seed in every condition.
- Conditions: own goal (ceiling), **zero-match dictionary**, plain dictionary with 1024 and 64 true matches, average message (floor), untranslated, wrong goal via the zero-match dictionary, wrong goal in the receiver's own latent.

## Rules, fixed before any run
- **Usefulness** = 100 × (zero − none) / (own goal − none). Pass: 80 or more.
- **Listening**: with a wrong goal, the receiver should end nearer the sent goal than the true one in most tries, and reach the true goal about as rarely as with no message.
- 95% intervals resample the 45 demonstrations, not the 300 tries, because tries from one demonstration are alike.
- All conditions and both directions are reported. No retuning.

## Limits known in advance
Success rates are not comparable with E005 or E007, which draw starts from all 185 demonstrations. Both world models were trained on all demonstrations. Same camera. One planner seed.

## Smoke test (4 tries, ours #2 at epoch 4; not evidence)
Pipeline ran; dictionary scores matched the laptop's.

## Results (2026-12-20; split 1, old dictionary recipe, 300 tries per message, 45 unseen demonstrations)

Share of tries that reached the true goal. Brackets: 95% interval, resampling whole demonstrations.

| Goal message | ours #2 -> released | released -> ours #2 |
|---|---|---|
| Receiver's own goal latent (ceiling) | 88.3% [84, 92] | 92.7% [89, 96] |
| **Translated, zero matches** | **68.3% [63, 73]** | **74.7% [69, 81]** |
| Translated, 1,024 matches | 82.0% [77, 87] | 83.3% [79, 88] |
| Translated, 64 matches | 37.7% [30, 45] | 32.7% [27, 39] |
| Sender's latent, not translated | 4.3% [2, 7] | 4.7% [3, 7] |
| No goal | 3.7% [2, 6] | 3.0% [1, 5] |

| Score | ours #2 -> released | released -> ours #2 | Pass |
|---|---|---|---|
| Usefulness, zero matches | 76 [70, 83] | 79.9 [73, 87] | 80: **both miss** |
| Usefulness, 1,024 matches | 93 [88, 98] | 90 [85, 95] | 80: pass |
| Listening: wrong goal sent, robot ends nearer to it | 84% [79, 89] | 81% [77, 86] | see rules above |

The zero-match dictionary carries most of the goal, and the untranslated latent carries none. The misses stand. E016 repeats the test with the E015 recipe on a different split; it does not replace this result.

## Results (% reaching the true goal, 300 tries, 95% interval over demonstrations)
| Message | ours #2 -> released | released -> ours #2 |
|---|---|---|
| Own goal (ceiling) | 88.3 [84, 92] | 92.7 [89, 96] |
| Plain dictionary, 1024 matches | 82.0 [77, 87] | 83.3 [79, 88] |
| **Zero-match dictionary** | **68.3 [63, 73]** | **74.7 [69, 81]** |
| Plain dictionary, 64 matches | 37.7 [30, 45] | 32.7 [27, 39] |
| Untranslated | 4.3 [2, 7] | 4.7 [3, 7] |
| Average message (floor) | 3.7 [2, 6] | 3.0 [1, 5] |

| Usefulness (pass 80) | ours #2 -> released | released -> ours #2 |
|---|---|---|
| **Zero-match** | **76.4 [70, 83], fails** | **79.9 [73, 87], fails by 0.1** |
| Plain, 1024 | 93 [88, 98], passes | 90 [85, 95], passes |
| Plain, 64 | 40 [32, 48], fails | 33 [27, 40], fails |

| Listening: wrong goal sent | ours #2 -> released | released -> ours #2 |
|---|---|---|
| Ends nearer the sent goal, zero-match dictionary | 84% [79, 89] | 81% [77, 86] |
| Same, wrong goal in the receiver's own latent | 86% | 86% |
| Reaches the true goal (zero-match dictionary) | 5.7% | 4.0% |

## Reading
- **Usefulness of the zero-match dictionary misses the pass mark in both directions**, narrowly. The intervals include 80, so neither a pass nor a clear failure is established; by the rule, both fail.
- Listening passes both ways.
- Post-hoc, descriptive (`extra_e013.py`): zero-match beats 64 true matches by 31 [25, 37] and 42 [36, 49] points, and trails 1024 matches by 14 [9, 19] and 9 [4, 13].
- Since 1024 matches pass, the remaining gap is in how the zero-match recipe finds the dictionary, not in whether a linear one exists.
- One model pair, one planner seed, same camera and training data.
