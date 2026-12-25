# E016: the 300-try robot test with the improved zero-match dictionary

- Status: **queued 2026-12-20**, starts by itself after E013. Approved by the user. Rules below were fixed before any run.
- Code: `experiments/dictionary/{queue_e016.sh,e013_maps,closed_loop_tf,analyse_e013}.py`. Jetson log `~/jepa_data/logs/e016.log`, results `~/jepa_data/results/e016/`.

## Design
Same as [E013](E013-robot-test-300.md), except:
- dictionary: the frozen E015 recipe (`final_ours2_released_split4.npz`);
- split 4: different 45 test demonstrations, 300 new starts;
- conditions: own goal, zero-match, no message, 1,024 true matches, wrong goal through the dictionary, wrong goal in the receiver's own latent. Both directions (12 runs).

## Rules
Same as E013: Usefulness = 100 x (zero - none)/(own - none), pass at 80 or more in **each** direction; Listening as in E013; intervals resample demonstrations; everything reported; no retuning, no rerun with another seed if it fails.

## Known in advance
- Split 4's offline scores (94/90 and 91/88) were seen before this test was approved.
- E013 (old recipe, split 1) scored 76 and 79.9. Splits differ, so E016 minus E013 is not a paired comparison.
- Both world models saw all demonstrations in training. Same camera, one planner seed.

## Results (2026-12-20 16:40; split 4, E015 recipe, 300 tries per message, 45 unseen demonstrations)

| Score | ours #2 -> released | released -> ours #2 | Pass |
|---|---|---|---|
| Own goal / zero matches / none | 84.7 / 73.3 / 3.3% | 93.0 / 77.3 / 3.0% | |
| **Usefulness, zero matches** | **86 [79, 93]** | **83 [78, 88]** | 80: **both pass** |
| Usefulness, 1,024 matches | 97 [91, 102] | 91 [87, 95] | pass |
| Listening: ends nearer the wrong goal sent | 87% [83, 91] | 84% [79, 89] | pass |
| Reaches the true goal when sent a wrong one | 3% | 5% | about as rare as with no goal (3%) |

Passed in both directions, but the lower ends of the intervals (79, 78) sit just under 80, and this is one split. E013 (old recipe, split 1) missed. Because the split differs, the gain cannot all be credited to the recipe.
