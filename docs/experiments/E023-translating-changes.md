# E023: Does the dictionary translate changes, not only single moments?

Rules written 2026-12-21 before any result. Approved by the user the same day. Idea from open_solved_jepa (language to robot), applied here between two JEPAs.

**Latents used.** The 192-number LeWM latent of one PushT frame, from each of two separately trained models. A change is the latent of a later frame minus the latent of an earlier frame of the same recording. No new training and no new fitting.

**Question.** We take the sender's change, translate it with the existing dictionary, and read off the receiver's side how the robot, the block and the block's angle changed. Is that nearly as good as the receiver reading its own change?

**Why it is not automatic.** The dictionary is a linear map, so translating a change equals translating both moments and subtracting. But changes are small next to differences between scenes, so an error that hardly matters for one moment can swamp a change.

**Dictionaries.** The six frozen E015 dictionaries (splits 1 to 6, no true matches used), both directions, on test demonstrations none of them saw.

**Score.** For changes over 25 steps (main) and 5 steps (secondary):
- R² against the true change, where 0 means "say nothing changed". Three groups: robot position, block position, block angle. The two block groups use only windows where the block moved more than 5 px.
- Change score = 100 x R²(translated) / R²(receiver's own change), worst group.
- Only valid if the receiver's own change reads at R² of 0.5 or more in every group; otherwise that row is "cannot tell".

**Pass.** At 25 steps, the change score is 80 or more in both directions for at least 5 of 6 dictionaries.

**Controls, which must fail:** untranslated change; the change of another window. **Reference:** a linear map from 1,024 true matches.

**Also reported:** the cosine between translated and true change, and the ordinary single-moment score on the same windows.

## Results (2026-12-21): PASS, 6 of 6 dictionaries in both directions

| Split | Direction | Change over 25 steps | Same, map from 1,024 true matches | Change over 5 steps | Single moment |
|---|---|---|---|---|---|
| 1 | ours2->released | 91 | 96 | 93 | 92 |
| 1 | released->ours2 | 81 | 88 | 73 | 92 |
| 2 | ours->ours2 | 91 | 91 | 84 | 96 |
| 2 | ours2->ours | 96 | 100 | 94 | 97 |
| 3 | ours->released | 93 | 95 | 94 | 93 |
| 3 | released->ours | 83 | 91 | 56 | 86 |
| 4 | ours2->released | 87 | 87 | 83 | 94 |
| 4 | released->ours2 | 81 | 81 | 42 | 91 |
| 5 | ours->ours2 | 91 | 95 | 95 | 95 |
| 5 | ours2->ours | 97 | 87 | 98 | 94 |
| 6 | ours->released | 85 | 85 | 95 | 93 |
| 6 | released->ours | 92 | 96 | 50 | 93 |

- **25 steps:** scores 81 to 97. Several are only just above 80. Cosine between translated and true change 0.93 to 0.95.
- **5 steps:** 42 to 98; 4 of 12 fall below 80. All four have the released model as sender and fail on the block's angle. The map from 1,024 true matches is also below 80 there, so part of the loss is not caused by having no matches.
- One 5-step row (split 4, ours2 to released) is "cannot tell": the receiver reads its own angle change at R² 0.49.
- **Controls fail as they must:** untranslated and other-window changes score below 0 everywhere.
- The six dictionaries come from only three pairs of models, so they are not six independent tests.
- This is an offline test. No robot used a translated change.
