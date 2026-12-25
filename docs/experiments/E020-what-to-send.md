# E020: what should a message contain? (offline, exploratory)

- Date: 2026-12-20, Jetson CPU. Code: `experiments/dictionary/message_types.py`. Raw: `results/e020/`. Asked by the user: "not only position; frame info + action, maybe video?"
- The sender's latents are translated with the frozen E015 dictionaries (splits 4 to 6, 6 directions). The receiver predicts 25 frames ahead. 0 = as bad as assuming nothing moves; 100 = the receiver's own 3 latents plus the true actions. Worst of robot, block, angle.

| Message | Future, mean (worst) |
|---|---|
| 1 latent | 0 (-8) |
| 3 latents (short video) | 1 (-7) |
| **1 latent + planned actions** | **91 (87)** |
| 3 latents + planned actions | 92 (88) |
| Receiver's own 3 latents, no actions | -2 (-16) |

## Reading
- Present: one latent is enough. Future: the planned actions are essential, and a short video adds almost nothing on PushT.
- Without actions the receiver is told "average action", so a model that guesses the sender's intent could do better.

## Limits
Both robots use the same action format; different robots would also need an action dictionary. PushT has almost no momentum, so video may matter more elsewhere (moving objects, occlusion). Not a robot test.
