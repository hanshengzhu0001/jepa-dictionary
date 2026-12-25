# E021: Is a LIBERO scene too rich for a short list of positions? (ADR-0013, gate G1)

- Status: **finished 2026-12-20 14:54 EST. Gate G1 FAILED: 0 of 3 scenes pass.**
- Code: `experiments/dictionary/{get_phase2.sh,libero_encode.py,libero_check.py}`

## Question
PushT and single-cube Cube latents are 90% and 98% explained by a short list of numbers. If LIBERO is the same, it cannot show that sending a latent beats sending positions.

## Data and models
LIBERO-90, agent-view camera: Kitchen scene 4 (6 tasks), Living room scene 2 (5), Study scene 1 (4); 50 demonstrations per task. Encoders, frozen: V-JEPA 2.1 ViT-L and DINOv3 ViT-L. Latent = patch tokens averaged over a 4 x 4 grid, so layout is kept.

## Measurement
Train a nonlinear reader from a list of numbers to the latent, within one scene; test on whole unseen demonstrations. Score = variance explained.

| List | Contents |
|---|---|
| Short (the rival message) | gripper position, orientation and opening; position of every movable object |
| Full (ceiling) | everything in the simulator state: joints, object orientations, drawers |

**Control:** the same two encoders and the same readers on Cube images. Percentages from LeWM latents cannot be compared with percentages from these encoders.

## Rule
A scene passes if, for **both** encoders, the short list explains under 70% **and** the full state explains at least 15 points more than the short list. The gate passes if at least 2 of 3 scenes pass. If Cube also passes, the measurement is not telling scenes apart and the gate is undecided.

Why the second condition: a low score alone could mean that the reader is weak or that the latent holds detail unrelated to the scene.

## Known limit
Within one fixed scene the image is almost fully determined by the simulator state, so a long enough list always wins. What a list cannot hold is what its author did not plan for, such as a new object. If G1 fails within scenes, test that across scenes instead; do not relax the rule.

## Near-copy check
Same test as for Cube: distance from each demonstration to its nearest other one, against a typical pair.

## Results (variance of the latent explained on unseen demonstrations)

| Scene | DINOv3: short list | full state | V-JEPA 2.1: short list | full state |
|---|---|---|---|---|
| Kitchen 4 | 62% | 63% | 83% | 83% |
| Living room 2 | 69% | 70% | 87% | 87% |
| Study 1 | 72% | 73% | 84% | 86% |
| Cube (control) | 90% | 90% | 95% | 96% |

- The full state adds 0 to 2 points in every case; the rule needed 15. Cube fails too, so the control behaved as expected.
- LIBERO is somewhat less explained than Cube, but the full state does not explain the rest either. So this is **not** evidence that the latent holds useful facts missing from the list. It may be image detail, or the reader having fewer demonstrations (200 to 300, against 2,400 Cube episodes).
- No near-copies: nearest other demonstration 5.0, 7.3 and 5.5 cm (medians), typical pair 24.7, 34.6 and 22.7 cm.

## Reading
Within one fixed scene, a well-chosen position list is a strong rival. More objects did not change that, and RoboCasa with a fixed scene would probably meet the same problem. As written in "Known limit", the next test is across scenes: facts and objects that the list's author did not plan for. The rule is not relaxed.
