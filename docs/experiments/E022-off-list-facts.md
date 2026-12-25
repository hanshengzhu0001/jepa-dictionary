# E022: Does a latent carry facts that a position list leaves out?

- Status: **finished 2026-12-20 22:35. Failed: no fact counts in any scene.** Rules were written before any result. Uses the E021 files, no new data, no training of world models.
- Why: E018 and E021 show that a well-chosen position list is a strong rival in a fixed scene. A latent can only win where the list's author left something out. This checks whether that happens in LIBERO, and by how much.

## Facts (fixed now; nothing else is scored)
Every simulator quantity that is **not** on the short list of E021 (gripper pose and opening, xyz of each movable object):

| Fact | Where it comes from |
|---|---|
| Opening of each drawer, door or knob | joints of the scene's fixtures |
| Tilt of each movable object (fallen over or upright) | angle between the object's up-axis and vertical |
| Turn of each movable object about vertical | yaw, scored as sine and cosine |

A fact is used only if it really varies in the training demonstrations: standard deviation over 1 cm, or over 5 degrees. This check uses the state only, not the latents, and the list of facts kept is printed before any score.

## Measurement
Two nonlinear readers per fact, the same as in E021, trained within one scene and tested on unseen demonstrations (70/15/15, split by demonstration):

1. **From the latent** (DINOv3 and V-JEPA 2.1).
2. **From the short list**, to measure how much the list can guess from correlations alone, for example from where the gripper is.

Score = variance explained (R²) on the test demonstrations.

## Rule
A fact counts as **carried only by the latent** if, for both encoders, latent R² ≥ 0.8 and latent R² − list R² ≥ 0.3.

The check passes if at least one fact counts in at least 2 of the 3 scenes. Facts that vary little or only rarely are reported, but cannot make the check pass alone.

## Reading in advance
- Pass: a robot task can be built around such a fact (for example, the sender knows whether the drawer is open), and E018's style of message comparison is repeated there.
- Fail: in LIBERO the list is not missing anything that matters. The latent's case then rests on not needing true positions (E018) or on new objects; we do not claim more.

## Not tested here
Whether a list made for one scene works in another. That is a different test: across scenes, a list written for scene A names objects that scene B does not have, so it is expected to fail there by construction.

## Results (R² on unseen demonstrations; "list" = guessed from the E021 short list)

| Scene | Fact | List | DINOv3 | V-JEPA 2.1 |
|---|---|---|---|---|
| Kitchen 4 | top drawer opening | 0.74 | 0.99 | 0.99 |
| Kitchen 4 | bottom drawer opening | 0.94 | 0.99 | 0.99 |
| Kitchen 4 | wine bottle tilt | 0.71 | 0.64 | 0.63 |
| Kitchen 4 | wine bottle turn | 0.32 | 0.20 | 0.22 |
| Kitchen 4 | bowl turn | 0.48 | 0.42 | 0.43 |
| Living room 2 | orange juice tilt | 0.30 | 0.46 | 0.41 |
| Living room 2 | soup can turn | -0.26 | 0.02 | -0.78 |
| Study 1 | book turn | 0.81 | 0.95 | 0.92 |
| Study 1 | book tilt | 0.75 | 0.56 | 0.54 |
| Study 1 | mug turn | 0.38 | 0.79 | 0.84 |

Kept facts were 5, 2 and 3 per scene. Most objects never tip or turn in these expert demonstrations: all 12 other facts in Living room 2 varied too little.

Closest misses: top drawer (gap 0.25, rule 0.3) and mug turn (DINOv3 0.79, rule 0.8).

## Reading
- Drawers are easy to read from the latent, but the list guesses them well too, because the gripper's path gives them away.
- Small objects' tilt and turn are hard to read from a 4 x 4 pooled latent. The list sometimes does better.
- This does not show that latents never carry extra facts. It shows that LIBERO's expert demonstrations give little room: things that are not on the list hardly change, or change in step with things that are. A fair test needs scenes where unlisted things change on their own, for example perturbed starts (LIBERO-Plus) or objects pushed by someone else.
