# E024: A many-object pushing world, and whether modern encoders' latents hold more than positions

Rules written 2026-12-21 before encoding any frame. Approved by the user the same day. Gate G1 of ADR-0013 (second revision).

**World.** Our own version of the SLIM idea (2610.03137), built from the paper's description; it is not SLIM itself. Flat scene, 512 px inside, shown at 224 px. A dark round pusher (radius 14), 3 to 6 objects (radius about 15), 2 pale coloured zones. Objects have one of 4 shapes and one of 6 colours; colours do not repeat within a scene. The pusher follows a mix of scripted moves.

**Held out.** Four of the 24 colour and shape pairs never appear in the main data. A separate set always contains one. A second separate set contains two identical objects (look-alikes).

**Latents used.** Frozen DINOv3 ViT-L and V-JEPA 2.1 ViT-L, one frame at a time, patch tokens averaged to a 4 x 4 grid (as in E021). No world model is trained here.

**Data.** 4,000 random scenes, 4 frames each. Whole scenes are held out (70/15/15).

**Pass, for both encoders:**
1. **More than positions.** A list of all positions and angles, plus shape and colour, explains at least 15 points more of the latent than positions and angles alone.
2. **Colour and shape can be read.** From the latent, "is there a red object?" (6 colours) and "is there a triangle?" (4 shapes) reach a mean AUC of 0.90 or more, and no single one is below 0.80 (0.50 is guessing).
3. **Count can be read.** The number of objects, balanced accuracy 0.80 or more (guessing is 0.25).
4. **No near-copies.** The nearest other scene is at least a quarter as far as a typical scene.

**Correction to what I told the user.** Count is not separate from positions: a complete position list already gives it. Only colour and shape are truly outside a position list.

**Also reported:** where the object of a given colour is; zone colours; held-out pairs; look-alikes. If point 2 or 3 fails, an 8 x 8 grid is tried as a diagnosis, not as a pass.

**What a pass does not show.** That a dictionary exists, or that a robot can use the message. A complete list with colour and shape would still describe this scene.

## Amendment 2026-12-21, before any real latent was encoded
The check was first run on fake latents with known answers. Points 1 and 2 behaved as they must (positions and angles only: fail; everything: pass). Two faults were found and fixed:
1. **Guessing is not 0.50 for colour and shape.** A scene with more objects is more likely to contain a red one, so a latent holding positions only already reached 0.76 for colour and 0.60 for shape. The pass marks (0.90 mean, 0.80 worst) stay. The score obtained from the count alone is now printed beside them.
2. **The count reader was poor.** It chose among four separate classes and scored 0.57 on a fake latent that lists every object. It now predicts the count as a number and rounds it. The pass mark stays 0.80.

**Rerun of the fake-latent test after the fixes (2026-12-21): the check behaves as it must.** Positions and angles only: gain -3, mean AUC 0.69, both fail; count 1.00. Everything: gain 26, mean AUC 0.99 (worst 0.97), count 0.96, all pass. Count alone gives 0.78 for colour and 0.63 for shape. The "where is the red object" reader is still off by 41 to 46 px of 512 on the fake latent that holds everything, so a similar error on real latents would not prove that the place is missing. This fake test used shorter reader training (600 steps instead of 6,000).

## Result under the original rules (2026-12-22): G1 FAIL
Check 1 gain: DINOv3 -0, V-JEPA 2.1 3 (rule 15). Checks 2 (colour/shape AUC 0.96 / 0.99) and 3 (count 0.97 / 1.00) pass; near-copy passes. 8x8 diagnosis for DINOv3: same (gain -1).

## Check 1 is not a valid measure (known-answer tests, 2026-12-22)
Check 1 rebuilds the latent from a list of objects. It fails known answers: raw pixels (16x16) gain 8 with maps and -3 with compact per-object lists; a fake latent containing everything gains 0 with compact lists; adding information lowers scores. With ~11,000 training frames the reader cannot learn to "draw" a scene. E024 stays recorded as failed under its original rule.

## Amendment: check 1b, "which object is which" (written before running, 2026-12-22, user approved)
For every present object in held-out scenes (same 70/15/15 scene split): a reader gets the true positions of all objects, the pusher and the zones, plus the query object's position, and predicts the query object's colour (6) and shape (4). Reader A: positions only. Reader B: positions + the input read at the query object's location (encoders: bilinear on the 8x8 patch grid; pixels: 28x28 crop; fakes: 8x8 grids), reduced to 256 principal components fitted on training scenes. Revised before any encoder result: the first version (one global vector) failed the pixel known answer (gain 11 colour, 3 shape at 16x16). Same MLP, same steps, model chosen on validation scenes.
- Score: accuracy of B minus accuracy of A, on test scenes, for colour and for shape; report the worse.
- Known answers first (all must hold or the check is invalid): pixels 16x16 gain >= 15; fake latent with everything gain >= 15; fake latent with positions and angles only gain < 5.
- Pass for an encoder (8x8 grid, local read): gain >= 15 for both colour and shape.

## Check 1b result (2026-12-22): PASS for both encoders
Positions-only reader: colour 16%, shape 25% (chance 17% / 25%). Known answers: pixels 28x28 crop gain 84/75 OK; fake everything 83/73 OK; fake positions+angles 0/0 OK.
DINOv3 local: colour 94% (gain 77), shape 99% (gain 74). V-JEPA 2.1 local: colour 96% (gain 80), shape 99% (gain 74). Both PASS (rule 15).
V-JEPA 2.1 8x8 diagnosis of the old checks: check 1 gain -1, colour/shape AUC mean 0.98 (worst 0.96), count 0.99.
Reading: the old "where is the red object" error (80-130 px) came from reading a pooled vector; read at the object's own patch, identity is almost perfect. Each patch of these encoders knows what sits there. G1 under the amended check 1b: pass (checks 2, 3, near-copy already passed).
