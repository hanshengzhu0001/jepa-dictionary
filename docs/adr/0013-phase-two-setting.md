# ADR-0013: Phase 2 setting: modern encoders, many-object scenes, and a message that is needed

- Status: **accepted 2026-12-22** (with Revision 3). Proposed 2026-12-20, revised twice 2026-12-21 (see both Revisions at the end; the second sets the order of worlds; which replaces proposal points 2 and 5 and gate G1). Not approved. Replaces the idea of moving to single-cube Cube next.

## Why change
The user asked that tests reflect the current state of the art. Two checks:

| Scene | Share of the latent explained by a short list of numbers (held-out) |
|---|---|
| PushT (robot x, y; block x, y, angle) | 90 to 91% |
| Cube, single block: block position only | 77% |
| Cube: block, gripper, both yaws, opening (9 numbers) | **98%** |

So neither scene can show that a latent beats a short hand-made list. Cube's 10,000 episodes are not near-copies (checked: all starts differ; nearest other trajectory 4 cm rms against 22 cm for a typical pair), so it stays useful as a 3D replication, not as the main test.

Recent papers test on LIBERO, LIBERO-Plus and RoboCasa, often on frozen large encoders: V-JEPA Policy (2609.37250), JEPA-WAM (2608.09381), SLAP (2612.24777), RS-JEPA (2611.39342, which compares LeWM with V-JEPA 2-AC).

## Proposal
1. **Two robots = two different modern encoders**, for example V-JEPA 2.1 and DINOv3, both frozen, each with its own small action-conditioned predictor. Only the predictors are trained, which is cheaper than training encoders.
2. **LIBERO scenes** with many objects. Split by whole demonstrations and by scene; near-copy check first.
3. **A message that is needed:** the scout sees the region or goal that the actor cannot.
4. **Message types:** latent; latent + planned actions (E020); actions only; a listed-positions message; raw image; nothing; wrong message.
5. **Fair test against positions:** fix the list in advance, then also test facts that are not on it (another object, a colour, an open drawer).
6. **Baselines:** linear map, vec2vec, full NGMA, HGA.
7. Different cameras last.

## Gates, in order; stop and rethink if one fails
| Gate | Pass |
|---|---|
| G0 Foundation | E016 and E019 read out; if E019 fails, find out why on PushT first |
| G1 Scene is rich enough (cheap, no training) | a listed-state message explains clearly less of the latent than in PushT, e.g. under 70% |
| G2 The predictor uses actions | predicts better with true than with shuffled actions, on unseen scenes |
| G3 A dictionary exists | 1,024 true matches reach 80 in Facts and Future |
| G4 It can be found | the zero-match recipe reaches 80 |
| G5 Robot test | the actor needs the message, and Usefulness is 80 or more |

## What Phase 1 gives Phase 2
The scoring, splits without near-copies, the zero-match recipe, the coverage result and the message comparison. It does not guarantee that the recipe works on these encoders: their latents are larger (per-patch tokens) and not shaped by SIGReg, which the recipe's near-rotation start relies on (ADR-0012).

## Open risks
Closed-loop control on LIBERO with small world models is weak in published work (RS-JEPA reports 0% full-episode success for the original LeWM planner on two LIBERO scenes), so G5 may need a policy instead of a planner. Encoder licences and LIBERO on the Jetson (ARM) are unchecked.

## Addendum 2026-12-20: the same-model, different-camera test (after reading 360°-JEPA, 2612.22573)
1. **Free pairs must be named and either used on purpose or removed.** Known camera geometry gives matches, and so do synchronised clocks: two cameras filming at the same moment give a perfect pair per frame. Report three conditions: geometry allowed (upper bound), time-synchronised pairs allowed, and neither (our zero-match setting, with the two cameras' recordings from different episodes).
2. **First measure the encoder alone.** Before any dictionary, check how much the same frozen encoder's latent changes between the two cameras, and whether a plain linear map already works. If a linear map is enough, the test is too easy; if even 1,024 true pairs fail, the encoder, not the dictionary, is the limit.
3. 360°-JEPA reports that frozen V-JEPA 2.1-L scores 3.66 polar mIoU on tilted panoramas before adaptation, 38.65 after, so view changes can break these encoders. Use modest camera changes first.

## Revision 2026-12-21: rope and granular material instead of LIBERO as the first world
**Why.** LIBERO failed both checks (E021, E022): nine or so position-like numbers did almost as well as the full simulator state, and most other facts hardly change in expert demonstrations.

**What we need.** A world where (a) a short list of positions misses a lot, and (b) what it misses is real and on record, so we can score whether a message carried it.

| World | Used by | Beyond a short position list | Problem for us |
|---|---|---|---|
| **Rope, Granular** (DINO-WM data, MIT licence) | ACID (2607.02403, includes LeWM), SE-JEPA (2611.39434), RelWorld (2612.14321) | Shape of a rope; layout of about 100 loose particles. Every particle's true state is in the data | Small: 1,000 trajectories of 20 steps each. All granular training runs start from one configuration. Simulator is NVIDIA FleX, built in an x86 Docker image; our Jetson is ARM |
| Cloth, sand, rope, water (ACWM-Phys, 2605.08567, CC-BY-4.0) | video world models | Folds, piles, fluid | The dataset page lists videos and actions, no true object states, so Facts could not be scored |
| Garments (ClothCastBench, 2611.29369) | ClothCast | Folds and hidden layers, with the true mesh at every frame; 10,000 episodes | Bimanual and harder. Download not checked |
| Hidden task states (HIDE, 2609.38886) | SEEK | Counts, past states and progress that no single image shows | Needs memory; our models see only a few frames |
| Robot teams (DeCoNav-Act, 2611.32683) | language-model agents | Physical handoffs | With one tested language model, no method completed a task |
| Scout and navigator (Latent Telepathy, 2609.23269) | itself | What the scout sees | One bit decides it, and a hand-written message does equally well |

**Proposal.** Rope first, Granular second, garments as a later extension.

**Fair opponents.** A rope can still be written as points along it, so "positions" must be a ladder, fixed in advance: centre and angle; then 5, 10 and 20 points; then all particles. The claim to test is how many hand-picked numbers it takes to match the latent, not that positions are useless. A points message also needs someone to track the points, so test it both with true points and with points read from the image.

**New G1 (no training).** On held-out trajectories, with the encoders already downloaded, for Rope and for Granular:
1. centre and angle explain under 70% of the latent;
2. all particles explain at least 15 points more than centre and angle. This is what LIBERO lacked: it shows that the missing part is real shape, not visual detail;
3. near-copy check passes. Granular is at risk because its training runs share one start.

A world must pass all three. If neither passes, stop and rethink.

**Risks.** The zero-match recipe used up to 45,000 frames a side; Rope has about 20,000 steps in total, so we may need to generate more data. LeWM plans worse than DINO-WM here (ACID, goal cost only: Rope 1.79 vs 1.32, Granular 0.59 vs 0.46, lower is better), which supports using modern frozen encoders. The robot test may need Colab for the simulator.

## Second revision 2026-12-21: many-object pushing first, Rope second, Granular as backup
The user asked whether Granular is really the best fit. It is not: its training runs share one start, there are only 1,000 short trajectories, the simulator probably does not run on the Jetson, and what it adds is still only positions, just many of them.

**First world: SLIM-style pushing (2610.03137).** A 2D scene in pymunk with 3 to 6 small objects, four shapes, several colours and coloured target zones.
- Facts that are not positions (colour, shape, how many objects, which one is the target) vary by design. In LIBERO they hardly varied (E022).
- We set the variation, know every true fact, can generate as much data as needed, and can hold out colour and shape combinations.
- It is close to PushT, so the Phase 1 tools carry over.

**What to watch.**
- No code link found in the paper, so we would write our own version from its description and call it SLIM-style, not SLIM.
- Plain LeWM fails there (3 of 1,200 trials; positions cannot be read from its latent). An added loss that predicts the action from two latents raises success to 0.35. Frozen DINOv2-S with that loss reached 0.16. So first check that the facts are in each latent, then talk about dictionaries.
- It is still a 2D toy. Rope is the second world, to show the result is not special to it.
- A complete hand-written list (position, shape and colour of every object) will still describe the scene. Compare the message with a ladder of lists, and include facts that the list's author did not foresee.

**G1 for this world:** true positions of all objects leave at least 15 points of the latent that shape and colour then explain; each of colour, shape and count can be read from each encoder's latent on held-out scenes; near-copy check passes.

## Ideas taken from open_solved_jepa (unofficial, not evidence for the social-media claim)
1. **Translate changes, not only states.** Subtract the latents of two moments, translate the difference, and score it. This removes the static background that dominates large encoders' latents. Cheap to test on existing PushT dictionaries.
2. **Blind-message control.** Issue 6 there reports that a policy reading only the sentence, with no image, gets 64/64 on the repository's reversal score (the model: 48/64). For us: the same message must lead to different correct moves from different starting states, and success must be judged by the object's final state.
3. **Look-alike distractors.** Its two-arm handoff falls from 40% to 0% with two identical extra blocks. Include duplicates as a stress test.


## Revision 3 (2026-12-22, accepted with this revision)
Lessons from E018/E019/E020 and new 2026 papers (SLIM 2610.03137: plain LeWM fails when little of the frame responds to actions, encoder is action-insensitive; LeWM + inverse-dynamics loss repairs part of it. GOLeWM 2611.41536 and StreamST-WM 2612.20875: object-level branches help multi-object control) change the many-object plan:
1. **Own-skill gate G0 before any translation test** (E019 lesson): each trained model must read every object group (R² >= 0.85) and forecast it clearly better than "nothing moves" (>= 60%), on held-out scenes. Otherwise Facts/Future denominators collapse and results are uninterpretable.
2. **Training recipe: LeWM plus SLIM's inverse-dynamics loss**, same for every model. Plain LeWM is run once as a reference only.
3. **World tweaks so actions visibly move things:** larger objects and pusher, scripted policy biased toward contact (target: >= 60% of objects moved > 5 px per scene, now 34%).
4. **Data:** each model gets at least the PushT full training size in frames; pairs: same data/two seeds, and disjoint data of equal size, so "different data" and "less data" are not confounded.
5. **Tasks where positions are not enough** (E018 lesson): goals name an object by colour/shape among look-alikes ("this red square, not the red disc"), and the message is latent + planned actions (E020). Baseline messages: exact positions only, positions + attributes list.
6. **Robot test only if own-goal success >= 50%**; otherwise offline Facts/Future/changes are the main evidence.


## Revision 4 (2026-12-25): three places where a latent message could still beat a picture
So far a picture + the sender's plan wins whenever the receiver can use both (same view, tilted camera, robot step 2, small messages). Each test below removes one thing the picture relies on. Each has its strongest picture rival and a reading fixed before results.
1. **Different controls (E029, today).** The receiver's tool is moved by joint speeds. Rival: pictures + plan, with the receiver learning the sender's controls from as much shared data. Next step only if this is at least a tie: a different body (other tool shape or a gripper), where the plan cannot be copied exactly at all.
2. **Real camera footage (E030, after E029 is running).** Public robot video with recorded actions, two frozen encoders, our predictors, same dictionary. First the own-skill gate on real footage; then messages against compressed images at equal size (0.5, 1, 1.5 and 3 KB) and at full size. Without a simulator this answers Facts and Future only, not Usefulness or Listening.
3. **3D scene with hidden objects (E031).** Sender and receiver see from different places and one hides what the other sees. Rival: the sender's picture straightened with depth, and both pictures together. Only its foundation today: scene, renderer, hidden-object share, simulator planner check. No message result before the receivers pass the own-skill gate.
4. **The sender knows something the picture does not show (E032, added by Claude).** Points 1-3 all start from a picture, and a latent made from a picture cannot hold more than the picture. Here the sender has learned how a place behaves and the receiver has not; the message is the imagined future. Rival: the same pictures + plan, imagined by the receiver.
5. **A better message for imagined futures (E033).** Fit the dictionary on imagined latents, then train the predictors over several steps. Aim: close the gap to pictures + plan at full size.
Order (changed 2026-12-25 09:45: first show "not worse than pictures" and generalisation): 1, 5 and 2, then 4, then 3. The repeat seeds of D and V run when the GPU is free; the main claims need them before the paper.
