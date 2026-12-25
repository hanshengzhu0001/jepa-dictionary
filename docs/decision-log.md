# Decision & findings log

One dated line per decision or notable finding. Link to ADRs.

- 2026-12-17: Started the project. Fact-checked a social-media claim about JEPA: no code or paper found yet; prior work INTACT (2607.26056) and SADL (2611.21596) is real.
- 2026-12-17: Found that **Latent Telepathy (2609.23269) already exists**. It uses a shared frozen encoder and a 1-bit decision.
- 2026-12-17: Found that **Social-JEPA (2603.02263) was withdrawn** by arXiv admins (incorrect authorship). Its "emergent isometry" claim is unverified.
- 2026-12-17: Proposed ADR-0002 (primary project = heterogeneous JEPA alignment + communication), ADR-0003 (LeWM base), ADR-0004 (compute split).
- 2026-12-17: **User chose Idea 2.** ADR-0002, 0003 and 0004 accepted.
- 2026-12-17: E000 synthetic. Dynamics-only alignment, with no paired data, recovers the controllable subspace (error ≤0.8%) and fails exactly on the uncontrollable subspace. This becomes the headline notion N2 (docs/innovations.md).
- 2026-12-17: Prior-art check for N2. Anchor-free static alignment (HGA, 2608.28840) and unpaired dynamics alignment in cross-domain RL exist. Our novelty claim is narrowed to the controllable-subspace identifiability boundary + hybrid estimator for JEPA world models.
- 2026-12-17: ADR-0005 (zero-training pilots first, go/no-go at week 4) and ADR-0006 (reproduction protocol; .lance→.h5, fixed subdir for resume, no ckpt conversion needed).
- 2026-12-17: Reproduction notebook, alignment metrics (tested) and Jetson smoke test written. E001 not yet run; it needs the Colab A100.
- 2026-12-17: The user has only 150 Colab units. **ADR-0007: the Jetson becomes the primary trainer.**
  - Measured on the Jetson: 661 ms/step eager, 467 ms compiled; 13,933 steps/epoch; ~25.6 h per 10-epoch PushT run.
  - The paper uses 10 epochs, but the repo config says 100.
  - LeWM default = 18.03M params, matching the rumored "18M".
  - Zoo shrunk to ~40 runs (mostly TwoRoom).
- 2026-12-17: Started E001 on the Jetson (seed 3072, 10 epochs, ~28 h, 1.4 it/s).
- 2026-12-17: **The released baseline checkpoints are gone** (Drive folder 404; HF has only LeWM). P2 was re-scoped to LeWM / random / DINOv2 / pixel-PCA (E003).
- 2026-12-17: **Compatibility bug.** The HF LeWM checkpoints use transformers-4 ViT key names, and the Jetson has transformers 5.27. Fixed by `experiments/common/load_lewm.py` (key remap, strict load OK). The same issue applies to `eval.py` (via `swm.wm.utils.load_pretrained`) on the Jetson; patch eval before Stage A there. Our own Jetson checkpoints use the v5 names.
- 2026-12-17: E003 results:
  - LeWM vs DINOv2 aligns poorly (affine R² ≤ 0.45 @1024); same-objective DINOv2-S/B aligns better (CKA 0.67).
  - Few-anchor linear maps fail in high dimensions.
  - E002a: global linear dynamics steer only ~4 latent directions, so N2 must be revised toward "dynamics align the task-relevant subspace". E002b (state probe) is next.
- 2026-12-17: Eval patched (`repro/eval_compat.py`). Released LeWM gives 3/3 on a smoke eval on the Jetson, so the key remap is verified functionally.
- 2026-12-17: E004 (E002b). The latent contains the state (R² 0.92–0.98). The global-linear controllable subspace captures *agent* position (≈2× PCA) but not block pose; contact-conditioned linear fits don't help. **Linear N2 demoted.** N2 is now: nonlinear predictor-rollout matching, judged on the seed-vs-seed test (kill criterion unchanged).
- 2026-12-17: **Correction:** a fixed `subdir` does not make training resume (ADR-0006 was wrong). Fixed with `repro/train_resume.py` and crash-tested on the Jetson (ADR-0008).
- 2026-12-17: The dataset's page cache can stall side jobs on the Jetson; use `repro/free_cache.py`.
- 2026-12-17: E001, epoch 1 of seed 3072: 58% success (29/50, 95% CI 44–71%). Final target is ≥93% after epoch 10.
- 2026-12-18: E001, epoch 3 of seed 3072: 90% success (45/50, 95% CI 79–96%), up from 58% at epoch 1 on the same 50 episodes (17 newly solved, 1 newly failed). Final target still ≥93% after epoch 10.
- 2026-12-18: **ADR-0009.** Simulation only. Main environments PushT and OGBench-Cube; TwoRoom and Reacher supporting. 30 runs, ~566 h. All four render on the Jetson (MuJoCo tested in an isolated folder).
- 2026-12-18: **Official LeWM scoring is inflated on Cube** (38% of pairs start solved; random controller 49%, per INTACT App. L). We report official and filtered scores.
- 2026-12-18: **Prior-art hit.** INTACT's appendix already aligns separately trained models linearly across seeds and objectives. N1 is demoted to a baseline; the novelty now rests on N2 and different-camera alignment.
- 2026-12-18: Queued the Cube dataset and released model on the Jetson (`repro/queue_cube_download.sh`); starts once seed 3072 finishes epoch 10. Log: `~/jepa_data/logs/cube_download.log`.
- 2026-12-18: **ADR-0010.** No Skydive or robot-use agent in the control loop. Cube already converts hand motions to joint targets. RUA is related work; one idea parked as N6.
- 2026-12-18: **Communication baselines widened.** SAPS/R3L (RL) and HEAL/STAMP (self-driving) already connect different encoders. H4 now compares against SAPS and a STAMP-style adapter; Latent Telepathy is a shared-encoder reference, not a like-for-like SOTA.
- 2026-12-18: **Novelty check: "first" claim rejected.** 2608.23720 already plans across stitched, separately trained world models; 2605.26379 has linear-identifiability theory for LeJEPA. Open claim narrowed to end-to-end encoders + different cameras + few/no matched examples.
- 2026-12-18: **Proposed a five-level communication evaluation** (facts, future, use, causal use, dictionary validity) in the research plan; similar predictions or task success alone are not enough. Pass thresholds still to be set. Added the beginner introduction, `docs/intro.md`.
- 2026-12-18: **ADR-0011 (proposed): five-question communication evaluation.** Each question has prior work (mostly LLMs, one model, or a shared encoder); no work found that applies all five to separately trained world models. Draft pass scores to be locked before the Cube test. Word introduction with diagrams: `docs/JEPA-research-intro.docx`.
- 2026-12-18: **Hypotheses renumbered to H1–H4** (exists, survives cameras, few anchors, message used); old H1–H5 kept in the research plan. Methods sorted into must-beat, compare-only and not competing. Raw frames added as a comparison. Word introduction revised for readers who know basics such as frames.
- 2026-12-18: **H2 novelty narrowed.** APLaW-V2X and V2X-WAM already share latents across different cameras for planning, with shared encoders. Our claim needs different cameras *and* separately trained encoders. No public Tesla car-to-car latent sharing found.
- 2026-12-18: E001 finished: all 10 epochs of seed 3072, final weights saved 23:45 EST. Validation prediction loss over the last three epochs: 0.00359, 0.00338, 0.00325.
- 2026-12-18: **Started E005** (`repro/queue_compare_then_seed.sh`): our epoch 10 vs the released LeWM on the same 300 PushT episodes (eval seed 42). Rule set beforehand: train seed 3073 if ours is at most 5 points below the released model; otherwise stop and diagnose. Queue log on the Jetson: `~/jepa_data/logs/e005_queue.log`. `free_cache.py` now covers every dataset, so the Cube download cannot fill the cache.
- 2026-12-19: **E005 passed.** Ours (epoch 10) 93.0% vs released LeWM 87.0% on the same 300 PushT episodes (paired p = 0.006; one seed each, so not a claim of a better recipe). Seed 3073 started 00:28 EST, expected finish about 05:00 EST on 2026-12-20. Cube dataset downloaded, checksum verified and unpacked (102 GB).
- 2026-12-19: **ADR-0011 accepted** (five-test evaluation). Pass scores remain drafts until the pilots finish.
- 2026-12-19: **E006: first dictionary works.** Linear map between ours and the released LeWM: 98/99 and 96/95 (Facts/Future) with 1024 matched frames, about 49/20 with 64. Crosses 80 between 128 and 256. Known result class (INTACT); the gap at ≤64 frames is the H3 target. Planted faults were flagged, but Facts raised one false alarm; amendment proposed.
- 2026-12-19: ADR-0011 amendment approved: a Facts failure must be confirmed by a second, fresh reader.
- 2026-12-19: Started E007 (Usefulness and Listening, closed loop, 50 tries per condition, both directions; `experiments/dictionary/closed_loop.py`). π0.5 and π₁ stay out of the core study (ADR-0010 addendum).
- 2026-12-19: **E007: translated goals are useful and are listened to.** 86% success in both directions with a 1024-frame dictionary (ceiling 96%, floor 0–2%), 50–54% with 64 frames. Sent a wrong goal, the receiver heads for it. 50 tries each; confirm with 300 when the Jetson is free. Closed-loop tests slowed training to roughly half speed, so do not run long ones beside it.
- 2026-12-19: π0.7 (2604.15483) is not in the official openpi repo, so it is not usable; ADR-0010 unchanged.
- 2026-12-19: **E008: the action-based dictionary works with very few matched frames.** Locked test: 87/88 with 4 frames for ours → released (linear: −42/−96); 67/74 for released → ours, reaching 79/85 at 64. H3's "beats baselines at 16" is met both ways against linear; "≥80 at ≤64" in one direction only. Zero matched frames fails. N2 is back as the headline candidate, as nonlinear prediction matching.
- 2026-12-19: Model names fixed: "ours #1" (seed 3072), "ours #2" (seed 3073, still training, unused so far), "released".
- 2026-12-19: Next for H3: fresh pair with ours #2 using the locked settings; HGA baseline; closed-loop test; then different cameras.
- 2026-12-19: **E009: zero matched frames works with a two-way dictionary.** Locked check, 5/5 starts: 74/94 and 71/88 (Facts/Future), about equal to a rotation fitted on 1024 matches. Facts still below 80. Corrects E008's "zero matches fails".
- 2026-12-19: Theory written up in ADR-0012 (proposed). Verified that ours #1 and released LeWM share data and recipe but not weights.
- 2026-12-19: **Novelty narrowed again.** NGMA (2611.11460, NeurIPS 2026) has unpaired identifiability theory; 2012.09811 has dynamics cycle-consistency. Both must be cited; NGMA is a required baseline. HGA re-implementation fails a known-answer check, so no HGA comparison can be claimed yet.
- 2026-12-19: **Dataset trap found.** PushT's 18,685 episodes are 185 demonstrations × 101 noisy replays. All splits must now be by *demonstration*, not episode. Check Cube for the same problem before using it.
- 2026-12-19: **E011 (twin-free) replaces the zero- and few-match numbers of E008–E010.** Zero matched frames, three pairs, frozen settings: Future 85–93 in all six directions; Facts 73–88 (passes in 4 of 6; the second reader gives 85–95). Zero actions fail. NGMA, which uses shape only, fails without twins.
- 2026-12-19: HGA re-implementation now passes when both sides hold the same points, but not with different points on LeWM latents; no HGA verdict yet.
- 2026-12-19: Queued E012 on the Jetson (`experiments/dictionary/queue_e012.sh`): when ours #2 reaches epoch 10, run the frozen recipe. No tuning allowed.
- 2026-12-19: Outside feedback: define one robot language before translating between two. Adopted: same-brain communication is now the stated starting point (journal entry, section 1). Research journal started in `docs/journal/`, one Word entry per day.
- 2026-12-19: V-JEPA 2 considered as the main brain: not adopted for now (a shared pretrained encoder removes the two-language problem, and it is far larger than LeWM). Kept as a candidate *third language* after the different-camera stage. Not yet approved by the user.
- 2026-12-19: User approved the 300-try robot test. Queued E013 (after E012) with rules fixed in advance; starts come only from test demonstrations.
- 2026-12-19: **No pivot.** Headline is now H3: latents shared without matched examples, using actions as the clue. Pivot triggers recorded in the journal entry, section 10. Different training data is to be tested before different cameras.
- 2026-12-20: Ours #2 finished training (epoch 10). **E012 (frozen recipe, zero matches):** Future passes 4/4 (82–93); Facts 71, 70, 90, 80 on the original reader, 81–93 on the second reader. Ours #2 → released dropped 14 Facts points from the epoch-4 model. With 4–64 matches the reverse direction of that pair fails. E013 started 06:55 EST.
- 2026-12-20: Added six policy-generalization papers (papers/INDEX.md, C3): SLAP, two JEPA-WAM papers, Super Visual Mimic, WMPO, StageWAM. They show one policy generalizing, not a frozen map between two models. No direction change.
- 2026-12-20: **E014: a dictionary fitted on one side of the table fails on the other (0/24), though one linear map fits both sides (24/24).** 256 matches from the new side repair it. Next question: can unmatched frames plus actions repair it instead?
- 2026-12-20: Prior art for 'fit the map on A, use it frozen on B' exists outside robotics (vec2vec NeurIPS 2025 without pairs; relative representations ICLR 2023; Text-to-Concept ICML 2023). Claim narrowed to separately trained robot world models with a closed-loop test. UniLatent (2611.10061) must be read first.
- 2026-12-20: User approved the 300-try robot test of the E015 dictionary on split 4. Queued as E016 after E013, rules fixed first.
- 2026-12-20: Read UniLatent (needs ~100k pairs; not a direct scoop) and, through it, Wang et al. 2406.01968: **unpaired robot alignment with dynamics and cycle losses already exists** (also 2012.09811). "Actions as the clue without matches" is therefore not new by itself. Remaining claim, pending a full check: a frozen-to-frozen dictionary between two separately trained latent image world models, used as a goal message in closed loop, with a near-copy audit and a coverage test. These two papers should become baselines or be argued against directly.
- 2026-12-20: **E015 done: zero-match recipe with ~44,000 unmatched frames a side passes in 12/12 directions (6 on fresh splits).**
- 2026-12-20: **E017 part 1: a one-sided dictionary is repaired on the new side by unmatched frames alone, 22/24, without actions.** Actions are needed to find a dictionary from nothing, not (so far) to extend one. Part 2 (do actions add anything?) queued after E016 with a fixed rule.
- 2026-12-20: User prefers 2025+ papers for comparison. Policy: main baselines from 2025-2026; older papers are still cited where they limit a novelty claim.
- 2026-12-20: User approved the new order: finish E013, E016, then **E018 (positions vs latents)**, **E019 (two models with disjoint demonstrations, test scenes unseen by both)**, and E017 part 2 last. Replaces the old queue_e017.sh. Rules written before the runs.
- 2026-12-20: E020 (offline): the useful message is **one latent + planned actions** (Future 91); a 3-frame video adds about 1 point on PushT; latents without actions give 0. Matches SeqWM (ICLR 2026). Proposed next message format; not yet tested on the robot.
- 2026-12-20: **Cube check: no near-copies, but 9 numbers explain 98% of the released Cube model's latent.** Single-cube Cube is therefore not the main Phase 2 scene. ADR-0013 (proposed): LIBERO scenes with two different frozen modern encoders, with gates.
- 2026-12-20: vec2vec re-implemented from the paper (no licence in the official repo, so no code copied). CPU is too slow; a known-answer test is queued on the GPU after E018, before E019 training.
- 2026-12-20: **E013 finished (old recipe, split 1): Usefulness 76 and 79.9, both below 80.** 1,024 matches: 93 and 90. Untranslated latent: same as no goal. E016 started 12:40.
- 2026-12-20: Jetson host name stopped resolving; switched to its LAN address (host key checked). My queue edit had also stopped `queue_main.sh`; restarted 12:33, no run lost.
- 2026-12-20: **E013 (robot, 300 tries, zero matches): Usefulness 76 and 79.9, both just under the pass mark of 80.** Success 68% and 75%, against 88% and 93% with the own goal and 4% and 3% with no message. Listening passes (84%, 81%). 1024 matches pass (93, 90); 64 matches fail (40, 33). No retuning on these tries. The gap is in the zero-match recipe, since a good linear dictionary exists.
- 2026-12-20: **User approved the LIBERO scene check (E021, gate G1), and the direction "LIBERO scenes with our own changes to the task" was recommended in chat.** Rules fixed before results, with the same two encoders on Cube as the control. Downloads: 3 LIBERO-90 scenes (Apache-2.0), V-JEPA 2.1 ViT-L (MIT), DINOv3 ViT-L through timm (DINOv3 licence; Meta's own copy needs an access request).
- 2026-12-20: **E021 finished: gate G1 failed, 0 of 3 LIBERO scenes.** Full state beats the short position list by only 0 to 2 points (rule: 15). Do not claim that a latent beats positions within a fixed scene. Next candidate: facts and objects outside the list, across scenes. ADR-0013 needs revising before approval.
- 2026-12-20: E016 so far: zero matches 73.3% and 77.3% (own goal 84.7% and 93.0%). Direction 1 Usefulness 86; direction 2 waits for its no-goal run.
- 2026-12-20: **E016 finished: zero-match dictionary passes the robot test in both directions (Usefulness 86 and 83; Listening 87% and 84%).** Intervals reach down to 79 and 78. E018 (position messages) starts next by itself.
- 2026-12-20: **E018 robot test: exact simulator positions score 99 and 94 (best message); positions read from the sender latent 59 and 62; zero-match latent 86 and 83.** The claim "latent beats positions" holds only when true positions are unavailable. vec2vec known-answer test started 17:43.
- 2026-12-20: **vec2vec known-answer test failed:** same frames under a secret rotation, 45,000 steps, both learning rates: R² about -1, top-1 0.1 to 0.3% (chance). Losses are stable, so the adversarial part settled without learning the rotation. Cause not known: our re-implementation, settings, or the method on these latents. **Do not report vec2vec as a baseline result until the known answer passes.** E019 training (halfA) started 19:13.
- 2026-12-20: User asked for E022 (facts not on the list) rules and a CPU look at vec2vec. E022 rules fixed. **vec2vec:** LeWM latents are close to Gaussian (kurtosis 2.98), so distributions alone barely tell the true rotation from a slightly wrong one (energy distance equal to noise for small turns; random rotations 5x noise). That fits the failure but does not prove the code right; a synthetic test with lopsided clusters is running on the Jetson CPU.
- 2026-12-20: Read 360°-JEPA (2612.22573): one network matched to itself across a known rotation, not alignment of two models. Note for Phase 2 cameras: known camera geometry gives matches for free, so the cross-camera test must say whether geometry is allowed.
- 2026-12-20: ADR-0013 addendum: free pairs (camera geometry, synchronised clocks) must be named in the camera test; measure the encoder's own view change first. Corrected in chat: V-JEPA 2.1 polar score 3.66 was before adaptation, not after a drop.
- 2026-12-20: **E022 failed (0 of 3 scenes).** Off-list facts in LIBERO expert data either hardly vary or are guessable from the list (drawers: list 0.74 to 0.94, latent 0.99). Closest: top drawer, mug turn. Not evidence that latents never help; the data gives little room.
- 2026-12-20: **vec2vec plumbing is fine:** the same networks trained with true pairs learn the rotation (R² 0.98, top-1 98.6% after 1,000 steps). The unpaired training fails even on a lopsided synthetic set (7,000 steps, top-1 0%), where distributions clearly tell rotations apart (energy distance 20x noise). So the problem is the unpaired objective as I implemented it, or too few steps. Not yet a fair statement about vec2vec itself.
- 2026-12-21: User approved running the official vec2vec code (commit 5efb3c0, no licence) unchanged as a cross-check. It is kept outside the project (Jetson `~/jepa_data/external/`); our driver `v2v_official.py` only supplies data and config. Started 08:00 on the synthetic known answer, 50 epochs (7,800 steps), CPU.
- 2026-12-21: Official vec2vec run finished: 50 epochs (7,800 steps) on the synthetic known answer, R² −1.017, top-1 0.001, so it learned nothing. The paper sets a minimum of 80 epochs, so this is not yet a verdict on vec2vec. User approved an 80-epoch run after troubleshooting; an identity-answer test is running first.
- 2026-12-21: **Keep the timm DINOv3 ViT-L.** Compared with Meta's official file (sha256 starts 8aa4cbdd): all 318 timm tensors are bit-identical. Of the 50 official-only tensors, 48 are biases and masks that are all zero, one is the training-only mask token, and one is the position-encoding periods, which Meta stores rounded. Using the rounded values changes our pooled latents by 0.07% (20 LIBERO frames, minimum cosine 1.000000). Not run: Meta's own model code end to end. A wrong-weights explanation for DINOv3's lower E021/E022 scores is ruled out.
- 2026-12-21: **Correction: our vec2vec runs were not a fair test, and no claim about vec2vec may rest on them.** Checked our driver against the official `train.py`: architecture, losses, optimisers, warm-up and normalisation match. Three problems are in how we tested. (1) Training length: the paper uses 1M items a side, so one epoch is about 3,900 steps; ours is 156. Our 50 epochs = 7,800 steps = 2 paper epochs, and the planned 80 epochs = 12,480 steps is about 3, not "the paper's setting". (2) Seeds: the paper keeps the best of several starts; with a fixed 10 epochs, 14/15 seeds worked for related models (e5 to gte) but only 3/15 for unrelated ones (e5 to gtr). We ran one. (3) Our synthetic data is a poor test: 96.6% of its variation is which of 64 near-equidistant clusters a point is in, so pairing clusters wrongly looks almost right to an unpaired method. A random wrong pairing gives R² −0.976, about what we saw. Next proposed: reproduce e5 to gte before judging vec2vec on our latents.
- 2026-12-21: Identity-answer test, 10 epochs: there-and-back cosine 0.03 to 0.90, R² −0.922, top-1 at chance. Extended to 50 epochs (started 14:41).
- 2026-12-21: **vec2vec parked** (user: skip it if it does not serve the main questions). It is only a comparison method. The 80-epoch run and the e5 to gte reproduction are cancelled, and the 50-epoch identity test was stopped early. Until a fair run exists, the paper may cite vec2vec as related work but may not claim that we beat it or that it fails on our latents. Revisit when choosing baselines for the paper.
- 2026-12-21: Searched 2026 papers for worlds where a message must carry more than positions. **Proposed Rope and Granular (DINO-WM data) as the first Phase 2 world**; ADR-0013 revised, not approved. New G1 also requires that the true particle state explains at least 15 points more than centre and angle, so that the missing part is shown to be real shape.
- 2026-12-21: Second revision of ADR-0013 (not approved): **SLIM-style many-object pushing first, Rope second, Granular only as backup**. Reason: colour, shape and count vary by design, unlimited data, close to PushT.
- 2026-12-21: Read vanwayplus/open_solved_jepa (created 2026-12-14, MIT). Unofficial, language to robot, LIBERO 46.7% vs 17.5% for static alignment (120 rollouts per model, 3 per task). Its reversal score can be passed without images according to its issue 6 (not rerun by us). It does not verify the viral claim. Ideas kept: score translated changes, blind-message control, look-alike distractors.
- 2026-12-21: User approved building the many-object world (E024) and testing translated changes (E023); rope and granular download postponed.
- 2026-12-21: **E023 PASS: the frozen zero-match dictionaries also translate changes** over 25 steps (81 to 97, 6/6 both ways). Weaker over 5 steps (42 to 98), mainly the block's angle when the released model sends.
- 2026-12-21: E024 world built and checked (many_world.py; 4,000 scenes plus held-out and look-alike sets). Encoder check queued to start by itself after stage 1 (run_e024.sh).
- 2026-12-21: E024 check validated on fake latents with known answers, after fixing the count reader and adding the count-only guessing level. Real run still queued behind stage 1.
- 2026-12-22: **E019 (halfA/halfB, disjoint 70-demonstration halves, split 7): inconclusive, confounded by weak models.** Zero-match Facts 57/53, Future -7/-128; 1,024 true matches 80/23 and 76/4. Robot Usefulness 71 and 71 (own goal 68.7%/75.7%, zero 50.0%/55.0%, none 3.7%/4.3%); 1,024 matches 76/76. Own-skill check: half-models read block angle at R² 0.61-0.65 (full models 0.92-0.93) and forecast it only 12-23% better than "nothing moves" (full 86-87%), so the Future score's denominator collapses. Not evidence against the dictionary across different data. Same-half two-seed run skipped; "different data, enough of it" to be tested in the many-object world.
- 2026-12-22: **User approved ADR-0013** (Phase 2: many-object world first). Revision 3 added: own-skill gate G0, LeWM + inverse-dynamics loss (SLIM), contact-heavy world tweaks, equal-size same-data vs disjoint-data pairs, look-alike goals with latent + actions messages, robot test only if own-goal success >= 50%.
- 2026-12-22: **E024: G1 failed under the original rule (check 1 gain about 0), but check 1 failed its own known answers (pixels gain 8 / -3; fake everything 0), so it cannot detect colour or shape.** User approved replacement check 1b ("which object is which": read the latent at the object location, predict its colour and shape, against positions alone). First global version failed the pixel known answer and was revised before encoder results. Local version: known answers all correct; **DINOv3 gain 77/74, V-JEPA 2.1 80/74 (rule 15): pass.** Each patch carries what sits there. Next: E025 training plan for the many-object world (ADR-0013 Revision 3).
- 2026-12-22: **E017 part 2: actions do not help extend a dictionary to a new region** (old matches + actions 12/12, median 91; with zero actions 12/12, 91; neighbours only 10/12, 84). Actions from scratch repair the new side but break the old one. CPU attempt was stopped (about 30 h); GPU took 3.4 h.
- 2026-12-22: **World v2 tuned** (bigger bodies, push/graze only, pusher speed 150, pushes 20-50 steps): objects moved 38% -> 60%, windows with motion 25% -> 71%; world tests pass; v1 kept unchanged for E024. Added full-episode recording (every frame and action). **E025 plan written** (not approved): D1/D2 8,000 episodes each, LeWM + inverse-dynamics loss (weight picked on a pilot by own-skill only), M1/M2 same data, M3 separate data, gates G0/G2/G3 before translation tests, about 3 days of Jetson GPU.
- 2026-12-22: **User approved E025.** Data generation started 11:45 on the Jetson CPU (run_e025_data.sh: D1, D2 8,000 episodes each, three 600-episode test sets; about 4.5 KB per frame).
- 2026-12-22: Inverse-dynamics loss added to repro/train_resume.py (env IDM_W; head on encoder latents only, unlike SLIM which also uses predicted latents). Smoke test on 40 episodes OK. Pilot queue (w = 0, 0.1, 1; 15,000 steps each) waits for the data. Literature: H-JEPA, Delta-JEPA, A2-JEPA, Sensorimotor WM, 2610.07540 support inverse dynamics; Social-JEPA (2603.02263, near-linear map between separately trained world models) is withdrawn (incorrect authorship), cite as related, not as evidence.

## 2026-12-22 14:25 — E025: predicted-latent inverse-dynamics switch + pilot 4
- Added `IDM_PRED_W` (default 0 = off) to repro/train_resume.py: the same action-guessing head also reads (latent t, predicted latent t+1), so its gradient reaches the predictor (as SLIM, arXiv 2610.03137, does). Off by default, so pilots 2-3 are unchanged.
- CPU smoke test on smoke.h5 passed with it on (both losses about 1.06 at the start) and off.
- Queued pilot 4 (repro/queue_e025_pilot4.sh): encoder weight 0.1 + predicted weight 0.1, 15,000 steps on D1, seed 5001, after pilots 1-3; expected about 21:05-00:05. The IDM setting for M1 will be picked from all four pilots.

## 2026-12-22 19:30 — E025 G0 check on pilot 1: total fail; models ignore everything that moves
- New script experiments/dictionary/e025_g0.py (G0 read / identity / forecast and G2). Pilot 1 (no IDM, 15,000 steps, final weights): read R2 pusher -0.02, objects -0.08; identity with latent 20% colour / 32% shape (positions only 18/25); forecast skill 0%; true vs shuffled actions 0%. All gates fail.
- Checked it is not a bug: frames and state line up (drawn overlay); latents are not collapsed (effective rank about 40). But 99-100% of latent variance is between scenes, almost none within a scene, for pilot 1 and pilot 2 (IDM 0.1). The model codes "which scene" and ignores the pusher and objects; pred loss 0.007 is low because nothing it encodes moves.
- Pilot 2's IDM loss stayed at 1.00 (= guessing). Pilot 3 (IDM 1) reached 0.79 after one epoch, so some motion information is entering. Pilots 3 and 4 continue; scored when done.
- Likely cause: pieces are about 10 px in a 224 px frame with 14 px patches; PushT's block is much larger.

## 2026-12-22 19:25 — E025 world v3 (pieces about 2x larger); old pilots stopped
- On the user's go-ahead, stopped pilot 3 (IDM 1, about step 6,000) and the pilot-4 queue; they could only tune a world being replaced.
- World v3 = v2 with object radius 45 (was 22) and pusher 30 (was 18), so a piece spans about 3 image patches. Size sweep, 200 scenes each (moved / windows with motion / pixel change): 22/18: 60% / 71% / 1.2%; 35/26: 70% / 71% / 2.2%; 45/30: 74% / 73% / 2.8%; 55/34: 80% / 73% / 3.3%. Chose 45/30 (largest that still leaves room for 6 pieces). World tests pass (1112/1112 colours, 69% moved).
- Data regenerating into ~/jepa_data/datasets/e025v3 (same seeds and sizes). Pilots queued (repro/queue_e025v3_pilot.sh): IDM 0, IDM 1, IDM 1 + predicted-latent 1; 15,000 steps each; the G0/G2 check runs automatically after each.

## 2026-12-22 21:10 — Early check on world v3 pilot 1 (epoch 1) also fails; cause is a shortcut, not piece size
- e025v3 pilot w0, weights after 5,681 steps: read R2 pusher -0.01, objects -0.01; identity 20/35% (positions only 16/27%); forecast 0%; true vs shuffled 0%. Same as world v2.
- Known answer for the check: the strong PushT model (lewm_seed3072) on PushT frames reads agent R2 0.93, block 0.97 with the same reader. The check works.
- Loader is fine: training windows have changing frames (mean change 4-5 per pixel vs 0.6-4 in PushT) and states that move.
- Not the BatchNorm in eval mode: the encoder's own CLS output also has pusher R2 -0.05 and 98% between-scene variance.
- Diagnosis: in PushT every scene looks alike except for positions, so spreading latents across a batch (SIGReg) forces the model to encode positions. In our world every scene has its own colours, shapes and zone layout, so the model can spread latents by coding the scene and keep them constant over time (prediction loss near 0). Bigger pieces do not remove this shortcut.
- Side fix: many_make.py wrote world_version=2 in every file; it now writes MW_VERSION. The e025v3 files are v3 (generated with MW_VERSION=3, RO 45) despite the label.

## 2026-12-22 21:02 — Fix for the scene shortcut: same-scene batches
- repro/train_resume.py: new switch SCENE_GROUP=G (off by default). Each training batch is (batch / G) scenes x G windows from each, so coding "which scene" cannot separate most windows in a batch; only positions and motion can. Validation batches unchanged. CPU smoke test on smoke.h5 passed (2 x 4 at batch 8).
- Stopped the plain v3 pilot queue (pilot w0 at about step 7,000).
- Queued repro/queue_e025v3sg_pilot.sh: G = 16 (8 scenes x 16 windows), pilots IDM 0 and IDM 1, 15,000 steps each on e025v3/D1, seed 5001. Early G0 on the first pilot's epoch-1 weights (about 22:15), full G0/G2 after each (about 00:05 and 03:05).

## 2026-12-22 23:20 — Early check, same-scene batches (pilot A, epoch 1): still fails
- e025v3 pilot sg_w0 after 5,681 steps: read R2 pusher 0.03, objects 0.02 (map 0.09); identity 19/28% (positions only 16/27%); forecast far worse than "nothing moves" (predicted latents drift off); true vs shuffled 0%.
- Reference: the PushT model lewm_seed3072 after its first epoch (about 15,000 steps) already reads agent R2 0.95, block 0.93 with the same reader. So "too early" does not explain our result.
- Pilot A continues to 15,000 steps (check about 00:05); pilot B (IDM 1) queued after it.

## 2026-12-23 00:10 — Pilot A (v3, 8 scenes x 16 per batch, no IDM) at 15,000 steps: fails, small gains
- Read R2: pusher 0.01, objects sorted 0.07, object map 0.23 (0.09 at epoch 1). Identity 18/27% (positions only 16/27%). Forecast through the read-out: objects -6%, pusher +1%. In latent space the forecast beats "nothing moves" by 23% and true actions beat shuffled by 22% (first sign of action use; earlier pilots 0%).
- Reading: the shortcut is weakened but not removed; the pusher, the thing actions move directly, is still invisible. Pilot B (one scene per batch + IDM 1) started automatically after the check.
- Pilot B as approved (one scene x 128 per batch) is impossible: a 120-frame scene has about 105 training windows. Ran the closest version instead: 2 scenes x 64 windows per batch + IDM 1 (e025v3_pilot_sg64_w1), started 00:10, check about 03:15.

## 2026-12-23 00:20 — Automatic decision chain after pilot B (rules fixed before its result)
- repro/e025_after_b.sh waits for pilot B's G0 check, then decides on read R2 = min(pusher, objects):
  - PASS (all gates, or read R2 >= 0.5): M1 with pilot B's recipe (2 scenes x 64 per batch + IDM 1), 100,000 steps on e025v3/D1, seed 5001 (about 20 h), then G0 on M1. M2/M3 wait for review.
  - FAIL (read R2 < 0.5): diagnostic pilot on plain world v4 (same 4 pieces and zones in every scene; only positions differ) with the PushT recipe (mixed batches, no IDM), 15,000 steps, then G0. v4 read R2 >= 0.5 -> scene variety is the obstacle; < 0.5 -> the model or the rendering is the obstacle (-> GOLeWM). Next step needs review either way.
- World v4 added to many_world.py (MW_VERSION=4); v3 unchanged (world tests give the same numbers). v4 data (D1 8,000 scenes, test_main 600) generating now on the CPU so the FAIL branch can start at once.

## 2026-12-23 06:20 — Pilot B and the plain-world pilot
- Pilot B (v3, 2 scenes x 64 per batch, IDM 1, 15,000 steps): read R2 pusher 0.99, objects 0.10 (map 0.10); identity 21/33% (positions only 16/27%); pusher forecast beats "nothing moves" by 92%, true vs shuffled actions 96% lower error; objects forecast 5%. Verdict by the chain's rule: FAIL (min read R2 0.097).
- Plain world v4 (same pieces and zones in every scene; PushT recipe: mixed batches, no IDM, 15,000 steps): read R2 pusher 0.31, objects 0.58 (map 0.76); object forecast 24% better than "nothing moves"; true vs shuffled 37% (G2 pass). Identity is not meaningful in v4 (pieces identical in every scene). By the pre-written rule (min >= 0.5) this is below the line (0.31), but objects are far more visible than in v3 under the same recipe (about 0).
- Reading: (1) the action-guessing task fixes what the actions move directly (the pusher); (2) scene variety is a large part of why objects stay invisible; (3) neither alone makes objects readable in v3. Jetson GPU idle from 06:19; next step needs review.

## 2026-12-23 06:45 — Confound in pilot B; multi-step action guessing; pilots C and D
- Confound: pilot B changed two things vs pilot A (8x16 -> 2x64 batches, and IDM 0 -> 1). Which one made the pusher visible is not known. Pilot D (mixed batches + IDM 1) separates them.
- Literature check: JEPA-type learners ignore distractors that change every step but fail when the distractor is static (arXiv 2211.10831), which matches "scene identity is constant within a scene". Multi-step inverse models (AC-State, arXiv 2207.08229) keep the agent-controllable state, which includes objects the agent pushes; Levine et al. (RLJ 2024, arXiv 2403.11940) show multi-step inverse alone can fail and needs a forward model too; LeWM's prediction loss supplies that. Object-level masking (C-JEPA, arXiv 2602.11389) is the object-centric alternative.
- repro/train_resume.py: switch IDM_LONG_W (default 0): heads for k = 2 and 3 guess the first action block from (latent t, latent t+k). Limit: training windows are 4 latents, so k <= 3 (15 frames). CPU smoke test passed. e025_g0.py now also drops idm_long.* weights.
- Queued (repro/queue_e025_long.sh): C = 2x64 + IDM 1 + multi-step 1 (started 06:42, check about 09:45); D = mixed batches + IDM 1 (about 09:45-12:50).

## 2026-12-23 07:30 — Nonlinear reader check; pilot E queued conditionally
- experiments/dictionary/e025_probe.py: linear vs MLP (512-512) reader, same split. R2 (linear / MLP):
  pilot B (2x64 + IDM 1): pusher 0.99 / 1.00; objects 0.09 / -0.37; map 0.09 / -0.20.
  pilot A (8x16, no IDM): pusher -0.01 / -0.48; objects 0.06 / -0.33; map 0.23 / -0.14.
  plain world v4: pusher 0.32 / 0.00; objects 0.57 / 0.54; map 0.76 / 0.65 (MLP works where the information exists).
  Reading: objects are absent from the v3 latents, not hidden in a nonlinear form. The MLP is never better than linear here (it overfits), so the linear reader in G0 is not the bottleneck.
- repro/queue_e025_e.sh: pilot E (2x64 batches, no IDM) runs after pilots C and D only if pilot D's pusher read R2 < 0.5.

## 2026-12-23 08:25 — Pilot C early check; switch to within-scene SIGReg (pilot F)
- Pilot C (2x64 + IDM 1 + multi-step IDM 1, k = 2, 3) after one epoch: pusher 0.98, objects 0.10, map 0.09; identity 19/32%; pusher forecast +86%, objects +4%. Objects identical to pilot B: the 3-step task is solved from the pusher. On the user's instruction to act on the risk now, pilot C was stopped (about step 6,500).
- New switch WS_SIGREG_W in repro/train_resume.py (needs SCENE_GROUP): inside each batch, subtract each scene's mean latent and apply LeWM's Gaussian regulariser (SIGReg) to the remainder, weight 0.09 (same as LeWM's own). This targets the diagnosed cause directly: the latent must spread along what changes within a scene, so "which scene" alone no longer satisfies the regulariser. Expected side effect: less room for scene-constant content (zone colours); object colour moves with the object, so identity should survive. Stage name is "fit" in this trainer (first smoke test did not apply the loss; fixed, then passed: within-scene SIGReg 2.69 at start).
- Pilot F = pilot B + within-scene SIGReg 0.09 (one change vs B). Started 08:25; early check about 09:40, final about 11:30. Pilot D (mixed + IDM 1) follows, about 11:30-14:35; pilot E rule unchanged.

## 2026-12-23 10:15 — Pilot F (B + within-scene SIGReg 0.09) stopped after epoch-1 check
- Epoch 1: pusher R² 0.30 (B/C at the same point: 0.98), objects 0.02, map 0.03; identity 16/27%; pusher forecast +2%, true vs shuffled 26%. All gates fail.
- Within-scene spreading hurt the pusher and did not bring objects in. Stopped training (pid 698528) to save ~2 h; queue proceeds to pilot D (mixed batches + IDM 1), then E if D's pusher < 0.5.

## 2026-12-23 11:30 — Deep diagnostic: why v3 latents carry no object positions (e025_diag.py, results/e025/diag_*.json)
- Objects move plenty in BOTH worlds: 86% of training windows have an object moving >5 px, median 44 px (v3) / 44 px (v4). Not SLIM's case (1.1 px). "Objects are static" is ruled out.
- Positions are easy in pixels in both worlds: linear read of the 8x8 object map from 32x32 grey pixels 0.75 (v3) / 0.77 (v4).
- Latent object map: v4 plain 0.76; v3 pilot B 0.09; v3 random untrained encoder 0.04.
- What v3 latents DO hold: object count 0.84 (B) / 0.89 (A) / 0.91 (random), colour counts 0.28 / 0.19 / 0.68. These are whole-image "what is in the scene" stats that even a random net gives for free.
- Only world difference: in v3 the scene contents vary (3-6 pieces, colours, shapes, zones); in v4 they are fixed, so positions are the ONLY thing that tells scenes apart.
- Reading: the JEPA loss never forces anything to be encoded (ignoring a piece costs zero prediction error); the encoder keeps the cheapest features that satisfy SIGReg's spread + any extra task (IDM -> pusher). In v3 "what's in the scene" is cheaper than "where" and suppresses it (feature suppression, Chen et al. 2011.02803; Robinson et al. 2106.11230). Zones: drawn correctly (overlay checked), but pale; not decodable even from grey pixels.

## 2026-12-23 13:25 — Option 1 and 2 queued, pre-registered
- Extra check: untrained encoder on v4 reads the object map at 0.08 (trained 0.76), so v4's object signal is learned, not free from the architecture.
- Pilot G (queue_e025_g.sh): v4 world + B recipe (2x64 batches, IDM 1). Pusher >=.85 & objects >=.5 -> diagnosis confirmed; objects <.5 -> IDM itself suppresses objects.
- New switch PATCH_W (train_resume.py): a small decoder must redraw the layer-normed, detached last-layer patch tokens of frame t from the latent z_t, and of frame t+1 from the predicted latent. Decoder dropped at eval (g0/diag/probe drop "pdec."). CPU smoke: losses 0.999/0.998 at step 1, eval load ok.
- Pilot H (queue_e025_h.sh, after G): v3 + B recipe + PATCH_W=1 (one change vs B). Objects >=.5 -> fix found; low -> single latent is the bottleneck (next: pooled patch tokens or pixel decoder).
- Order: D (running) -> E if D pusher <.5 -> G -> H.

## 2026-12-23 16:15 — Pilot D result; pilot G early check
- Pilot D (v3, mixed batches + IDM 1): pusher 0.988, objects 0.139, map 0.153; pusher forecast +92%. Same as B (0.99/0.10/0.10) -> the action-guessing task alone explains the pusher; same-scene batches add nothing. Pilot E skipped by the pre-written rule.
- Pilot G epoch 1 (v4 + 2x64 + IDM 1): pusher 0.92, objects 0.28, map 0.40. Same-epoch v4 plain (rerun of G0 on its epoch-1 weights): pusher 0.27, objects 0.57, map 0.77.
  So adding the B recipe gains the pusher but roughly halves object readability at epoch 1. Points to the "IDM itself suppresses objects" branch; final at ~17:15 decides.
  (G's epoch-1 forecast skills are wildly negative, -31 objects / -2 pusher; treat as an early-training artefact until the final check.)

## 2026-12-23 16:45 — Research-backed fixes; pilot I queued; GOLeWM read
- Negative forecast in G's epoch 1: v4 plain also had latent forecast skill -2.2 at epoch 1 and recovered (+24% objects at final). v3 runs were positive at epoch 1. Treated as v4 early-training; re-check at G final.
- Literature: AC-MTM (arXiv 2608.17542) reports inverse-dynamics methods under-encode weakly controlled variables (PushT block angle R2 0.51 vs 0.79 SIGReg) -> consistent with pilot G.
- New switch CF_SPLIT=C (+CF_ADV_W), after CF-JEPA (arXiv 2610.00727): all IDM heads read dims :C only; an adversary with gradient reversal guesses the action from dims C: so they carry no action info. Deviation: one shared predictor (paper: action-free predictor for the other part). CPU smoke ok (idm in 256 = 2x128, adversary in 128 = 2x64; losses ~1.03; eval load ok, drops "cf_adv.").
- Pilot I (queue_e025_i.sh, after H): v3 + B recipe + CF_SPLIT=128, adversary 1. Pre-registered: objects >=.5 with pusher >=.85 -> split stops the crowding-out; low -> go to GOLeWM.
- GOLeWM (arXiv 2611.41536, github JunkyByte/GOLeWM, MIT, commit aaa800c 2026-12-18): same stack as ours (stable-pretraining 0.1.7 vs our 0.1.8, stable-worldmodel 0.1.1 same), same pusht data keys, so our e025 h5 files should load. CNN + slot attention encoder (PushT config: 3 slots, 128-d, 192 px), slot transformer -> one 192-d global latent with SIGReg 0.09, plus a slot predictor and a small slot contrast term. For our scenes: about 8 slots (pusher + up to 6 pieces + background). Estimate: about half a day to adapt (slots, our dataset, an eval adapter so e025_g0 reads the global latent), then CPU smoke. Code read only, not run.

## 2026-12-23 17:00 — GOLeWM adapted; pilot J queued
- Copied GOLeWM (aaa800c) to Jetson ~/projects/golewm; added config/train/data/e025v3.yaml (pusht config, name e025v3/D1.h5). 8 slots (pusher + up to 6 pieces + background). Runs in ~/venvs/jepa unchanged.
- CPU smoke (smoke.h5, 3 steps, batch 8): ok, all parameters get gradients.
- e025_g0 / e025_diag: E025_GOLEWM=1 adds golewm to the path, resizes frames to 192 px after normalising (as its transform), and uses predict_global for forecasts.
- End-to-end G0 on the 3-step smoke model (essentially untrained): pusher 0.71, objects 0.24, map 0.46, identity with latent colour 64% / shape 38%. Untrained LeWM: 0.01 / 0.02 / 0.04. Slot architecture keeps position information by construction. Forecasts meaningless at 3 steps (expected).
- Pilot J (queue_e025_j.sh, after I): GOLeWM on e025v3/D1, seed 5001, 15k steps, their recipe (no IDM), encoder compile off. Pre-registered: objects >=.5 -> slots close the object gap; both >=.85 -> passes G0a; low -> check slot masks.

## 2026-12-23 17:15 — Pilot G final
- v4 + 2x64 + IDM 1: pusher 0.99, objects 0.30, map 0.41; identity 29%; forecasts recovered (latent +72%, pusher +90%, objects -4%); G2 objects 19%.
- v4 plain final: pusher 0.31, objects 0.58, map 0.76. Pre-registered branch: "IDM itself suppresses objects" -> confirmed (objects about halved, even in the world where they were easy).
- The negative epoch-1 forecasts were early-training noise (now positive), as v4 plain showed.

## 2026-12-23 18:40 — Pilot H stopped, GOLeWM (J) moved ahead
- H (B + per-patch loss) at epoch 1: pusher 0.37, objects 0.07, map 0.07 — no better than B (0.10/0.10). User approved reordering.
- Stopped H by PID. Now running J (GOLeWM, 8 slots, 15k steps, queue_e025_j2.sh); I (CF split) follows (queue_e025_i2.sh). H can be re-run later if needed.

## 2026-12-23 23:00 — GOLeWM troubleshooting: slots vs summary, positive control
- J epoch 1, combined 192-d summary: pusher 0.12, objects 0.21, map 0.25. Concatenated slots: pusher 0.83, map 0.48, count 0.95, colour 0.91 (e025_diag.py E025_VIEW=slots).
- New order-free reader e025_slotpos.py (mask centre per slot, Hungarian match, held-out scenes). J epoch 1: objects median err 95 px, 16% found within 40 px; slots not yet on objects.
- Positive control: published GOLeWM-pusht-4slots-s3072 (HF JunkyByte/GOLeWM, weights_only load, config targets identical to ours) on PushT frames (last 400 train episodes): pusher 2 px / 100% found, block 22 px / 99.5% found. Our pipeline and reader reproduce their slots. A ~95% background slot is normal.
- So J's weak epoch 1 is training length or our world, not our setup. Final readers queued after J.

## 2026-12-24 05:10 — J and I final; slot masks diagnosed
- J final (epoch 3, 15k steps): summary pusher 0.11 / objects 0.21 / map 0.25; slots pusher 0.83 / map 0.44; mask centres: objects 96 px, 16% found — flat from epoch 1. Fails all gates.
- I final (CF split 128): pusher 0.95, objects 0.11, map 0.11; pusher forecast +87%. Same as B: the split + adversary does not bring objects back.
- Resolution hypothesis refuted: mask grid is 96x96 (objects span several cells).
- Mask pictures (J): slots split by FEATURE (edges / shape type / object-vs-background), not by instance: every slot touches many objects. PushT control: slots = agent, block, block parts, background.
- GOLeWM's four benchmarks have at most ~2 moving things; our 3-6 object scenes are outside what it was shown on. Its repo has a built-in RGB reconstruction loss (off by default; used by its OC-RGB baseline) — the classic pressure that makes slots bind instances (Slot Attention, CLEVR).
- Proposed pilot K: GOLeWM + loss.rgb_recon.enabled=true (one change), 8 slots, v3. Pre-registered epoch-1 rule: objects found <=40 px >=50% -> continue to full gates; 16-30% -> reconstruction does not fix binding, move to pretrained features (DINO-style); in between -> run to the end.

## 2026-12-24 08:30 — Route 3: frozen pretrained encoders (user: "just do it" if best for the question)
- Question being answered: gate G0 for Phase 2 — can each model, on its own, see the objects (positions, which is which) and forecast them? Prerequisite for the five communication questions in the many-object world. Pilots A-K failed it by learning objects from scratch.
- Route: FE-D = frozen DINOv3 ViT-L, FE-V = frozen V-JEPA 2.1 ViT-L (E024: both pass the which-object check). 8x8 patch grid, PCA to 64 channels (fit on D1), latent 4096; trained predictor (6-layer transformer, 10.9M params, history 3, 20k steps, seed 5001) on every 5th frame of 4000 D1 episodes. Two different encoders = separately trained models by construction.
- Scored by unchanged e025_g0.py gates (E025_FE mode reads precomputed test_main latents).
- Pre-registered: G0a/G0b test the frozen latent itself, G0c/G2 test the predictor.
  * G0a fails (<0.85) -> 8x8 pooling / 64-ch PCA loses position: retry 16x16 grid before anything else.
  * G0a+G0b pass, G0c/G2 fail -> predictor problem: train longer / bigger, latent stays.
  * All pass for both -> Phase 2 dictionary tests (Facts with which-object-is-which) can start on FE-D <-> FE-V.
- Pilot K (GOLeWM + reconstruction) keeps running as the from-scratch comparison; its gate is now G0 on the slots, mask centres only explain.
- 2026-12-24 08:50: Pilot K stopped (user OK) to give route 3 the GPU; it only matters if route 3 fails, restart then.

## 2026-12-24 — G0 v2 readers; two old gates were not passable
- Model D (DINOv3, 64 PCA ch), old G0: pusher .827, map .927, sorted .244, identity 23/71%; object forecast skill 67%, true vs shuffled 65% (both pass). Local reads: shape 99.8%, colour 76%; colour rises to 97% with 256 channels. Switched to 256; pilot V at 64 stopped.
- Known answers for the MLP readers. Fit on 420 test scenes: even the true state failed (sorted .20, map .47, identity 20/40%). Refit on 3,600 D1 scenes, scored on all 600 test scenes: true state pusher 1.00, map .98, sorted .62, whole-vector identity 64/84%; perfect grid pusher 1.00, map .995, sorted .74, local identity 100/100% (local identity measured with the 420-scene version); noise about 0.
- So "sorted list >= .85" and "whole-latent identity >= 90%" could not be passed even with perfect information, at least with these MLP readers. Past failures on those two gates (pilots A-J) are not evidence by themselves. The old readers were a ridge (sorted) and the same-size MLP on 420 scenes (identity).
- Gate change, fixed BEFORE the 256-channel result: G0a = min(pusher, object map) >= .85. G0b = local identity >= 90%, valid for spatial latents only. G0c, G2 unchanged. The map is coarse (64 px cells); fine position needs its own check before Phase 2.
- Re-scoring B, J and D64 with v2.

## 2026-12-24 12:20 — Model D (DINOv3, 256 ch, D1) passes all four G0 v2 gates; first model to do so
- D256: pusher .994, map .973, identity 97/100%, object-map forecast skill 75%, true vs shuffled 71%. One seed.
- D64, same readers: .996, .974, 85/100%, 78%, 76% (fails colour only).
- Valid comparisons for from-scratch models: B map .23, forecast 8%, true vs shuffled 26%; J map .30, forecast 2%, 4%. Both still fail; their whole-latent identity scores (21/36, 47/39) are not gateable (true state 64/84).
- Open: sorted-list forecast skill only .20 (that reader is weak: perfect state .62), so fine object position and its forecast are NOT established. Check before the Phase 2 Facts test.
- V-JEPA 256 on D1 encoding since 12:19. Proposed, awaiting user: V on D2 (D1 and D2: 8,000 episodes each, no shared start scenes) for the different-data pair.
- Novelty search (2 queries, summaries only): no translation between separately trained world models with different encoders found; to read in full: Perception Stitching 2406.19971, DUET-DINO 2609.10506, Vision Wormhole 2602.15382.

## 2026-12-24 — Fine-position check, V on D2, repeat seeds
- New e025_finepos.py: detector locates every object from the 8x8 latent (count not given). Known answers: perfect grid F1 1.00, 0.08 px; noise F1 .06: valid. Fixed before model results: F1 at 16 px >= .85; forecast skill >= .60; true vs shuffled >= .30.
- queue_e025_next.sh (user approved V on D2 if V on D1 comes out as expected = all four G0 v2 gates pass; otherwise skipped). V-D2 has its own PCA, action scaling and readers from D2. Then repeat seeds 5002 and 5003 for the predictors. Encoders are frozen, so seeds vary the predictor only.

## 2026-12-24 13:14 — Model D (256 ch, seed 5001) passes the fine-position check
- Now: F1 at 16 px 1.00, median error 1.2 px (600 unseen test scenes). The 8x8 grid is fine enough; no 16x16 needed. The weak sorted-list score was the reader.
- 5-step forecast, 8,119 moving objects: skill 71% (ceiling from the real future latent 99.7%), true vs shuffled 69%. Within 16 px: forecast 59%, nothing moves 20%, shuffled 23%, ceiling 99.9%. Median error 13.0 px vs 42.7 (nothing moves).
- The remaining error is the predictor's, not the latent's or the reader's.
- Framing (told user): D is a latent world model on a frozen DINOv3 encoder, not a pure JEPA. Phase 2 must include a per-patch linear baseline, message-size cuts, and different cameras (same-camera grids line up and may make translation too easy).

## 2026-12-24 — Small-message test on model D (user approved)
- Sizes per frame: full latent 32.8 KB; frame as PNG 5.6 KB, WebP quality 50 1.5 KB (medians, 200 test frames). A message larger than the image has no bandwidth case.
- fe_msg.py: learned compressor at 512 B and 1,024 B against WebP images of <= 512 / 1,024 / 1,536 B re-encoded by D's encoder. Readers and predictor frozen from the full latent.
- Fixed before results: a message passes if pusher and F1 at 16 px >= .85, colour and shape >= .90, forecast skill >= .60, true vs shuffled >= .30. A bandwidth claim also needs the latent to pass where an equal-size image fails, or to beat it clearly.

## 2026-12-24 — E026 rules: first D <-> V translation (both trained on D1); user delegated decisions on this work
- Runs only if V passes G0 v2. Same-camera, same-spot patches. Dictionaries from 4 to 1,024 matched frames (linear per patch; 3 draws at 4/16/64) and a nonlinear 3x3-neighbourhood map (1,024 / 3,600). Scored on 3,600 frames from 600 unseen scenes with the receiver's own frozen readers and predictor.
- Fixed before results: score = 100 x (message - constant message) / (receiver's own latent - constant message). Facts = lowest of pusher, F1 at 16 px, colour, shape; Future = forecast skill. Pass >= 80 each (ADR-0011 mark). Wrong-pairs control must stay near the floor.
- Reading: linear passes with <= 64 matches -> same-camera translation is easy; claim nothing from it, move to different cameras and zero matches. Linear fails, nonlinear passes -> encoders differ nonlinearly. Both fail -> find which fact is lost.

## 2026-12-24 15:09 — Small-message result on D: learned 512 B and 1,024 B pass; WebP up to 1,536 B fails
- Columns: pusher / F1 at 16 px / colour / shape / forecast skill / true vs shuffled.
- Full 32.8 KB: .994 / 1.00 / .972 / .999 / .723 / .695. Learned 1,024 B: .991 / .997 / .929 / .996 / .690 / .663. Learned 512 B: .991 / .979 / .912 / .995 / .645 / .622 (narrow).
- WebP 1,536 B: .877 / .999 / .896 / .964 / .432 / .388. 1,024 B: .860 / .999 / .893 / .961 / .404 / .358. 512 B: .836 / .998 / .882 / .945 / .334 / .289.
- The rule fixed beforehand is met. NOT yet a paper claim: the compressor was trained on this world and to rebuild D's latent, while WebP is generic and its re-encoded latents are out of distribution for readers and predictor fitted on clean latents. Facts are nearly tied (colour .893-.896 vs .90); the gap is mostly in forecasting.
- Needed before claiming: a fair image baseline (a restorer trained on WebP latents -> clean latents, same data and training budget), a second compressor seed, intervals over scenes. Proposed, not started.

## 2026-12-24 15:25 — Fair image baseline for the small-message test (user approved)
- Checked: WebP latents are far from what D's readers and predictor were fitted on (512 B: correlation .19 with the clean latent, spread 4x too large, worst in the small PCA channels; frames are aligned, shifting by one frame lowers the match). So the first WebP comparison was unfair to the image, as suspected.
- queue_msgfair.sh, after E026: all 96k D1 frames as WebP <= 512 / 1,024 B, re-encoded; clean-up network (6.5M parameters, as the compressor; same frames, 15k steps, batch, learning rate) from WebP latent to clean latent; compressor seed 1 at both sizes; everything re-scored with the same readers and marks, with per-object errors saved for paired intervals over the 600 scenes.
- Fixed before results, per size: CLAIM the bandwidth advantage if the learned message passes all marks in both seeds AND beats the cleaned image on forecast skill by >= 5 points with a paired 95% interval above 0 in both seeds. DROP it if the cleaned image passes all marks and is within 5 points. Anything else: report the numbers, claim no advantage at that size.

## 2026-12-24 15:23 — Model V (V-JEPA 2.1, 256 ch, D1, seed 5001) passes all four G0 v2 gates
- pusher .995, map .983, identity 100/100%, object-map forecast skill 82%, true vs shuffled 79% (D: .994, .973, 97/100, 75, 71). One seed; fine position still running. E026 and V on D2 started automatically, as set beforehand.

## 2026-12-24 15:30 — Model V passes the fine-position check
- Now: F1 at 16 px 1.00, median 0.8 px. Forecast on 8,119 moving objects: skill 82%, true vs shuffled 80%; within 16 px: forecast 70%, nothing moves 20%, shuffled 23%; median 10.0 px vs 42.6. D: 71%, 69%, 59%, 13.0 px. V on D2 started 15:30.

## 2026-12-24 16:02 — E026 result: D <-> V translation works with 256-1,024+ matched frames, not with <= 64
Raw = pusher / F1 at 16 px / colour / shape / forecast skill. Scores by the rule fixed beforehand (Facts, Future; pass 80).
- D->V: own latent .996/1.00/.998/.999/.821. Linear 64: Facts 27-35, Future 39-44. Linear 256: 92, 85. Linear 1,024: 93, 86 (raw forecast .576). MLP 1,024: 94, 92 (.676). MLP 3,600: 95, 97 (.771).
- V->D: own latent .994/1.00/.972/.999/.723. Linear 64: -17 to 7, 48-53. Linear 256: 73, 87. Linear 1,024: 80, 89 (.555; Facts only just at the mark). MLP 1,024: 98, 91 (.588). MLP 3,600: 98, 99 (.701).
- Controls at floor: wrong pairs Facts -65/-34, Future 0/-2; untranslated -41/-40, 16/13.
- FLAW in the rule: the constant-message forecast is worse than "nothing moves" (-.97 / -.81), which inflates Future. Against "nothing moves" (raw skill / receiver's own): linear 1,024 = 70 / 77 (below 80), MLP 1,024 = 82 / 81, MLP 3,600 = 94 / 97. Report both; use "nothing moves" as the floor from now on (stricter).
- With <= 64 matches almost everything transfers except the pusher (and so the forecast): F1 .97-.99, colour .91-.98, shape .99+. Untested guess: the pusher fills one patch per frame, so 64 frames give only about 64 examples of it.
- Reading: not the "trivially easy" branch as written (linear needs > 64 matches), nor a clean "linear fails". The encoders are close to linearly related at the same camera; the nonlinear map adds most on forecasts. Not a real-dictionary claim: same camera, same D1 training scenes, exact same frames as matches, one seed.

## 2026-12-24 16:15 — E027: different-camera V (user approved) and the different-data translation; rules fixed before results
- Camera: turned 30 deg, tilted 35 deg, whole table visible. The world is flat, so this is exactly a homography of the top-down frame (fe_view.py; checked on 4 frames: all object centres land right). Only the camera changes: same V encoder, D1 scenes, predictor, budget; own PCA. Perfect 8x8 grid in this view: F1 at 16 table-px .982, so the readers are valid. Positions are read in the model's own camera, distances measured back on the table.
- Matches: 14,400 shared moments (3,600 scenes x 4) from D1 scenes no model trained on (fe_pool.py). Both robots see the same moments.
- Translators: same-spot linear / MLP (cannot move information between spots); mix and attention (must discover the camera change); "told" = given the true camera geometry (upper reference). Controls: constant, untranslated, wrong pairs. Sizes 64-14,400.
- The different-camera and D2 models must first pass all four G0 v2 gates and all three fine-position gates, else no translation.
- Score: Facts as in E026; Future = forecast skill / receiver's own (floor = nothing moves). Pass: both >= 80 in both directions.
- Reading, camera: same-spot passes -> camera change too weak, use a stronger one. Mix or attention passes with <= 3,600 -> a dictionary across cameras can be learned from matches. Passes only with 14,400 -> works, but too many matches. Only "told" passes -> meanings translate, the camera change is not found: estimate geometry first. "Told" also fails -> find which fact is lost.
- Reading, different data: compare with D <-> V on the same pool. Within 5 points -> different training scenes cost little (expected: encoders are frozen, only PCA and predictor differ, easier than E019). Bigger drop -> look at which fact.
- queue_e027.sh replaces queue_e025_next.sh; repeat seeds moved to the end.

## 2026-12-24 16:35 — INTACT update read (arXiv v2 of 3 Dec 2026, repo, project page; SADL README)
- Latent unchanged: one 192-number vector per frame (ViT-Tiny/14), 384 B at 16 bits. Trained from scratch with action losses. Effective rank about 90 of 192 after 5 epochs; higher rank does not mean better control.
- Appendix "Gauge controls": an action head run on ANOTHER run's encoder through a linear map, closed-loop success 87.92% (seeds, waypoint INTACT), 75.67% (LeWM encoder), 77.92% matched vs 9.38% shuffled pairs; with 4 / 16 / 64 calibration EPISODES 31.50 / 66.00 / 76.92%. INTACT encoder + LeWM run's action head 5.50%: alignment reuses a trained skill, cannot create one.
- For us: same-camera linear alignment is prior art, including with few examples and closed loop. E026 is therefore a reproduction-type result, extended to different frozen encoders and many objects. Our claim must rest on different cameras, different data, many objects, small messages. INTACT is a baseline for Usefulness / Listening.

## 2026-12-24 19:50 — E028: robot test in the many-object world (user approved); step 1 rules fixed before results
- many_robot.py: scenes replayed exactly (states and frames identical to the stored data). From one start, two goals: 25 steps later a different single piece was pushed 40-160 px by the scripted policy, the others moved < 10 px. Robot gets only the goal LATENT; plans with its own predictor (CEM: 128 samples, 5 rounds, 16 elites, 5 blocks ahead, one held action per block, replans every block), 50 steps. Success: at any step every piece within 20 px of its goal place.
- Tuning / development tasks: D1 scenes 4000+ (24 tasks). Final: 100 tasks from test_main scenes.
- Known answers on dev: recorded actions 100%, random 0%, true-simulator planner 83% (18 tasks).
- Step 1 (own goal, before any message). True-simulator planner must reach >= 80% on the test tasks, else the task or planner is at fault. A model is READY for messages if own goal >= 60%, own minus no-message >= 40 points, and when given goal 2 it reaches goal 2 and not goal 1 (goal 1 <= 20%). Own 30-60%: predictor or planner limits it -> try more samples, then a predictor trained on all 8,000 episodes. Own < 30%: this planning setup does not work; compare imagined and real outcomes before changing anything.
- queue_e028.sh runs after E027 and before the repeat seeds.

## 2026-12-24 19:46 — Fair image test: bandwidth claim DROPPED at 512 B and 1,024 B
- Pusher / F1 / colour / shape / forecast skill. Cleaned image 512 B: .993 / 1.00 / .982 / .997 / .711. Cleaned 1,024 B: .993 / 1.00 / .984 / .998 / .720. Learned 512 B: seed 0 .991 / .979 / .912 / .995 / .645; seed 1 .991 / .986 / .918 / .996 / .674. Learned 1,024 B: .690 and .683 forecast, colour .929 / .931. Full latent .723.
- Learned minus cleaned image, forecast skill points, paired 95% over scenes: 512 B -6.6 (-8.7, -4.5) and -3.7 (-5.7, -1.8); 1,024 B -3.0 (-4.6, -1.3) and -3.7 (-5.6, -1.7). The image is better at both sizes in both seeds, also on colour.
- So the 15:09 result (latent beats equal-size image) came from unfamiliar input, not from the message. The compressor's variance kept was higher than the clean-up network's (.82 vs .71), yet it forecast worse: variance kept is not a good stand-in for usefulness.
- Limits: flat, clean drawings compress unusually well; receiver re-encodes the image with its own large encoder plus a network trained on 96k frames. Real photos untested.
- Consequence: "send a small image, receiver re-encodes" is now a required baseline in every communication test (camera, robot). It needs no dictionary when both cameras match.

## 2026-12-24 20:35 — E027 part 1: different training data. V on D2 passes all gates; D <-> V(D2) translation passes from 3,600 matches
- V on D2 (seed 5001): pusher .995, map .982, identity 100/100; fine F1 1.00 (0.8 px), forecast skill 82%, true vs shuffled 80%.
- Facts / Future (stricter floor), D->V2 and V2->D. MLP: 1,024 = 94/79 and 98/79 (just below); 3,600 = 95/92 and 98/94 PASS; 14,400 = 96/94 and 99/96. Linear stops improving at 1,024: 92/68 and 80-81/77, still 68 and 77 with 14,400: a real nonlinear gap, not a lack of matches.
- 64 matches: MLP already 80 and 83 on Facts (pusher 86, 83), Future 28 and 5. Few matches hurt the forecast, not the reading.
- Controls at or below floor (wrong pairs Facts -11, -1; Future -117, -125).
- Against E026 at 3,600 (94/97 Future, 95/98 Facts): within 3 points. Same-pool reference still to come in this queue.
- Weak evidence for "different experience": the encoders are frozen, so D2 changes only the PCA and the predictor. E019's question (encoders trained on different data) stays open.
- E028: true-simulator planner solves 84% of the 100 test tasks (rule >= 80%): the robot test is valid.
- Different-camera V started 20:35.

## 2026-12-24 21:00 — E028 step 2 (user approved): messages about IMAGINED goals; rules fixed before any model result
- Design flaw found and fixed: from the same start the sender could just send its actions. Now the receiver's pusher starts elsewhere (> 120 px away, pieces and goals unchanged). Copying the actions on dev: 6%. True-simulator planner on dev (16 tasks): 69% in 50 steps, 75% in 75 steps -> time limit 75 steps. Its test score is reported; >= 70% needed (lower than step 1 because Usefulness is relative to the receiver's own goal).
- The sender has a plan and imagines its result with its own predictor (5 steps ahead); it sends that latent through a dictionary fitted on 3,600 shared moments. 100 tasks from test_main.
- Conditions: own (receiver's latent of the real goal picture = also the "send the goal picture" baseline, uncompressed); none; replay (copy actions); image_plan (receiver gets the sender's full-quality pictures AND actions and imagines the goal itself); imag_mlp; real_mlp (sender's latent of the real goal picture); imag2_mlp (goal 2, for Listening); imag_linear (INTACT-style linear map).
- Usefulness = 100 x (message - none) / (own - none), pass >= 80. Listening = 100 x (goal-2 success when sent goal 2) / own, pass >= 80, and goal 1 <= 20%.
- Is a latent message worth it? Paired difference imag_mlp - image_plan with a 95% interval: above 0 -> the message carries something the receiver cannot make from pictures and plan. Interval includes 0 -> no advantage shown at the same camera. Below 0 -> the picture baseline wins, say so. Expected before seeing it: V -> D has the best chance, because V forecasts better than D (82 vs 71); D -> V should lose.
- Cross-camera image baseline (E027): the receiver encodes the sender's full-quality picture and gets the same learned translators. The dictionary's advantage at different cameras is claimed only against this.
- Runs only for receivers that are ready by the step 1 rule.

## 2026-12-24 22:58 — E027: different-camera V fails one gate; cause measured; second try with twice the scenes; rules fixed before results
- Tilted V: pusher .994, map .982, identity 96/98, forecast skill (map) .69; fine F1 .991, 2.3 px, skill **56%** (needs 60: FAIL), true vs shuffled 53%, within 16 px 45%, median 17.7 px. By the rule its translation was skipped. It sees the scene well; it forecasts too poorly.
- Diagnosis (fe_diag_tilt.py, same reader and scoring; no rule attached). Trained scenes vs new scenes: tilted 77 vs 56 (gap 20), top-down V 93 vs 82 (gap 11). Smallest to largest quarter by apparent size: tilted 47 / 52 / 56 / 70; the same places seen from above 83 / 82 / 81 / 82. So two causes: it memorises more, and it is worst where pieces look small (the table fills 48% of this picture).
- Considered: another camera angle. Same tilt, turned 15-180 deg: table still 49-56% of the picture, rough estimate only +1 to +4 points, and it would change the test after a failure. Rejected; the camera stays.
- Change (one only): twice the training scenes, D1 0-3999 + D2 0-3999 (192k frames). None are in the shared pool (D1 4000-7999) or in test_main. Same camera, encoder, PCA, 20k steps, seed, gates.
- Reading: passes all gates -> translation with the E027 reading rules unchanged. Disclose that this V saw twice the scenes of D. Fails again -> no third data attempt: the 8x8 grid is too coarse for this view, next is a finer grid.
- Order: after the same-pool reference, before the robot test (queue_e028b.sh replaces the waiting queue_e028.sh; robot part unchanged). Results in logs/e027b.log.

## 2026-12-24 23:02 — Overnight plan until 09:00 on 12-25 (user: keep scheduling, gather results, make decisions); branches fixed before results
- Same-pool reference D->V (same data, same camera), MLP 3,600: Facts 95, Future 92; the D2 model gave 95 / 92. V->D still to come.
- Queue: V->D reference -> second different-camera V + translation -> its image baseline -> robot step 1 -> robot step 2 -> repeat seeds.
- Camera, gates pass: translation is read by the E027 rules. Gates fail again: finer patch grid for the tilted view; first a small check that a finer grid reads small pieces better, before any full encoding.
- Robot, own goal >= 60% and the other step 1 marks: step 2 runs by itself. Own 30-60%: on the 24 dev tasks only, first more samples (256), then if still < 60% a predictor with twice the scenes. Own < 30%: no tuning; compare imagined with real outcomes of the chosen plans first.
- Robot tuning only ever on dev tasks; the 100 test tasks are run once per final setting.
- Robot messages across cameras only if both the camera translation and robot step 2 pass; otherwise left for the user.
- A crash: fix and rerun the same setting. No pass mark changes overnight.

## 2026-12-25 00:47 — E027: different-camera V passes all gates with twice the scenes; same-pool reference done
- Tilted V, 192k training frames: fine F1 .991, forecast skill 66% (was 56, needs 60), true vs shuffled 64%, within 16 px 55%, median 14.4 px. All 4 + 3 gates pass. Held-out loss .0847 (was .0967). Translation started by the queue.
- Same-pool reference (V on D1), MLP 3,600: D->V 95 / 92, V->D 98 / 95. With V on D2: 95 / 92 and 98 / 94. Within 1 point: by the rule, different training scenes cost little (encoders frozen, so weak evidence). At 1,024: reference 82 / 77, D2 79 / 79 on Future.

## 2026-12-25 01:45 — E027 camera result: D -> tilted V passes, tilted V -> D misses on Future; follow-up fixed before results
- Facts / Future at 3,600 matches. D->Vtilt: attention 93 / 90 PASS, mix 91 / 89 PASS, same-spot linear -9 / -25, same-spot MLP 46 / 34, told geometry 88 / 75. Vtilt->D: attention 96 / 76, mix 90 / 67, linear -28 / -98, MLP 46 / 8, told 91 / 70. At 14,400: D->Vtilt attention 94 / 95; Vtilt->D attention 97 / 79 (needs 80). At 1,024, D->Vtilt attention 88 / 80 (79.96: just under).
- By the rule (both marks in BOTH directions): NOT passed. Facts cross the camera change both ways; Future only from D to Vtilt. The camera change is not too weak (same-spot maps fail). Knowing the true geometry with a 3x3 map is not better than discovering it.
- Gap in the baselines: our linear map works spot by spot, so it cannot move information; INTACT's linear map acts on the whole latent. No claim against INTACT until a whole-latent linear map is tested.
- Follow-up (declared after seeing the above): (1) whole-latent ridge at 1,024 / 3,600 / 14,400, both directions; (2) attention at 3,600 with seeds 1 and 2, both directions, and at 14,400 for Vtilt->D; plus the average of 3 seeds (one bigger translator, same message size).
- Reading: whole-latent linear passes -> a published-type method is enough across cameras, our translator adds nothing new here. It fails while attention passes -> the camera change needs a nonlinear / spatial dictionary. Single seeds stay < 80 -> single-translator claim stays "one direction". The 3-seed average >= 80 -> reported as a post-hoc improvement that needs confirming on scenes not used here (test_heldout), not as the original test passing.

## 2026-12-25 03:50 — Camera follow-up: image baseline (tilted V -> D), whole-latent linear map, more seeds; straightened-picture baseline added
- Tilted V -> D, Facts / Future. Message (attention): 1,024 = 90/64, 3,600 = 96/76, 14,400 = 97/79. D encodes the tilted picture itself + same translator: 80/52, 90/66, 92/73. Paired raw forecast skill, message minus picture: +8.3 (5.1, 11.6), +7.4 (4.7, 10.1), +4.9 (2.5, 7.4). The message beats an un-straightened full-quality picture.
- Whole-latent linear map: 38/-1, 72/40, 92/72. Attention minus whole-linear: +26.2 (23.1, 29.5) at 3,600, +5.4 (2.9, 8.1) at 14,400. So the spot-by-spot linear failure was partly an unfair baseline: with many matches a linear map gets most of the way; the nonlinear map's gain is mostly with fewer matches.
- Seeds at 3,600: Future 76, 76, 75; at 14,400: 79, 78, 79. The miss is real, not chance. 3-seed average 77 and 80.2 (interval 77-83): post hoc, not a pass.
- Missed baseline, added now: the world is flat, so with the known geometry D can straighten the tilted picture and use it directly (fe_straight.py). In the other direction this is exact by construction (tilted V was trained on such warped pictures), so it scores 100 there with no message at all. Reading, before the result: straightened picture >= attention message -> no advantage of a latent message for present-moment content across cameras when geometry is known; the camera claim is then "works without knowing the geometry", not "better than a picture". Expected: the straightened picture wins.

## 2026-12-25 04:02 — Straightened picture beats the message across cameras (as expected)
- D gets the tilted picture straightened with the true geometry, no translator: Facts 96, Future 90 (raw .649). Message minus straightened picture, raw forecast points: 3,600 matches -10.2 (-13.2, -7.1); 14,400 matches -7.5 (-10.3, -4.7).
- By the reading fixed beforehand: no advantage of a latent message for present-moment content when the geometry is known and the world is flat. Allowed claim: a dictionary learned from matched moments crosses a camera change WITHOUT being told the geometry, and beats the un-straightened picture. Not allowed: "better than sending a picture".
- Limits: straightening needs a flat scene and calibration; in 3D with hidden surfaces it is not exact (untested).
- With the same-camera result (24th, 19:46), pictures now win every present-moment comparison in which they are given a fair chance. The remaining place for a latent message to win is what has no picture: imagined futures (robot step 2, V -> D).

## 2026-12-25 04:13 — Camera, D -> tilted V: follow-up finished
- Facts / Future. Attention 3,600: seeds 93/90, 94/89, 93/90 (all pass). Whole-latent linear: 1,024 = 24/17, 3,600 = 60/54, 14,400 = 86/87 (PASS). Attention minus whole-linear: +23.7 (20.8, 26.8) at 3,600, +4.9 (2.6, 7.3) at 14,400.
- Tilted V encodes the top-down picture itself + same translator: 98/92 at 3,600, 99/95 at 14,400. Message minus picture: -1.3 (-3.7, 1.0) and +0.1 (-1.8, 1.9): no difference.
- Reading: a published-type linear map also crosses the camera in this direction, but needs 14,400 matches; what is ours is needing about 4x fewer. Message beats the un-straightened picture only from tilted V to D.
- Robot step 1 started 04:08.

## 2026-12-25 04:55 — Robot step 1: own goal in the 30-60% range; cause looked for on dev tasks only
- Dev (24 tasks), own goal: D 42%, V 38% (goal 2: 0%). Test (100 tasks), untuned: D replay 100%, random 4%, own 50%: below 60, so D is not ready at this setting. The remaining untuned test runs were stopped by hand to free the GPU (V never ran on the test tasks; D's none/wrong not run). D's file kept as untuned_test_dinov3_c256.json.
- many_diag.py (one plan from the start, executed without replanning, 25 steps): V reaches the goal in 71%, D 42%. V with replanning every block, 50 steps: 38%. So for V replanning HURTS. The search already finds plans that look better than the recorded solution in 75-92% of tasks: more samples cannot be the main fix.
- Likely cause: every new plan again aims to arrive 5 blocks later, so arriving is always postponed, and each new search follows new model errors.
- Next, dev only: execute the whole 5-block plan, then plan again (RE=5; also how I recall DINO-WM evaluates, not re-checked). The simulator planner is re-checked with the same setting. The setting is chosen on dev, then ONE final test run per model. Marks unchanged.

## 2026-12-25 05:05 — Robot: executing the whole 5-block plan before replanning fixes most of it (dev)
- Own goal, dev (24 tasks), replan every block -> after the whole plan: V 38% -> 79%, D 42% -> 54%. True-simulator planner on the same tasks: 83% -> 100%. So the every-block setting itself postponed arriving; not only a model fault.
- Simulator planner re-checked on the test tasks with this setting: step 1 100% (rule >= 80), step 2 73% (rule >= 70). Both valid.
- Running: fresh dev tasks devB (60, scenes 105000+), and more samples (256 x 6) for D on dev.
- Decision before seeing it: same planner for both robots. If D is >= 60% on dev + devB pooled (84 tasks) with 128 samples -> final test with 128. Else with 256 if that reaches 60% -> final test with 256 for BOTH. Else -> D's predictor with twice the scenes (as for tilted V), V goes ahead alone.

## 2026-12-25 05:07 — Robot dev finished; final setting fixed
- 128 samples, whole plan before replanning. V: 79% (dev 24), 78% (devB 60). D: 54%, 65%; pooled 62% -> by the rule, 128 samples for both. D with 256 x 6 on dev: 71%.
- Final setting: RE=5, NS=128, NI=5, NK=16. Step 1 on the 100 test tasks once per model, then step 2 (rules of 12-24 21:00, 75 steps). D's margin is thin: if D falls below 60 on the test tasks, it is not ready and V -> D is not claimed.

## 2026-12-25 05:33 — Robot step 1 final (100 test tasks, setting fixed on dev): both robots READY
- Own goal / no message / sent goal 2: D 63% / 1% / reaches goal 2 in 61% and goal 1 in 0%. V 74% / 3% / 72% and 0%. Replay 100%, random 6%, simulator planner 100%.
- Marks: own >= 60 (63, 74), own minus none >= 40 (62, 71), follows goal 2 and goal 1 <= 20% (0, 0). D passes narrowly: 95% interval about 53-72. Disclose: an earlier run of D on the same tasks with every-block replanning gave 50%; the setting was then changed on dev tasks.
- Step 2 running: V -> D, then D -> V.

## 2026-12-25 06:10 — Robot step 2 stopped: with the far-moved pusher the receiver fails even its own goal
- test2, D, own goal: 18% (100 tasks, first try, kept as re5_test2_dinov3_c256_first_try.json). No message condition was scored. My mistake: this version had only been checked with the simulator planner, not with the models.
- Fresh dev tasks dev2B (41): simulator planner 80%; D own 20% (plans of 25 steps), 29% (plans of 40 steps). First plan leaves the pieces unmoved and brings the pusher near its goal spot; imagined and real costs agree (.42 vs .39). So the search is stuck, the model's imagination is not the main fault.
- Change: move the receiver's pusher less. Choice made ONLY from copied actions and own goal on dev, before any message is scored: the largest shift at which copied actions reach <= 25% and own goal is >= 50% for both robots. Marks for Usefulness and Listening unchanged. New test tasks are then made with the same shift; the first-try test tasks are not reused for a claim.
- If no shift satisfies both: step 2 cannot be answered with this planner; say so, no message claim.

## 2026-12-25 06:21 — Robot step 2, second try: setting fixed on dev, before any message is scored
- Pusher moved 70-110 px (dev2mid, 41 tasks): copied actions 20%; own goal D 54% / V 68% with 25-step plans, 59% / 68% with 40-step plans. (Moved 40-70 px: copied actions 27%, too easy.) Both conditions met.
- Final: 40-step plans carried out whole, 80 steps in all, 128 samples, both robots. test3 = 100 tasks from fresh scenes (seeds 330000+, seen by no model, not test2). Simulator planner must reach >= 70%.
- Marks and readings unchanged from 12-24 21:00: Usefulness >= 80, Listening >= 80 with goal 1 <= 20%, and imagined message minus image+plan with a paired 95% interval.

## 2026-12-25 07:10 — Robot step 2, V -> D (100 fresh tasks): Usefulness at the mark, Listening just below, picture + plan wins
- Simulator planner 99% (valid). D reaches the goal: own 45% (35, 55), none 1%, copied actions 5%, D gets V's pictures + plan 50% (40, 60), imagined message 37% (28, 47), real-goal message 35%, linear 12% (6, 19). Sent goal 2: reaches goal 2 in 34%, goal 1 in 1%.
- Usefulness 82 (59, 111): point estimate passes, interval wide. Listening 76 (53, 105): below 80, NOT passed (goal 1 <= 20% ok).
- Imagined message minus pictures + plan: -13 points (-24, -2): by the rule fixed on 12-24, the picture baseline wins. My prediction (V -> D has the best chance to win) was wrong.
- Imagined message minus linear map (INTACT-style, spot by spot): +25 (15, 35). Caution: not yet tested with the whole-latent linear map.
- Imagined (37) vs real-goal message (35): no difference, so V's imagination loses nothing measurable. The gap to own goal (+8 (-4, 20)) is not resolved.
- D's own goal fell to 45% on test3 (59% on dev, 41 tasks): the receiver is weak here, which widens the ratio intervals.
- D -> V running.

## 2026-12-25 07:47 — Whole-latent linear map added to robot step 2 as a baseline (3,600 moments), same tasks and setting
- Reason: the linear map in the test cannot move information between spots. Reading: imagined MLP message minus whole-linear, paired 95% interval above 0 in both directions -> the nonlinear dictionary helps control beyond an INTACT-type map; otherwise not claimed.

## 2026-12-25 08:12 — Robot step 2 finished: D -> V; whole-latent linear baseline for V -> D
- D -> V (100 tasks): own 61%, none 3%, copied actions 5%, D's pictures + plan 69%, imagined message 47%, real-goal message 65%, patch-by-patch linear 19%. Sent goal 2: reaches goal 2 in 42%, goal 1 in 0%.
- Usefulness 76 (59, 96): NOT passed. Listening 69 (51, 90): NOT passed (goal 1 <= 20% ok). Real-goal message: Usefulness 107 (89, 129).
- Imagined message minus pictures + plan: -22 (-33, -11): pictures win. Real minus imagined message: +18 (7, 29): here the loss is in D's imagination, not in the translation.
- V -> D, whole-latent linear map: 20% (13, 28); our message minus it +17 points (7, 27). D -> V whole-latent linear still running; the claim needs both directions.
- Overall by the fixed rules: Usefulness 82 and 76, Listening 76 and 69: robot step 2 is not passed in both directions.

## 2026-12-25 08:24 — Whole-latent linear baseline finished in both directions
- D -> V: whole-latent linear 24% (16, 33). Our imagined message minus it: +23 points (14, 32). V -> D: +17 (7, 27). Both intervals above 0: by the rule of 07:47, the nonlinear dictionary helps control beyond an INTACT-type linear map at 3,600 matched moments. This is our own version of such a map on our latents, not INTACT's system.
