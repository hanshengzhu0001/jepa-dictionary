# ADR-0009: Simulation only, on the LeWM four-task suite, with PushT and OGBench-Cube as the main environments

- Status: accepted (2026-12-18). The user set simulation-only scope; the benchmark choice follows from the evidence below.
- Supersedes: the zoo allocation in ADR-0007 (decision 3), the evaluation statistics and Stage B pass rule in ADR-0006, and "at least two environments" in ADR-0003.

## Context

**What comparable papers evaluate on** (checked in the PDFs, not abstracts)

| Paper | Environments | Real robot? |
|---|---|---|
| LeWM (2603.19312) | PushT, TwoRoom, Reacher, OGBench-Cube | No |
| SADL (2611.21596) | same four | No |
| State-aligned JEPA (2609.03565) | same four | No robot result seen |
| Flow-JEPA (2608.29029) | same four | No robot result seen |
| INTACT (2607.26056) | same four | Yes, one bell-pressing task, 40 trials |
| WA-JEPA (2611.19183) | PushT, TwoRoom, Cube, LIBERO-Goal | No robot result seen |
| One-step fidelity (2610.19375) | PushT, TwoRoom, Cube | No |
| Content–Geometry (2611.35007) | PointMaze ×2, Reacher, Cube, PushT | No robot result seen |
| DINO-WM (2411.04983) | mazes, Reach, PushT, Wall, rope, granular | No |
| JEPA-WM planning study (2512.24497) | Metaworld, mazes, PushT, Wall, RoboCasa, DROID | Recorded real data (DROID) |
| Latent Telepathy (2609.23269) | custom two-corridor arena | Static camera bench test only |

**What venues ask for.** LeWM itself has no robot experiment. The CoRL 2026 call *encourages* real-robot results "or convincing evidence that simulation experiments are transferable"; its reviewer guide accepts simulation-only work when the simulation is realistic and the relevance is clear. So CoRL is a poor fit for toy environments alone. We have not checked a NeurIPS 2027 call (none found yet).

**The standard scoring has known problems**
- INTACT App. L: the official sampler keeps pairs already solved at the start: 38.38% of Cube pairs and 8.82% of TwoRoom pairs. A random controller scores 49% on Cube and 26% on TwoRoom. After filtering, LeWM's Cube score falls from 67.44% to 48.89%.
- 2610.19375: one unchanged checkpoint varies with the evaluation seed alone by sd 6.0 (PushT), 3.1 (TwoRoom) and 13.1 (Cube) points.

**What each environment can test for us** (checked in stable-worldmodel 0.1.1)

| Environment | Dataset (compressed) | Est. 10-epoch run on the Jetson | Useful for | Cannot test |
|---|---|---|---|---|
| PushT | 13.1 GB | 28.5 h (measured pace) | contact; seeds; objectives | camera viewpoint (2D top-down) |
| OGBench-Cube | 46.2 GB | ~26 h | 3D; **separate front and side cameras** | built-in options have no friction or mass |
| TwoRoom | 3.4 GB | ~10.5 h | cheap screening; agent speed | viewpoint; also SIGReg's weakest case per the LeWM paper |
| Reacher | 23.8 GB | ~26 h | physics changes (arm and finger density) | object manipulation |

Run estimates assume PushT's measured step time and the episode counts in LeWM App. E.

All four environments create and render on the Jetson. Cube takes 3 ms and Reacher 5 ms per frame with `MUJOCO_GL=egl`. MuJoCo was tested from an isolated folder (`~/jepa_data/simtest`), not the training venv. Training and planning on Cube or Reacher are **not** yet tested.

## Decision
1. **No real robot.** All claims are about simulation and the paper says so. A real-camera scout is optional and nothing depends on it.
2. **Main environments: PushT and OGBench-Cube.** Every headline claim must hold on both.
3. **Supporting: TwoRoom** for screening objectives (confirm on PushT before claiming anything) and **Reacher** for the changed-physics test.
4. **The viewpoint question is tested only on Cube**, front vs side camera. Re-render the side view from the dataset's stored `qpos`/`qvel`, so both models see the same trajectories.
5. **Evaluation:** 3 fixed evaluation seeds × 100 episodes = 300 per model and task (as in SADL and INTACT), with the same episodes for every model. Report:
   - the official score, for comparison with papers;
   - a filtered score with initially solved pairs removed, which our claims use;
   - a random-controller baseline.

   Main comparisons use ≥3 training seeds. Quick 50-episode runs are for progress checks only.
6. **Reproduction pass rule:** mean ≥93% over those 300 episodes, instead of one 50-episode run. The threshold is unchanged. We also run the released checkpoint on the same episodes, as the fairer reference.
7. **Success rate is not the alignment result.** Report alignment separately: held-out fit vs number of anchors, plus planning with translated goals.
8. **Communication (N3)** uses a simulated K-way extension of Latent Telepathy's arena. No standard benchmark covers this, so it must be built.

## Revised training budget (replaces ADR-0007 decision 3)

| Block | Runs | Hours at 10 epochs |
|---|---|---|
| PushT: 3 LeWM seeds + 4 other objectives | 7 | ~200 |
| Cube: 2 cameras × 3 seeds | 6 | ~156 |
| TwoRoom: 5 objectives × 3 seeds | 15 | ~158 |
| Reacher: normal and changed physics | 2 | ~52 |
| **Total** | **30** | **~566 h ≈ 24 days** |

Order: PushT seeds, then Cube cameras, then the rest. The week-4 go/no-go comes before the objective sweep. Fewer epochs would cut this, but only if alignment, not just success, has settled.

## Alternatives considered
- **LIBERO, RoboCasa, Metaworld:** more realistic, but not in LeWM's suite, so no matching baseline or checkpoint. One could be added if reviewers or a CoRL submission call for realism.
- **Isaac Sim, ManiSkill:** strong for large-scale robot RL; not used by the papers we compare against.
- **PushT + TwoRoom only:** cheapest, but both are 2D and top-down, so the viewpoint question could not be tested.
- **A real robot:** no hardware needed for our question, and it would add months.

## Consequences
- Target NeurIPS/ICLR-style venues. CoRL would need a more realistic simulator or sim-to-real evidence.
- Cube needs about 46 GB compressed, more unpacked, plus a rendered side-view copy. The Jetson has 762 GB free.
- To build: the side-view renderer, the filtered sampler, a random baseline and the K-way arena.
