<div align="center">

<h1>A Learned Dictionary Between Separately Trained World Models</h1>

<p><strong>One robot imagines a goal. Another, with a different mind, acts on it.</strong></p>

<p><a href="https://github.com/hanshengzhu0001"><b>Hansheng Zhu</b></a><br>Artificial Intelligence, University of Pennsylvania</p>

<p>
<a href="https://jepa-dictionary.vercel.app"><img src="https://img.shields.io/badge/Project_Page-Live-198F7A?style=flat-square" alt="Live project page"></a>
<a href="#reproduce"><img src="https://img.shields.io/badge/Code-Available-3B82B8?style=flat-square" alt="Code"></a>
<a href="docs/decision-log.md"><img src="https://img.shields.io/badge/Lab_Log-Rules_before_results-7A5AF8?style=flat-square" alt="Decision log"></a>
<img src="https://img.shields.io/badge/Paper-In_preparation-B31B1B?style=flat-square" alt="Paper in preparation">
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-5D6778?style=flat-square" alt="MIT license"></a>
<img src="https://img.shields.io/badge/Status-Interim-F59E0B?style=flat-square" alt="Interim results">
</p>

<p>
<a href="#key-results">Key results</a> &nbsp;&middot;&nbsp; <a href="#five-questions">Five questions</a> &nbsp;&middot;&nbsp; <a href="#results">Results</a> &nbsp;&middot;&nbsp; <a href="#method">Method</a> &nbsp;&middot;&nbsp; <a href="#what-we-do-not-claim">Limits</a> &nbsp;&middot;&nbsp; <a href="#reproduce">Reproduce</a> &nbsp;&middot;&nbsp; <a href="#references">References</a>
</p>

<img src="assets/arm.gif" width="100%" alt="A UR5e robot arm pushes one piece to its goal in three tasks.">

<sub><b>The receiver acts on an imagined goal.</b> A DINOv3 world model imagines the result of its plan and sends it as a translated latent. A V-JEPA 2.1 world model plans the pushes. Shown: the three successes among the first six test tasks; <a href="https://jepa-dictionary.vercel.app#tasks">all six, misses included, are on the project page</a>. Tool and piece motions are replayed exactly from our 2-D simulator. The arm is added for display and took no part in the experiment.</sub>

</div>

> [!NOTE]
> Interim snapshot, 25 December 2026. This is not a finished paper. Numbers may change, and negative results are reported next to positive ones.

## News

- **[2026-12-25] Imagined goals move a robot.** Messages between DINOv3 and V-JEPA 2.1 world models raise success from 1% to 37% and from 3% to 47%. Pictures plus the plan still do better.
- **[2026-12-25] Different cameras.** A dictionary finds a camera change it was not told about. It passes in one direction and misses narrowly in the other.
- **[2026-12-24] Many objects.** World models on two different frozen encoders pass every model check.
- **[2026-12-20] One object.** A dictionary found without matched examples passes the robot test in both directions.

## Summary

A world model lets a robot imagine what will happen next, but only in its own private code, its *latent space*. Two models trained separately cannot read each other's codes. We learn a **dictionary**: a small network that translates one model's latent into the other's, fitted on moments both have seen. We then test whether the translated message carries facts, supports forecasts and moves a robot.

## Key results

| Setting | Result | Rival | Verdict |
|---|---|---|---|
| One object, no matched examples | Usefulness **86** and **83** | 80 to pass | ✅ Both directions |
| Two encoders, same camera, 3,600 moments | Future **92** and **95** | 80 to pass | ✅ Both directions |
| Two encoders, different cameras, 3,600 moments | Future **90** and **76** | Linear map: 54 and 40 | ⚠️ One direction |
| Robot acts on an imagined goal | **37%** and **47%** success | Pictures + plan: 50% and 69% | ❌ Pictures win |

<div align="center"><img src="assets/overview.png" width="96%" alt="The sender encodes what it sees and imagines a goal. A learned dictionary translates that latent into the receiver's space, and the receiver plans to reach it."></div>

## Five questions

Every result answers one of these. Scores run from 0 (no information) to 100 (the receiver's own latent), and the pass mark is 80.

| | Question | Phase 1: one object | Phase 2: many objects |
|---|---|---|---|
| **Facts** | Can the receiver read what is where? | ✅ 86–97 | ✅ 95–98 same camera, 93–96 across cameras |
| **Future** | Can it forecast from the message? | ✅ 87–96 | ✅ 92–95 same camera; ⚠️ 90 and 76 across cameras |
| **Usefulness** | Does the message help it reach a goal? | ✅ 86 and 83 | ⚠️ 82 and 76 |
| **Listening** | Does it follow what it was sent? | ✅ 87% and 84% | ❌ 76 and 69 |
| **Real dictionary** | Does it hold up in new places, data and cameras? | ❌ 0 of 24 on the unseen half of the table | ⚠️ Cameras: one direction of two |

<sub>✅ passes · ⚠️ passes in part, or with a wide interval · ❌ does not pass. Phase 1 uses no matched frames; ranges cover 12 directions for Facts and Future. Phase 2 uses 3,600 matched moments.</sub>

## Results

### 1. The dictionary crosses a camera change it was not told about

<div align="center"><img src="assets/world.png" width="92%" alt="Two scenes, each from the top-down camera and from the tilted camera."></div>

The table has 3–6 pieces in six colours and four shapes, plus two marked zones. One camera looks straight down. The other is turned 30° and tilted 35°.

<div align="center"><img src="assets/translation.png" width="92%" alt="Future score against number of matched moments, for both directions across cameras."></div>

| At 3,600 matched moments (Facts / Future) | DINOv3 → tilted V-JEPA 2.1 | Tilted V-JEPA 2.1 → DINOv3 |
|---|:---:|:---:|
| **Our dictionary** | **93 / 90** ✅ | **96 / 76** |
| Sender's picture, encoded by the receiver, same translator | 98 / 92 ✅ | 90 / 66 |
| Linear map on the whole latent | 60 / 54 | 72 / 40 |
| Picture straightened with the known camera angle | exact by construction | 96 / 90 ✅ |

- **Fewer examples than a linear map.** From DINOv3 to V-JEPA 2.1, a linear map also passes, but only with 14,400 moments.
- **A picture is still a strong rival.** This table is flat, so a receiver that knows the camera angle can straighten the picture and use it directly.

### 2. A robot can act on a goal another model imagined

The receiver starts from a different place, so copying the sender's actions fails. It gets only the translated latent.

<div align="center"><img src="assets/robot_messages.png" width="94%" alt="Share of tasks where the goal is reached, for each kind of message, in both directions."></div>

| Success on 100 new tasks | V-JEPA 2.1 → DINOv3 | DINOv3 → V-JEPA 2.1 |
|---|:---:|:---:|
| Sender's pictures + plan | **50%** | **69%** |
| Receiver's own view of the goal | 45% | 61% |
| **Our dictionary, real goal** | 35% | 65% |
| **Our dictionary, imagined goal** | 37% | 47% |
| Linear map on the whole latent | 20% | 24% |
| Linear map, patch by patch | 12% | 19% |
| Copied actions / no message | 5% / 1% | 5% / 3% |
| *Usefulness (95% interval)* | 82 (59–111) | 76 (59–96) |
| *Listening (95% interval)* | 76 (53–105) | 69 (51–90) |

- **The message carries the goal.** Sent a different goal, the receiver goes for that one and reaches the original in at most 1% of tasks.
- **About twice the success of a linear map.** With the same 3,600 moments, our imagined-goal message beats the whole-latent linear map by 17 points (95% interval 7–27) and 23 points (14–32).
- **Where the loss is.** From DINOv3 to V-JEPA 2.1, a translated *real* goal works as well as the receiver's own. The loss comes from the sender's imagination.
- **Pictures win here.** Given the sender's pictures and plan, the receiver imagines the goal itself, and does it better.

<details>
<summary><b>The same six tasks as the simulator sees them</b></summary>
<br>
<div align="center"><img src="assets/robot.gif" width="92%" alt="Six tasks in the 2-D simulator: three reach the goal, three do not."></div>
</details>

### 3. One object, no matched examples (Phase 1)

Two separately trained LeWorldModel [2] agents on PushT. The dictionary is found from unmatched frames and actions alone. 300 tries per message.

| | Direction 1 | Direction 2 |
|---|:---:|:---:|
| Goal reached: own goal / translated goal / no message | 84.7 / **73.3** / 3.3% | 93.0 / **77.3** / 3.0% |
| Usefulness (95% interval) | **86** (79–93) | **83** (78–88) |
| Listening: ends nearer the wrong goal when sent it | **87%** (83–91) | **84%** (79–89) |

**The limit we found:** a dictionary fitted on one side of the table fails on the other side in all 24 tests, even with 1,024 matches. Adding 256 matches from the new side repairs all 24. Coverage matters more than the number of examples.

## Method

### The whole loop

<div align="center"><img src="assets/flow.png" width="96%" alt="The sender encodes the present pictures and forecasts each candidate plan with its predictor from before and after its experience. The dictionary translates both forecasts, and the 8 of 64 places that differ most are sent. The receiver puts them into its own forecast, compares the result with its private goal, acts and looks again."></div>

No step turns a latent back into a picture, and no network outputs actions directly. The receiver tries many candidate plans in imagination and keeps the one whose forecast lies nearest its goal.

*This is the design under test. The short message has been tested for forecasting only, not yet on the robot. The robot results above send a full latent goal instead.*

### What each comparison sends

<div align="center"><img src="assets/compare.png" width="92%" alt="Four set-ups: the receiver alone; a sender with the same encoder, whose forecast needs no dictionary; a rival that draws its forecast as a small picture; and our short translated latent."></div>

Set-up 3 is the strictest rival: the drawing carries the same forecast, so it shows whether the latent form itself matters. That test is running.

### Components

| Part | What we use |
|---|---|
| **Encoders** | Frozen DINOv3 ViT-L [4], 256 px, and V-JEPA 2.1 ViT-L [5], 384 px |
| **Latent** | 8 × 8 patches × 256 channels after PCA: 16,384 numbers, 32.8 KB |
| **Predictor** | Trained by us in the style of DINO-WM [3]: 6-layer transformer, about 10.9M parameters, 3 past frames plus actions |
| **Dictionary** | Same camera: small network on 3 × 3 patches. Different cameras: small transformer |
| **Planner** | Cross-entropy search: 128 samples, 5 rounds, whole plan carried out before planning again |

**How we keep ourselves honest**

- Pass marks and the meaning of each outcome are [written down before the results](docs/decision-log.md).
- Every translation has controls: a constant message, an untranslated latent and wrongly paired examples.
- The strongest picture baseline we can build is part of every communication test.
- Robot settings are tuned on practice tasks only. An earlier setting was also run on test tasks for one robot, and [that is logged too](docs/decision-log.md).

## What we do not claim

- **Not better than sending a picture.** With a fair test, a compressed picture of 512 or 1,024 bytes beats our compressed latent of the same size. Pictures plus the plan also beat our imagined-goal message.
- **Not separately trained encoders in Phase 2.** Both encoders are frozen and pretrained. Only the predictors and the PCA are ours.
- **Not the first linear alignment.** INTACT [1] already reports closed-loop control through a linear map between separately trained models.
- **Not yet robust.** Phase 2 uses one training seed per model, one simulated flat world and one alternative camera.

## Reproduce

```bash
git clone https://github.com/hanshengzhu0001/jepa-dictionary && cd jepa-dictionary
pip install -r requirements.txt        # install PyTorch for your platform first
python scripts/make_readme_figures.py  # redraws the two charts from results/
python scripts/make_flow_figures.py    # redraws the two method diagrams
```

The full pipeline ran on a Jetson AGX Thor (128 GB). It expects data under `~/jepa_data` and this repository's `experiments/` and `repro/` under `~/projects/jepa`. Datasets, latents and weights are not included yet.

| Step | Script |
|---|---|
| Simulate the many-object table | [`many_world.py`](experiments/dictionary/many_world.py) |
| Encode frames, train a predictor | [`fe_encode.py`](experiments/dictionary/fe_encode.py), [`fe_train.py`](experiments/dictionary/fe_train.py) |
| Check a model before using it | [`e025_g0v2.py`](experiments/dictionary/e025_g0v2.py), [`e025_finepos.py`](experiments/dictionary/e025_finepos.py) |
| Fit and score dictionaries | [`fe_translate2.py`](experiments/dictionary/fe_translate2.py), [`fe_msg.py`](experiments/dictionary/fe_msg.py), [`fe_score.py`](experiments/dictionary/fe_score.py) |
| Robot test and scores | [`many_robot.py`](experiments/dictionary/many_robot.py), [`many_msgs.py`](experiments/dictionary/many_msgs.py), [`many_score.py`](experiments/dictionary/many_score.py) |

```
assets/        figures in this page
site/          the project page
docs/          decision log, design decisions, one record per experiment
experiments/   all experiment code
repro/         the exact job queues we ran
results/       raw scores as JSON
```

## Roadmap

- [x] One object: dictionary without matched examples, robot test in both directions
- [x] Many objects: two encoders pass every model check
- [x] Translation with different training scenes and a different camera
- [x] Robot test with imagined goals
- [ ] Repeat with more training seeds (running)
- [ ] Close the gap in the direction that misses across cameras
- [ ] Settings where the receiver cannot rebuild the message from pictures and a plan
- [ ] Encoders with truly different visual experience
- [ ] Release data and weights

## References

| | Paper | How we use it |
|---|---|---|
| [1] | Sun et al., [INTACT: Isomorphic Intent-to-Action Learning for Search-Free World Models](https://arxiv.org/abs/2607.26056), 2026 | Linear map between models: baseline |
| [2] | Maes et al., [LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels](https://arxiv.org/abs/2603.19312), 2026 | Phase 1 world models |
| [3] | Zhou et al., [DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning](https://arxiv.org/abs/2411.04983), 2024 | Design of the Phase 2 world models |
| [4] | Siméoni et al., [DINOv3](https://arxiv.org/abs/2508.10104), 2025 | Frozen encoder |
| [5] | [V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning](https://arxiv.org/abs/2603.14482), 2026 | Frozen encoder |
| [6] | Strohm et al., [Keeping JEPA World Models Plannable When Little of the Frame Moves](https://arxiv.org/abs/2610.03137), 2026 | Idea for the many-object world |
| [7] | Moschella et al., [Relative representations enable zero-shot latent space communication](https://arxiv.org/abs/2209.15430), 2022 | Related: latent communication |
| [8] | Wang et al., [Latent Telepathy: Multi-Robot Communication with Self-Supervised Perceptual Latents](https://arxiv.org/abs/2609.23269), 2026 | Related: robots with a shared encoder |

BibTeX for more related work is in [`papers/references.bib`](papers/references.bib).

## Acknowledgements

We build on the [LeWorldModel code](https://github.com/lucas-maes/le-wm). The robot arm in the renders is the UR5e model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie). The layout of this page is inspired by [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA).

## License

Code is released under the [MIT License](LICENSE). The pretrained encoders, the LeWorldModel code and the UR5e model keep their own licenses.

## Citation

```bibtex
@misc{jepadictionary2026,
  title  = {A Learned Dictionary Between Separately Trained World Models},
  author = {Hansheng Zhu},
  year   = {2026},
  note   = {Work in progress},
  url    = {https://github.com/hanshengzhu0001/jepa-dictionary}
}
```
