# ADR-0010: Keep direct simulator control; do not put Skydive or a robot-use agent in the loop

- Status: accepted (2026-12-18). Complements [ADR-0009](0009-simulation-benchmark-suite.md).

## Context
The user asked whether our simulation should follow the Skydive pattern.
- **Skydive** is OpenAI's computer-use feature: it watches the screen, then clicks and types. [Its documentation](https://learn.chatgpt.com/docs/features/skydive) does not mention robots, simulators or joints.
- **The robot versions are third-party.** In [RUAinterfacesg100](https://github.com/voltyyyyyy/RUAinterfacesg100), Skydive clicks dashboard buttons, and that project's backend solves for joint angles.
- **RUA = robot-use agent:** a vision-language model that operates a robot through tools, code or an interface (Fast-RUA 2612.06021, Unified-RUA 2612.16356, PEAR 2611.18562, PyRUA-Lean 2610.01939).

**We already have the useful half.** OGBench-Cube's `set_control` takes a 5-D action (hand x/y/z, yaw, gripper), solves inverse kinematics, and sends joint targets to the arm. PushT has no joints: its action is a 2-D pusher target.

| | Skydive-style | Ours |
|---|---|---|
| Who decides | large vision-language model | our small world model, by planning |
| Action | click on a button | 5-D hand motion (Cube), 2-D target (PushT) |
| Becomes joint targets through | project backend | the simulator's built-in solver (Cube) |

## Decision
1. Plan in the simulator's native actions, through its Python API. No Skydive, no screen control.
2. Do not switch to raw joint commands: it would break comparability with LeWM's data, checkpoints and scores.
3. RUA is related work, not a contribution. One idea is parked as N6 in [innovations.md](../innovations.md).

## Why not
- **It would hide what we measure.** If a large external model chooses actions, success no longer reflects our world models or their alignment.
- **Reproducibility.** Closed, recently launched, and tied to a paid desktop app.
- **Early robot results are weak.** Community reports, not peer reviewed: 2/10 tasks on first attempt and 7/10 after prompt and tool changes (simulator paused between commands); 21/120 on real-time tasks. Source: [BobQC/Awesome-Skydive-Robotics](https://github.com/BobQC/Awesome-Skydive-Robotics).
- **Crowded.** Many RUA papers appeared October–December 2026, from larger teams.

## Consequences
No change to the environments, the data or the queued Cube download. RUA papers mostly evaluate on LIBERO, RoboCasa and RoboDojo, so N6 would need a new benchmark.

## Addendum (2026-12-19): π-family models
The user asked whether we use RUA ideas "like π₁ or π0.5". These are robot foundation models (vision-language-action), not robot-use agents.
- **π0.5**: open weights ([openpi](https://github.com/Physical-Intelligence/openpi)), about 3.3B parameters; README lists >8 GB for inference, >22.5 GB for LoRA fine-tuning.
- **π₁**: announced 2026-12-16; weights reported private, partner API. Secondary coverage only; the company page could not be read.
- **π0.7** ([2604.15483](https://arxiv.org/abs/2604.15483)): paper public, no checkpoint in the official openpi repository (checked 2026-12-19). Related work only.
- **Decision unchanged:** not used in the core study. They output actions and, as far as we know, offer no action-conditioned latent predictor, so the Future test and the action-based dictionary (H3) do not apply directly. At ~3.3B vs 18M parameters they would also hide what we measure.
- Possible late extension: can a dictionary link our world model's latents to π0.5's internal features (Facts test only)? Not before H1–H4 are settled.
