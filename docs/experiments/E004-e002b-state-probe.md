# E004: E002b, is the true state readable from the action-steerable latent directions?

- Date: 2026-12-17
- Machine: Jetson CPU
- Code: `experiments/align/e002b_state_probe.py`
- Raw results: `results/e002b/results.json`

## Setup
- 8000 PushT transitions (t → t+5), encoded with the released LeWM.
- Global linear fit z' = Az + Ba + c. The controllable basis U_k is the top-k left singular vectors of [B, AB, …].
- Ridge linear probes, scored by held-out R², for the true state from k-dim projections of the latent:
  - controllable basis (ctrl) vs top-k PCA (pca) vs random subspaces (random; mean of 5);
  - the full 192-d latent as the ceiling.
- The angle is probed as (sin, cos).

## Results (held-out R²)
| k | ctrl agent_pos | pca agent_pos | rand agent_pos | ctrl block_pos | pca block_pos | ctrl block_angle | pca block_angle |
|---|---|---|---|---|---|---|---|
| 4 | **0.26** | 0.15 | 0.05 | 0.11 | 0.10 | 0.01 | 0.07 |
| 8 | **0.41** | 0.21 | 0.08 | 0.22 | **0.30** | 0.04 | 0.09 |
| 16 | **0.50** | 0.28 | 0.15 | 0.28 | **0.37** | 0.11 | 0.18 |
| 32 | **0.66** | 0.40 | 0.33 | 0.49 | 0.50 | 0.20 | **0.42** |
| full 192-d | 0.96 | | | 0.98 | | 0.92 | |

- Agent velocity: full-latent R² is only **0.22**. A single frame barely carries velocity, which matches the "velocity blind spot" (ADR note: LeWM uses 3 history frames to compensate).
- Contact-conditioned refits:
  - contact (block moved), n=3013: controllability rank@1e-2 = 3;
  - free, n=3387: rank@1e-2 = 6.
  - At k=8, both are *worse* than the global fit (≤0.14 R² for every state group). Local linearization by contact does not rescue it.

## Reading
1. **The latent contains the state** (agent 0.96, block 0.98, angle 0.92). LeWM is a good substrate.
2. **The global-linear controllable subspace captures the agent, not the block.**
   - For agent position, ctrl beats PCA by about 1.7–2× and random by 3–5× at every k. Dynamics *do* single out the directly actuated state.
   - For block position and angle, the task-relevant state that moves only through contact, ctrl is no better than PCA, and worse for angle.
3. **So the simple (global linear) N2 does not identify the task-relevant subspace.** Contact dynamics are nonlinear (the block moves only on contact), and a global linear model cannot see them.

## Consequence for N2
- Linear N2 → **demoted**.
- What survives: "dynamics identify the directly actuated part for free". That is weaker but real.
- To recover the full claim, N2 must use the **nonlinear predictor**: fit Q by matching action-conditioned *predictor rollouts* (dynamics-consistency loss), with linear C₂C₁⁺ only as initialization.
- The decisive test needs two independently trained models: the E001 seed (ETA ~28 h) plus one more seed.
- Kill criterion unchanged (docs/innovations.md): if nonlinear dynamics matching does not beat few-anchor maps on the seed-vs-seed test by week 4, N2 becomes a discussion section and the paper leads with N1 + N3.
