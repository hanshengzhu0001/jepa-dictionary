# E000: Synthetic test of action-identifiable alignment (N2)

- Date: 2026-12-17
- Machine: laptop CPU, seconds
- Code: `experiments/synthetic/controllability_alignment.py`
- Raw output: `E000-output.txt`

## Setup
- A linear-Gaussian latent system z' = Az + Ba + noise (σ = 0.05), with action dim m = 2.
- Model 2's latents are z₂ = Qz₁ for a random orthogonal Q.
- Each model fits (Â, B̂) by least squares on its **own, unpaired** rollout.
- **Dynamics estimate:** Q̂ = polar(C₂C₁⁺), where C is the controllability matrix.
- **Baseline:** orthogonal Procrustes on k paired anchors.
- **Metric:** relative Frobenius error of Q̂ on each subspace. 0 is perfect; about 1.41 is random.
- 20 trials per row.

## Result
| d_ctrl | d_unc | n | dyn, ctrl subspace | 8 anchors | 64 anchors | dyn, unctrl subspace |
|---|---|---|---|---|---|---|
| 16 | 0 | 2000 | **0.004** | 0.976 | 0.019 | — |
| 32 | 0 | 2000 | **0.008** | 1.225 | 0.029 | — |
| 16 | 8 | 2000 | 0.220 | 1.152 | 0.024 | **1.379** (random) |
| 16 | 8 | 20000 | **0.002** | 1.139 | 0.024 | **1.433** (random) |

## Reading
- With no paired data, alignment of the action-controllable subspace beats 64-anchor Procrustes by about 10×.
- On the action-independent subspace, the dynamics estimate is no better than random, exactly as identifiability predicts. Anchors are needed there.
- With distractor dims present, the controllable subspace needs more data (0.22 → 0.002 going from 2k to 20k transitions).

## Caveats
- This is linear, with an exact orthogonal relation and a known latent dimension. It says nothing yet about learned nonlinear latents. E002 tests that.
- The math is classical realization theory. The contribution is its use here (see docs/innovations.md N2).

## Next
- A hybrid estimator: dynamics for the controllable span, anchors for the complement.
- Then E002: local linearization on LeWM checkpoints.
