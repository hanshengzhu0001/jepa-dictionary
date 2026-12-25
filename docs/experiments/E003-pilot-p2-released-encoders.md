# E003: Pilot P2′, alignment of freely available encoders + E002a (real-latent dynamics)

- Date: 2026-12-17
- Machine: Jetson CPU (4 threads), in parallel with E001 training (training unaffected, 1.4 it/s)
- Code: `experiments/align/pilot_p2.py`
- Raw results: `results/p2/results.json`
- Data: N = 3000 random PushT expert frames; 6000 transitions (t → t+5)

**Deviation from ADR-0005.** The authors' baseline-checkpoint Drive folder returns **404**, and HF hosts only LeWM. P2 therefore used:
- LeWM (released);
- a randomly initialized LeWM (control);
- DINOv2-S and DINOv2-B CLS (the DINO-WM encoder family);
- raw-pixel PCA-192 (control).

## Alignment (same frames, all pairs)
R² is held-out, for a map fitted on k anchors (mean of 3 anchor draws). Negative means worse than predicting the mean.

| Pair | CKA | mkNN@10 | orth R² @1024 | affine R² @1024 |
|---|---|---|---|---|
| LeWM – LeWM-random (control) | 0.10 | 0.14 | 0.01 | 0.28 |
| LeWM – DINOv2-S | 0.16 | 0.28 | 0.10 | 0.42 |
| LeWM – DINOv2-B | 0.18 | 0.30 | 0.11 | 0.45 |
| LeWM – pixel PCA | **0.36** | **0.41** | 0.16 | **0.53** |
| DINOv2-S – DINOv2-B | **0.67** | 0.37 | **0.48** | **0.61** |
| DINOv2 – pixel PCA | 0.20–0.25 | 0.24–0.26 | 0.09–0.10 | 0.14–0.25 |

## E002a: linear latent dynamics in LeWM space
- Held-out R² of z_{t+5} ≈ A z_t + B a_{t:t+5}: **0.847**. Simply copying the last latent gets **0.806**.
- Controllability spectrum (normalized singular values of [B, AB, …]): 1.0, 0.073, 0.016, 0.013, 0.008, … The numerical rank is **4 at 1e-2** and 44 at 1e-3.

## Reading (provisional)
1. **The metrics discriminate.** The random-init control scores near zero. That's a useful sanity floor.
2. **Different objectives align poorly.** LeWM vs DINOv2 reaches only 0.42–0.45 affine R², even with 1024 anchors. LeWM is *closer to raw pixel PCA than to DINOv2*: its latent keeps low-level layout.
3. **Same objective aligns much better.** DINOv2-S vs B is much more alignable (CKA 0.67). This is *consistent with* H2 (the objective decides alignability), but it is confounded by shared data and recipe. The clean test is LeWM seed vs seed, after E001 finishes.
4. **Few-anchor maps fail in 192–768 dims.** R² is < 0 at ≤256 anchors for every pair. This strengthens the case for anchor-free methods (N2), but first re-test with whitened / ridge / low-rank maps, because the current baseline is weak.
5. **N2 needs revision (risk R2.1/R2.2 confirmed).** A *global* linear model steers only ~4 latent directions strongly, and the action-driven part is small (0.847 vs 0.806). So dynamics alone would align only a handful of directions.
   - That handful may be exactly the physically controllable state. PushT has agent xy + block xy/θ, about 5 dims.
   - **E002b:** probe whether the true state (`state`, 7-d) is linearly decodable from the top controllable directions. If it is, N2 becomes: "dynamics align the task-relevant subspace for free; anchors are only needed for the nuisance part".
   - Also try *local* (contact-conditioned) linearization, since actions move the block only on contact.

## Next
- E002b (CPU, ~minutes).
- Better anchor baselines: whitening, ridge, low-rank.
- After E001: the seed-vs-seed test, which is the real test of H1.
