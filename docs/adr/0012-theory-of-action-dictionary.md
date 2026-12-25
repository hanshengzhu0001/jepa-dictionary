# ADR-0012: Theory of the action-based dictionary

- Status: proposed (2026-12-19), for discussion and later use in the paper. Evidence: [E008](../experiments/E008-action-dictionary.md), [E009](../experiments/E009-zero-match-and-asymmetry.md).
- The arguments below are sketches under stated assumptions, not reviewed proofs.

## 1. Setup
Sender A and receiver B have encoders g_A, g_B and predictors f_A(z, a), f_B(z, a), with latents in R^d, d = 192. Both use the same actions a. For a scene s: z_A = g_A(s), z_B = g_B(s).

**Assumption 1 (a dictionary exists).** There is an invertible T* with

    g_B(s) ≈ T*(g_A(s))   and   f_B(T* z, a) = T* f_A(z, a) + ε(z, a),  ε small.    (1)

In words: "imagine then translate" equals "translate then imagine". Measured with a linear T* from 2048 matches: it explains 93–94% of the receiver's latents, and E‖ε‖² is about 0.055–0.060 per dimension.

## 2. Why a plain dictionary needs about d matches
A linear map fitted on n matches is constrained only on the span of those n latents. For n < d, at least d − n directions are free. Observed: plain linear fails at 64 and passes 80 between 128 and 256 (d = 192).

## 3. What unmatched frames can determine
With no matches, require only: (i) T moves the distribution p_A onto p_B, and (ii) T f_A(z, a) = f_B(T z, a) for all z in the support of p_A and all a.

**Claim 1.** If (1) holds with ε = 0, the solutions are exactly T = T* S, with S in

    Aut(A) = { S : S preserves p_A, and S f_A(z, a) = f_A(S z, a) for all z, a }.    (2)

*Sketch.* Let S = T*⁻¹T. S preserves p_A since T and T* both send p_A to p_B. Then S f_A(z, a) = T*⁻¹ f_B(T z, a) = T*⁻¹ f_B(T* S z, a) = f_A(S z, a). The converse is the same steps reversed. ∎

So zero-match alignment is determined **if and only if the world model has no non-trivial symmetry**. A match (x, y) removes every S with S x ≠ x.

**Why actions matter.** A symmetry must hold for the *same* action a. Mirroring the table is a symmetry of "nothing happens", but not of "push right", because the mirrored world would need "push left". With all-zero actions, Aut is larger. Prediction: zero actions fail when matches are few. Observed: yes (E008, E009).

**Linear special case.** If f_A(z, a) = A z + B a, then S commutes with A and S B = B, so S fixes the whole controllable subspace span[B, AB, A²B, …]. This is our original N2 statement; Claim 1 is its nonlinear version. The realization-theory fact is classical.

## 4. Why the one-way method squashes messages
The one-way loss is L(T) = E‖T f_A(z, a) − f_B(T z, a)‖². At the true map L(T*) = E‖ε‖² > 0, not 0. If f_B were homogeneous, then L(cT*) = c² E‖ε‖², so

    d/dc L(cT*) at c = 1  =  2 E‖ε‖²  >  0.    (3)

Shrinking lowers the loss, so its minimum is biased toward c < 1, most strongly in directions the two predictors disagree about. Observed: median stretch 0.41–0.67 (true 0.95), and a lower action loss than the true map (0.045 vs 0.055).

## 5. Two-way dictionary
SIGReg pushes both latent covariances toward the identity. If cov(z_A) ≈ cov(z_B) ≈ I and z_B = W z_A, then W Wᵀ ≈ I: T* is close to a rotation and T*⁻¹ ≈ Wᵀ. One matrix can then serve both directions:

    min_W  L_{A→B}(W) + L_{B→A}(Wᵀ) + spread terms + λ‖WᵀW − I‖²    (4)

- Squashing is ruled out: shrinking one direction violates WᵀW = I.
- Neither receiver's predictor is favoured.
- Cost: W can only be a rotation, so the ceiling is the *best rotation*, not the best linear map. Observed: zero matches equals a rotation fitted on 1024 matches.

Caveat: covariance is only roughly the identity (about 90 effective dimensions of 192), which is one reason the rotation ceiling is below the linear one.

## 6. Two different reasons to fail
1. **Search failure:** the right answer exists but is not found. Signature: the label-free objective is worse than at the true map. This was E008's zero-match failure (0.11 vs 0.06).
2. **Ambiguity or missing T\*:** the objective is as good as at the true map, yet the answer is wrong. That would mean a symmetry.

## 7. Predictions for different cameras (H2)
- Few-match failure does **not** by itself predict camera failure. Cameras change whether T* *exists*; matches concern whether it can be *found*.
- T* exists only for facts both cameras can see. A fact hidden from A cannot be recovered by any dictionary.
- T* may be nonlinear across cameras. Test first with many matches (linear vs adapter at 1024) before judging the few-match method.
- ε should grow, so one-way squashing should worsen.
- The identity-covariance argument still applies if both models use SIGReg; it does not for other objectives.

## 8. Relation to prior work (read in part, 2026-12-19)
- **NGMA, Syrota et al., NeurIPS 2026 (2611.11460):** unpaired alignment is identifiable iff the data distribution breaks every symmetry of the data manifold. Claim 1 has the same shape, with the action-conditioned predictor adding symmetry-breaking. **Must be cited and compared.** It also cites Balestriero and LeCun: whitened JEPAs trained alike on the same data share a Euclidean metric, which supports section 5 but only for the *same* data.
- **Dynamics cycle-consistency, Zhang et al. (2012.09811):** learns cross-domain correspondence from unpaired data using a dynamics cycle. Closest in method. It translates observations and actions between domains, not latents between two separately trained world models.
- **Cycle-Consistent World Models (2110.00808); HGA (2608.28840).**
- Consequence: "unpaired alignment" and "dynamics consistency" are not new separately. The candidate contribution is their use between separately trained latent world models through their own action-conditioned predictors, plus the five-test evaluation.

## 9. Update from E010 and E011 (2026-12-19)
- **Twins.** PushT is 185 demonstrations × 101 replays. With twins in both pools, the two point clouds are nearly the same set, so shape alone (NGMA) identifies the map. NGMA's theory says this: recovery is exact when samples share points, only asymptotic when they are independent.
- **Without twins, shape alone failed and shape + actions worked** (E011). This is the sharpest evidence so far for section 3: the commuting rule must hold for every scene and action, so it does not need partner points.
- **Averaging.** Independent starts give W_k = W + noise_k. Averaging K of them cuts the noise, and the mean is no longer a rotation, which softens the rotation ceiling.
- **Guessed matches** (mutual neighbours) have an error set by how close the nearest partner is. Regression on noisy partners is biased toward shrinking, hence the pull toward the starting map.
- The reverse-direction gap is smaller but still unexplained.

## Open questions
1. Combine the rotation solution with a correction that lifts the rotation ceiling in both directions.
2. A finite-ε version of Claim 1.
3. Is Aut trivial for other tasks? Cube's symmetric object is a natural counterexample to test.
