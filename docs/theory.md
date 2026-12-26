# When is a latent message worth more than a picture?

Status 2026-12-26: statements 1-6 are proved below under the stated assumptions. They are short consequences of known facts (data processing, projection, rate-distortion). New is their use for messages between world models. No novelty check against the literature has been done yet. The numbers in section 8 are exploratory.

## Setting
- X: the pictures of the present. A: the plan. Both sides know both.
- E: everything the receiver has learned. K: what the sender has learned in addition (for example, that some pieces glide).
- Z: the future, in the space in which the receiver compares things (its own latent, or piece positions). Errors are squared distances in that space.
- p* = E[Z | X, A, E]: the best forecast without K. m* = E[Z | X, A, E, K]: the best forecast with K.
- V = E|Z - m*|^2: what nobody can forecast. **Delta = E|m* - p*|^2: the worth of the sender's knowledge.**

## 1. Equal knowledge: a latent holds no more than the picture
If the sender knows nothing extra, its message M is computed from (X, A, E), possibly with independent noise. Then Z is independent of M given (X, A, E), so the best forecast from (X, A, E, M) is again p*. **No message of any size lowers the smallest possible error.**

What remains possible: a better computation than an imperfect receiver, or a better compression than a picture at a small size. Neither is guaranteed. So "send the picture" is the right default here.

## 2. Extra knowledge: no picture of the present can replace it
Every forecast q made from (X, A, E) satisfies E|Z - q|^2 >= V + Delta, at any picture size.
*Proof.* p* minimises the error among such q, and Z - m* is orthogonal to every function of (X, A, E, K), so E|Z - p*|^2 = V + E|m* - p*|^2.

Let a message give the forecast m* + e, where e is computed from the same information or is independent noise. Its error is V + E|e|^2. **It beats every picture-only receiver exactly when E|e|^2 < Delta**: translation and compression errors together must stay below the worth of the knowledge. Delta > 0 exactly when K changes the best forecast.

## 3. How many bytes: send only the change
Write U = m* - p*, so E|U|^2 = Delta. If both sides can compute p*, sending nothing already gives distortion Delta. The rate-distortion function R(D) of U given (X, A, E) is convex, 0 at D = Delta and positive below it.
- **There is no minimum size below which the message is useless.** Averaged over many messages, any rate above 0 beats every picture-only receiver, if Delta > 0. For one short message this holds only approximately.
- Coding m* without using p* never needs less: conditioning cannot raise a rate-distortion function.

**Practical form.** The sender has no copy of p*. It does have its own forecast before the experience, u, and after it, m. With a dictionary T it sends T(m) - T(u), or only the places where the two differ. If T makes the same error b(X, A) on both, b cancels exactly.

## 4. A safe weight
The receiver uses q = p + w d, with p its own forecast and d the received change. The best weight is w = E<Z - p, d> / E|d|^2, and the error falls by E<Z - p, d>^2 / E|d|^2 >= 0. So with the right weight a message never hurts on average. This holds in the metric in which w is fitted, and only there (section 8).

## 5. Why a latent and not a score: the receiver's goal is private
The receiver compares plans k by c_g(k) = E|Z_k - g|^2 for its goal g. For two plans:

c_g(k) - c_g(j) = -2 <g, m*_k - m*_j> + E|Z_k|^2 - E|Z_j|^2.

- **Enough:** the differences m*_k - m*_1 and one number per plan give the comparison for every goal.
- **Necessary:** if a message gives these comparisons for all goals in an open set, the slope in g fixes m*_k - m*_j. So the message must contain the differences of the forecasts, up to renaming.
- If goals vary only within r directions, only the r-number projection of the differences is needed.

**A forecast in the receiver's own space is therefore the smallest message that serves every goal.** If the sender knows the goal, it is not needed: log2(number of plans) bits name the best plan.

## 6. What it means for choosing actions
- If forecast costs on a shortlist are wrong by at most eps, the chosen plan is at most 2 eps worse than the best plan on the list. Total loss <= (what the shortlist already lost) + 2 eps.
- Take two worlds, equally likely, that look the same in (X, E), such as gliding and not gliding. If for every action the losses in the two worlds add up to at least gamma, every picture-only receiver loses at least gamma / 2 on average, at any picture size.

## 7. What the mathematics does NOT say
- It does not say that latents beat pictures as a format. If the sender DRAWS its forecast, that picture also carries K. The latent can only win there by size, by avoiding drawing and re-encoding losses, or through section 5. This rival must be tested.
- Sending the experience itself (data or a model) once costs C bytes. After more than C / B messages of B bytes that is cheaper, if the receiver can use it.
- Real models are not the best forecasts p* and m*. The data decide whether E|e|^2 < Delta holds in practice.

## 8. First check on existing data (exploratory)
Gliding world, 300 scenes for measuring, 300 others for the code tables. Bytes are ideal code lengths, not a written byte stream. "Pictures + plan" uses uncompressed pictures.

| Forecast skill for piece positions | V to D | D to V |
|---|---|---|
| pictures + plan | .469 | .526 |
| full forecast, 16,384 numbers | .792 | .654 |
| full forecast, about 1,760 bytes | .775 | .643 |
| only the 8 of 64 places where experience changed the forecast most | .750 (341 bytes) | .654 (398 bytes) |
| change T(m) - T(u), 8 places | .700 (322 bytes) | .676 (374 bytes) |

- The change carries 7 times less energy than the forecast in both directions (.084 / .578 and .086 / .608), as section 3 needs.
- **Warning:** in plain latent distance the full message is WORSE than the receiver's own forecast (.543 against .418; .500 against .334), although it places the pieces much better. Translation error in unimportant directions hides the gain. So section 2 holds in piece space here, not in whole-latent space. The safe weight fitted in latent space (.41 / .33) also gave less skill than weight 1.
- The short messages assume that the receiver has the present pictures. If these must be sent too, their size is added. The 1,760-byte full forecast needs no picture.
- The settings were looked at on these scenes. They need fresh scenes, both directions, before any claim.

## 9. The method this points to
1. Equal knowledge: send the picture.
2. The sender knows more: it compares its forecast with its forecast before the experience, and sends the translated forecast only for the few places that changed.
3. The receiver keeps its own forecast everywhere else and applies its private goal itself.
4. If nothing changed, nothing is sent, and the result equals pictures + plan.
