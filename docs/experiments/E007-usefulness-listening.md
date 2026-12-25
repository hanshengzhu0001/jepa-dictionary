# E007: Usefulness and Listening, closed loop on PushT

> **Correction (2026-12-19, [E011](E011-twin-free.md)):** PushT is 185 demonstrations × 101 noisy replays, so "disjoint episodes" here are often near-copies. The dictionary used true matches, but this run has not been repeated with a twin-free split.

- Date: 2026-12-19, Jetson, beside seed 3073 training. Code: `experiments/dictionary/closed_loop.py`. Raw: `results/e007/`.
- The receiver plans with its own world model, but the goal latent in its planning cost is replaced by a message. It never uses the goal picture. Official PushT planner, seed 42, the same 50 tries in every condition. Linear dictionary; no test episode is in its anchors.
- Wrong goal: a scene near the start, at least 60 px from both the start and the true goal (median 127 px from the true goal).

| Message to the receiver | ours → released: reached true / wrong goal | released → ours: true / wrong |
|---|---|---|
| receiver's own goal latent (ceiling) | 96% / 8% | 96% / 8% |
| translated, 1024 frames | **86%** / 8% | **86%** / 10% |
| translated, 64 frames | 50% / 2% | 54% / 6% |
| untranslated | 2% / 6% | 2% / 4% |
| average message (floor) | 2% / 4% | 0% / 10% |
| translated WRONG goal | 8% / **38%** | 4% / **48%** |
| receiver's own latent of the wrong goal | 6% / 42% | 6% / 46% |

- **Usefulness score** (ADR-0011): 89 and 90 at 1024 frames; 51 and 56 at 64. Draft pass is 80.
- **Listening:** success at the true goal disappears with the wrong message. The receiver ends nearer the sent goal than the true one in 43/50 tries in both directions, and reaches the wrong goal as often as with its own latent of it (paired p = 0.69 and 1.0).
- Translation may still cost something: own latent beats the translated one in 6 tries vs 1 (p = 0.13) and 5 vs 0 (p = 0.06).

## Limits
- 50 tries per condition (about ±10 points at 86%). ADR-0011 asks for 300.
- "Mostly follows" had no preset number. The wrong goals are hard even for the receiver's own latent (42–46%), so the comparison is with that ceiling.
- One model pair, same camera, one planner seed. The sender sees the goal picture itself, so this is goal transfer, not yet two robots cooperating.
- The moment-matched (noise) message was tested offline only (E006), not here.
