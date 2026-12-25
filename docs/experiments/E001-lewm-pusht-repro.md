# E001: Reproduce LeWM on PushT

- Status: **training on the Jetson** since 2026-12-17 19:08 (seed 3072, ~29 h expected, measured 2.9 h for epoch 1). The smoke test passed 2026-12-17. The Colab notebook is a fallback.
- Training length: **10 epochs** (paper App. C), not the repo's 100.
- Protocol: [ADR-0006](../adr/0006-lewm-reproduction-protocol.md); final pass rule in [ADR-0009](../adr/0009-simulation-benchmark-suite.md) (mean ≥93% over 3 eval seeds × 100 episodes)
- Notebook: `repro/lewm_pusht_colab.ipynb` (Colab A100)

| Stage | Model | Episodes | Success | Target | Pass? |
|---|---|---|---|---|---|
| A | released `quentinll/lewm-pusht` | 50 | _tbd_ | ≈96 | |
| B | ours, seed 3072, 100 epochs | 50 | _tbd_ | 96.0 ± 2.83 (paper Tab. 5) | ≥93 |
| B+ | ours, same ckpt | 200 × 3 eval seeds | _tbd_ | — | report CI |

Wall-clock, GPU-h and any deviations go here.

## Success by epoch (seed 3072; 50 episodes, eval seed 42)
| Epoch | Success | 95% CI (Wilson) | Val loss | Val pred loss |
|---|---|---|---|---|
| 1 | 29/50 = 58% | 44–71% | 0.223 | 0.0234 |
| 3 | 45/50 = 90% | 79–96% | 0.141 | 0.0091 |

Epoch 1 → 3 on the same episodes: 17 newly solved, 1 newly failed (exact McNemar p ≈ 0.0001).

The learning-rate schedule spans 10 epochs, so an early checkpoint is not the same as a run planned to stop at that epoch.
Evaluation took about 8 min with training running alongside.
