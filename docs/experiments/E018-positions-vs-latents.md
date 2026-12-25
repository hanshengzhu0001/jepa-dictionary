# E018: is a latent better than just sending positions?

- Status: queued 2026-12-20, right after E016. Rules fixed before any robot run. Code: `e018_pos.py`, `closed_loop_tf.py`, `queue_main.sh`.
- The sender sends only robot x, y, block x, y and angle (5 values; the angle enters as sine and cosine). The receiver turns them into its own latent with a network trained on about 80,000 of its own frames with true positions (140 non-test demonstrations).
- **pos_exact**: true simulator positions, better than any real robot has. **pos_read**: positions the sender reads from its own latent.
- Same 300 starts, goals and planner as E016, both directions. Compared, paired, with the zero-match latent, 1,024-match latent and own goal.

## Rules
- Report Usefulness of both. "Latent is better" only if its success is higher than **pos_exact** with a 95% interval (resampling demonstrations) excluding 0 in both directions. A tie or loss is reported as such.
- Costs reported next to it: positions need true-position labels (about 80,000 frames) and a hand-chosen list of facts; the zero-match latent needs neither.

## Seen before the robot test
Positions explain 91% (released) and 90% (ours #2) of the latent on unseen demonstrations. Offline Facts/Future of pos_read: 89/68 and 82/45. PushT is fully described by these numbers plus speed, so a tie or loss is likely here.

## Robot test (2026-12-20 17:43; E016 starts, goals and planner, 300 tries)

| Goal message | ours #2 -> released | Usefulness | released -> ours #2 | Usefulness |
|---|---|---|---|---|
| Receiver's own latent | 84.7% | 100 | 93.0% | 100 |
| **Exact positions** (from the simulator) | **83.7%** | **99** | **87.7%** | **94** |
| Positions read from the sender's latent | 51.7% | 59 | 59.0% | 62 |
| Latent, zero-match dictionary (E016) | 73.3% | 86 | 77.3% | 83 |
| No goal | 3.3% | 0 | 3.0% | 0 |

Usefulness from the shares (intervals not computed). In PushT, exact positions are the best message: nearly as good as the receiver's own latent, and better than our dictionary. That matches E021: a known list of positions is a strong rival in a fixed scene. But exact positions need the simulator's true state, and a position-to-latent reader trained on labelled frames. When positions must come from the sender's own camera (read from its latent), they do clearly worse than the latent dictionary. The useful claim is therefore narrower: a latent message beats positions when no one gives the true positions.
