# ADR-0007: The Jetson is the primary training machine; Colab is a reserve

- Status: accepted (2026-12-17); decision 3 (zoo allocation) and the budget in decision 5 are superseded by [ADR-0009](0009-simulation-benchmark-suite.md). Supersedes the compute split in ADR-0004 and the budget table in research-plan §4.
- Date: 2026-12-17

## Context
- The user has **150 Colab compute units**, roughly 25–30 A100-hours depending on the current rate (check the Colab usage page). The original plan assumed about 500 GPU-hours.
- Measured on the Jetson AGX Thor on 2026-12-17, using `repro/bench_step.py` and `repro/bench_data.py`:

| Quantity | Value |
|---|---|
| LeWM params (default config) | **18.03M** (matches the rumored "18M") |
| PushT dataset | 2,336,736 frames, 18,685 episodes, 46 GB uncompressed |
| Training samples (frameskip 5, 4 frames) | 1,981,721; train split 1,783,548 → **13,933 steps/epoch** at batch 128 |
| Train step, bf16, eager (what train.py does) | **661 ms** (194 samples/s) |
| Train step, bf16, `torch.compile` | **467 ms** (274 samples/s) |
| Dataloader, 12 workers | 101 ms/batch, so not the bottleneck |
| End-to-end `train.py` smoke test | passed (data → train → val → checkpoint) |

- **The paper trains for 10 epochs** (App. C: "10 epochs are sufficient"). The repo config says `max_epochs: 100`, which would cost 10× more.

## Decision
1. **Reproduce on the Jetson** with `trainer.max_epochs=10`. That is about 25.6 h eager or ~18 h with compile, i.e. **about one PushT run per day**.
2. **Colab is a reserve**, used for:
   - (a) a 10-minute A100 benchmark of `bench_step.py`, to get a real A100/Jetson ratio (≈1 unit);
   - (b) deadline crunches;
   - (c) evals if Jetson environment rendering fails.

   We do not do routine training on Colab.
3. **Shrink the encoder zoo** from ~250 to ~40 runs:
   - Run the zoo on **TwoRoom** (~0.9M frames, about 40% of PushT; estimate ~10 h/run): objective × seed × view.
   - On PushT: 3 LeWM seeds (the reproduction) plus 1 seed for each other objective.
   - Use the **released baseline checkpoints** (PLDM, LeJEPA, DINO-WM, …) for the objective axis at zero cost (ADR-0005).
   - Evaluate the per-epoch checkpoints (saved every epoch) to find the earliest epoch where planning plateaus. If that is ≤5, halve all further runs.
4. Add `torch.compile` to our training wrapper once the eager reproduction matches the paper. That saves ~30%.
5. Pre-allocated budget: about 40 runs × ~12 h ≈ 480 Jetson-hours ≈ 20 days of continuous use, spread over weeks 2–10.

## Consequences
- The Jetson is shared with another project and runs one GPU job at a time, so we need to coordinate. A queue file goes in `~/jepa_data/queue.txt` (to do).
- Jetson setup:
  - an isolated venv `~/venvs/jepa` that reuses `~/venvs/torch`'s torch 2.14.1/cu130 via a `.pth` file, with packages installed under a torch-pinned constraints file;
  - `decord` has no aarch64 wheel, so we install without the `[format]` extra (it is only needed for video datasets);
  - the CIS venv is untouched (verified).
- Data on the Jetson: `~/jepa_data/datasets/pusht_expert_train.h5`.
