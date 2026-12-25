# ADR-0004: Compute split between Colab A100 and Jetson AGX Thor

- Status: accepted (2026-12-17)
- Date: 2026-12-17

## Context
Colab sessions disconnect and have usage limits. The Jetson (128 GB unified memory) is slower per run but always available.

## Decision
- The A100 handles interactive development, the LeWM reproduction, planning evaluations and debugging.
- The Jetson handles long unattended sweeps (the encoder zoo, communication RL) and the optional on-device latency demo.
- Every run checkpoints and logs to one tracker (W&B or a local mlflow folder synced to Drive), so either machine can resume a run.
- Pin the same container and lockfile on both. ARM64 on the Jetson means wheels must be checked early (week 1).

## Consequences
Week 1 includes a smoke test of the LeWM training step on the Jetson.
