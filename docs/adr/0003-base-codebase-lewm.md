# ADR-0003: Use LeWorldModel as the base codebase

- Status: accepted (2026-12-17); environment choice superseded by [ADR-0009](0009-simulation-benchmark-suite.md)
- Date: 2026-12-17

## Context
We need an end-to-end pixel JEPA world model that trains in hours on one GPU, so we can afford a few hundred runs.

## Decision
Fork github.com/lucas-maes/le-wm (stable-worldmodel environments). Add the other anti-collapse objectives (VICReg, EMA, SADL from zju3dv/SADL, reconstruction, InfoNCE) as config switches. Keep the architecture fixed unless architecture is the variable under test.

## Alternatives considered
- V-JEPA 2: too large for our compute.
- DINO-WM: uses a frozen shared encoder, so it cannot be "independently trained". We keep it as a comparison point.
- INTACT's codebase: kept as an option for the goal-handoff (H5) experiments.

## Consequences
Our results are tied to LeWM's environments. We will report at least two environments to avoid "one-env" criticism.
