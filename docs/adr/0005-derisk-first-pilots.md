# ADR-0005: De-risk with zero-training pilots before the encoder zoo

- Status: accepted
- Date: 2026-12-17

## Context
The plan's biggest cost is the ~250-run encoder zoo, and its biggest unknowns are:
- whether H1 holds (do the models align at all?);
- whether N2 survives nonlinear latents.

Both can be probed before any large training.

## Decision
Run these before the zoo (week 1–3, in order):
1. **E000 synthetic** (done 2026-12-17): N2 holds in the linear case.
2. **E001 reproduction**: Stage A, the released checkpoint, which needs no training; then Stage B, one seed.
3. **Pilot P1**: alignment between the released LeWM and our seed-3072 model, which gives the seed axis. Script: `experiments/align/pilot_pair.py`.
4. **Pilot P2**: alignment across the objectives in LeWM's released baseline suite on PushT. The suite includes PLDM, LeJEPA, DINO-WM and DINO-WM-noprop (Google Drive). This covers the objective axis with **zero training**.
5. **E002**: N2 on real latents, via local or Jacobian linearization of the LeWM predictor.

**Go/no-go at the end of week 4**, using the kill criteria in docs/innovations.md.

## Alternatives considered
- Start the full zoo immediately. Rejected: it spends ~500 GPU-h before we know whether H1 or N2 holds.

## Consequences
- P2 compares models with different architectures and objectives, not only different seeds. We report it as such.
- The baseline checkpoints need their own loaders. The swm 0.1.1 `load_pretrained` may not handle the old-format archives, so budget a day for that.
