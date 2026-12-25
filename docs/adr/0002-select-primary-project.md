# ADR-0002: Primary project is heterogeneous latent communication between independently trained JEPA world models

- Status: accepted (2026-12-17, user confirmed)
- Date: 2026-12-17

## Context
The podcast proposed two ideas: (1) an "anti-politics" corporate world model, and (2) "latent-space telepathy". The constraints are a first-author, top-venue paper; one Colab A100 and one Jetson AGX Thor (128 GB); no proprietary data.

## Decision
Pursue Idea 2, scoped to the part that is still open: **when and why independently trained (heterogeneous) JEPA world models are alignable, and whether they can communicate through few-anchor maps**. Build on LeWM. See docs/research-plan.md.

## Alternatives considered
| Option | Novelty | Feasibility on our compute | Venue fit | Verdict |
|---|---|---|---|---|
| Idea 2, shared-encoder telepathy | Low: Latent Telepathy (2609.23269) did it | High | — | Rejected (already published) |
| **Idea 2, independent/heterogeneous encoders** | High: Social-JEPA withdrawn, Telepathy assumes a shared encoder | High: ~15M models, a few GPU-h each | NeurIPS/ICLR/CoRL | **Chosen** |
| Idea 1, org JEPA on private data | Medium–High | Blocked by data access and IRB | Weak (no benchmark) | Rejected |
| Idea 1, public GitHub/mailing-list proxy | Medium | High | Workshop / CSCW / ICWSM | Backup |
| Reproduce Sun's 18M robot claim | — | Code not released | — | Revisit if code ships |

## Consequences
- The main scoop risk is a corrected Social-JEPA re-post. Check arXiv every 2 weeks.
- A negative H1 is still publishable as an analysis paper.
