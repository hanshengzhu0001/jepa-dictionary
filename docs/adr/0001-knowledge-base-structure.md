# ADR-0001: Repository is the research knowledge base

- Status: accepted
- Date: 2026-12-17

## Context
We need one place to keep papers, decisions and plans consistent across the whole project.

## Decision
- `papers/INDEX.md` lists every paper with tags (core/baseline/scoop-risk/method/context) and a reading status. `papers/pdf/` holds the PDFs (gitignored, since they total 130+ MB). `papers/references.bib` holds the BibTeX entries.
- `docs/literature-review.md` holds the synthesized view. `docs/research-plan.md` holds the live plan.
- `docs/adr/` records one decision per file, and the ADRs are never edited after acceptance. To change a decision, supersede it with a new ADR.
- `docs/decision-log.md` gets one dated line per decision or notable finding.
- Numbers from papers marked `abstract` must not go into drafts.

## Consequences
Adding a paper means adding an INDEX row and a bib entry. The PDFs are re-downloadable from arXiv IDs (see `scripts/fetch_papers.sh`).
