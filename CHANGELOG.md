# Changelog

## v1.0 — 2026-12-04

- Python re-implementation of the paper's Orange workflow (`python -m liverml run`).
- Replication of the paper protocol (Tables 2–3) with the paper's values shown "as reported".
- Demonstration of the 100-row "unseen" step (Table 4).
- Held-out test on deduplicated data with a majority-class baseline and MCC.
- Original Orange workflow archived in `legacy/` with local paths removed.
- Tests and CI; CI checks that `results/` is reproduced exactly.
