# PROVENANCE.md

- **Package**: `corpus/simulations/schelling-nd` (stage 1: 2D proof).
- **Branch**: `peer/schelling-nd`, cut from `peer/main` at `65fa3810c7`
  (hub `vivi/main` fast-forward, 2026-11-08).
- **Authorship**: written for this lane by Ian Zepp (with ZCode as the
  authoring agent). The model is Schelling (1971), "Dynamic Models of
  Segregation", *Journal of Mathematical Sociology* 1(2), 143–186 — the
  30%-rule three-quarters-like-neighbours result reproduced by the
  L = 32 table in `README.md` is that paper's central observation.
- **Oracle**: `reference/oracle.py` implements the rules in
  `README.md` independently in plain Python (no Faber-derived code); it
  both prints the transcript (`run` mode) and compares a Faber
  transcript (`cmp` mode) with no numeric tolerance — the transcripts
  are integers and exact f32 integers throughout.
- **Gap repros**: `reference/gaps/*.fab` are minimal files, one per
  `GAPS.md` entry, runnable with the worktree release CLI; they were
  discovered while landing this simulation on the reference, CPU and
  Metal routes at base `65fa3810c7`.
- **No external data**: the simulation is self-contained; every table
  (neighbours, permutations, orders) is generated from the seed.
