---
name: "parallel"
description: "Decompose, run, and review large-scale parallel agent work: check parallelism, capture a baseline, write blind self-contained briefs with disjoint file ownership, choose intra-PR subagent fan-out vs. isolated issue/PR clones, and verify claims in a fresh context against the diff."
---

# Parallel (decomposition and review)

Use this skill when one job splits into many mechanical, independent units —
for example, one fix per crate or emitter, a multi-file polish pass, per-locale
translations, or independent PR reviews — where the volume is too large for a
single context and does not require interactive judgement per item.

This skill defines the **method**, independent of any specific agent harness or
scheduler. Tool mechanics (spawning subagents, cloning pools, merge queues)
belong to the harness; repository rules (crate ownership, lockfiles, baseline
commands) belong to the repository's maintainer skill.

## First: is the job parallel?

Fan out only when every row holds:

| Test | Why |
| ---- | --- |
| Units are independent | Two writers must never touch the same file, lockfile, or generated artifact. A shared write target serializes the run and produces nondeterministic failures. |
| A unit is describable without you | A worker starts with no memory of your conversation. If the brief needs hidden context, the unit is not ready. |
| A unit is provable alone | Each unit can run one concrete verification command that proves its own change without waiting for sibling units. |
| Volume beats setup cost | Writing briefs, capturing a baseline, and reviewing diffs has overhead; below roughly a handful of units, do it directly. |
| "Done" fits in one sentence per unit | Open-ended design judgement does not parallelize cleanly. |

If any test fails, re-cut the split (by file, crate, module, or locale) before
launching workers.

## Choosing the fan-out shape

| Shape | Isolation | Commit posture | Use when |
| ----- | --------- | -------------- | -------- |
| **Intra-PR subagent fan-out** | Shared branch and checkout; each worker owns strictly disjoint files | **Workers never commit.** The coordinator verifies the combined diff and commits once. | Tightly coupled edits landing in one PR (e.g. disjoint doc sections, independent test modules, non-overlapping source files) with no lockfile or generated-file contention. |
| **Independent issue/PR fan-out** | One isolated standalone clone and branch per unit (avoid ad-hoc `git worktree` checkouts) | Each worker owns its branch/commit and proof on its isolated clone; coordinator or CI reviews and merges each PR independently. | Units need separate builds, Cargo/dependency updates, independent CI checks, or cleanly reviewable separate PRs. |
| **Reader / writer** | Read-only workers on one checkout; one coordinator applies edits | Only the coordinator edits and commits. | Broad codebase audits, triage classification, or proposals that one decision-maker must synthesize. |

Never share a lockfile (`Cargo.lock`, package lockfiles) or a generated file
across concurrent writers in a shared checkout.

## Law

1. **Baseline before the first worker.** Run the proof command once before
   fan-out and paste any pre-existing failures verbatim into every brief.
   Without a baseline, every worker re-diagnoses the same pre-existing noise.
2. **One brief, self-contained.** Every brief (`scripts/lane-brief.md`) carries
   the goal, exact owned files ("may change" and "must not change"), quoted
   rules, baseline, proof command, commit posture, stop clock, and hand-in
   format. Never write "see earlier notes".
3. **Blind by construction.** Do not tell a worker which unit number it is, how
   many siblings exist, or what sibling units are doing. Blind units stay
   interchangeable and do not cut corners to match a count.
4. **Rolling dispatch over fixed batches.** Keep a concurrency cap and start
   the next ready unit as soon as a slot frees rather than waiting for an entire
   wave to finish behind one straggler.
5. **Track queue state outside conversation memory.** Persist unit status,
   attempts, and proof outcomes (on disk or in an issue tracker) so a restart
   resumes cleanly instead of duplicating work.
6. **Set explicit stop clocks.** Define first-edit, hand-in, and hard-stop
   times up front. Judge a run on clean, verified landings rather than queued
   volume.
7. **Half-done is worse than not started.** A smaller cohesive, verified change
   is a valid hand-in; leaving an admitted construct without lowering, a
   skipped/weakened test, or a half-edited file is not.
8. **A claim is only true if the proof ran.** Review checks the diff and the
   exact command output, never the worker's narrative summary.
9. **Work outside the brief is a need, not a task.** When a worker uncovers a
   broken neighbor or missing prerequisite outside its owned files, it records
   the need in its hand-in and stops rather than widening the diff.
10. **Serialize shared-resource setup.** Creating clones, acquiring build
    slots, or reconciling branches contends on disk and locks — serialize those
    operations rather than firing them simultaneously.
11. **Review in a fresh context.** Give the reviewer (`scripts/review-brief.md`)
    only the diff, the unit brief, the claim list, and proof output — never the
    worker's reasoning transcript.
12. **Failures diagnose the split.** One worker taking 3× longer signals an
    oversized unit; repeated identical review findings across units signal a
    brief defect. Fix the split or brief template before launching more units.

## Running and reviewing a wave

1. Run the baseline proof command once and record pre-existing failures.
2. Instantiate one brief per unit from `scripts/lane-brief.md` with explicit
   disjoint file lists and commit posture (no commit for intra-PR subagents;
   branch-local commit only when instructed for isolated issue/PR clones).
3. Launch workers within your concurrency cap without editing in-flight briefs.
4. Review each finished unit in a fresh context with `scripts/review-brief.md`:
   - Verdict every claim (`met` / `not met` / `unverifiable here`) against the
     diff and named proof output.
   - Flag any **out-of-scope** edits and collect **needs** for follow-up.
   - Fix **brief-level** defects once in the template when multiple units hit
     the same gap.
5. Run the combined verification gate before committing (intra-PR) or merging
   (isolated PRs).

## Failure modes

| Symptom | Cause | Fix |
| ------- | ----- | --- |
| Every worker reports the same failure | No baseline in the brief | Rule 1 |
| Slots sit idle behind one straggler | Fixed batch waves | Rule 4 |
| Restart repeats completed units | Queue lived only in chat | Rule 5 |
| Green claims, red CI | Prose accepted as proof | Rule 8 |
| Dirty/conflicting tree at merge | Overlapping ownership or unauthorized commit in shared checkout | Disjoint ownership + explicit commit posture |
| Every diff touches the same file | Split by intent instead of file | Re-cut by file/module |
| Same defect recurs across units | Missing rule in the brief | Fix brief template (Rule 12) |

## Templates and optional legacy CLI wrapper

| File | Role |
| ---- | ---- |
| `scripts/lane-brief.md` | Self-contained unit brief template (goal, disjoint ownership, commit posture, baseline, proof, clock, hand-in) |
| `scripts/review-brief.md` | Fresh-context reviewer template (diff, claims, prohibitions, structured verdict) |
| `scripts/roll.py` | Optional legacy Python CLI queue driver (`--queue`, `--state`, `--concurrency`, `--deadline`, `--launch`, `--dry-run`) for shell-driven harnesses; most workflows use native subagents or issue/PR orchestration directly |
| `scripts/roll-test.py` | Self-tests for the optional legacy `scripts/roll.py` driver (`python3 skills/parallel/scripts/roll-test.py`) |
