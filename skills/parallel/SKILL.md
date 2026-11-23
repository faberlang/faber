---
name: "parallel"
description: "Run large-scale parallel subagent work: split a big job into independent units, drive them from a queue with lane briefs, review their claims, and drain the queue by a stop time. Harness-neutral method, with the pool (one clone per lane) and the shared-checkout (blind units, one tree) shapes, a rolling driver script and the brief and review templates."
---

# Parallel (large-scale subagent work)

Use this skill when one agent is about to fan a job out across many subagents:
a polish pass over hundreds of files, one fix per crate, one translation per
exemplum, one review per pull request, one page per locale. The job is too big
to finish in one context and too mechanical to need your judgement per item.

This skill is the method. It names implementations it has been used with, but
the rules hold for any harness that can start a subagent with a prompt and a
working directory: a pool of remote slots, a single checkout with blind units, a
fan-out of tool calls, a hand-rolled `subprocess`. Where a rule depends on the
harness, the rule says what to check, not what to type.

Two other skills carry the facts that are not method. Tool facts (cloning,
worker environment, slot capacity, reconcile) belong to the tool that supplies
the lanes — its own skill or documentation, not this one; this skill assumes only
that a lane can be created, started and reaped. Repository facts (which crate
owns a test, which failures are already there) belong to that repository's skill
or docs. Do not restate either here — link. When a tool is retired, carry its
facts out with it: this skill keeps the method, and the tool keeps what is true
today.

## First: is the job parallel?

Fan out only when all of these hold.

| Test | Why |
| ---- | --- |
| Units are independent | Two units must not touch the same file, the same lockfile, the same ledger entry. A shared write target serializes the job and hides it behind nondeterministic failures. |
| A unit is describable without you | If the brief needs your conversation to be understood, the unit is not ready; the lane cannot see what you saw. |
| A unit is provable alone | Each unit must be able to run one command that shows it worked. A unit whose proof needs another unit's output is not independent. |
| The volume beats the setup cost | Ten units is one context's work. A fan-out pays for briefs, baselines, reviews and reconciliation; below roughly a dozen units, do it yourself. |
| You can say what "done" is in one sentence per unit | Otherwise you are asking for judgement, and judgement does not parallelize. |

If a test fails, cut the job differently — by file, by crate, by locale — until
it passes. Changing the split is almost always cheaper than coordinating a bad
one.

## The three shapes

| Shape | Isolation | Use when | Cost |
| ----- | --------- | -------- | ---- |
| **Pool** — one clone (or worktree) per lane | The lane owns a whole checkout; it may build and test there, and be thrown away | Units need to build or test; a shared tree would contend | Disk and clone time per lane; a reconcile step |
| **Shared checkout, blind units** | One tree, many writers, each told exactly which files are its own | Units are edits to disjoint files, or read-only audits, with no build | Nothing to reconcile; one careless unit corrupts the tree |
| **Reader/writer** | Many readers, one writer; the writer applies every change | Units produce proposals (diffs, findings, translations) that one agent must judge | The writer is a bottleneck and a single point of failure |

The pool is the default for work that must build. Blind units are the cheapest
and the most fragile: they need the file-ownership rule stated in the brief and
re-checked in review, and they cannot be trusted with a lockfile, a generated
file, or any file with a `Cargo.lock`-shaped thing at its root.

Either way: **lanes never commit**. The driver — one agent, one place — commits
the tree, so history, message and gate are yours and not a lane's.

## Law

1. **Baseline before the first lane.** Record the failing set for the whole
   proof before fan-out, and put the list in every brief. Without it every lane
   reports the same pre-existing failure as its own regression, and you spend the
   run triaging noise. With it, "new failure" means something.
2. **One brief, self-contained.** A lane starts with no memory of you. Every
   brief carries: the goal, the exact files or unit ids, the rules that bind it,
   the proof command, the clock, and the hand-in format. A brief that says "see
   the notes" is a broken brief.
3. **Blind by construction.** Do not tell a unit which unit it is, how many
   there are, or what the others do. A unit that knows it is unit 7 of 40 starts
   optimizing for being counted, skips the ugly work, and hides the failure you
   most need to see. Blind units also make the units interchangeable, so you can
   requeue one without rewriting anything.
4. **Rolling, not batch.** Keep a queue and a concurrency cap. When a slot frees,
   start the next unit — never wait for a whole batch. Batch waves leave most of
   the capacity idle while one straggler runs, and one bad brief then costs a
   whole wave instead of one slot.
5. **The queue is state on disk, not in your head.** `state.json` records every
   unit's status, slot, attempt count, log path and exit code; `roll.log` records
   every transition. A driver that is restarted, or that dies, resumes from the
   file. Never reconstruct the queue from the conversation.
6. **A stop time, not a completion.** Set three clocks before launching: first
   landing, hand-in, hard stop. The driver stops launching at the last one and
   the run is judged on what drained, not on what was queued. A queue that
   cannot drain is a split that was too fine, and you learn that from the clock,
   not from a failed unit.
7. **Half-done is worse than not started.** A unit may hand in a smaller
   cohesive change; it may not leave an admitted construct without the lowering
   behind it, a test skipped to go green, or a file half-edited at the stop. Say
   this in the brief; a subagent under time pressure will otherwise do all three.
8. **A claim is only true if the proof ran.** Review reads the claim list and
   the diff, not the lane's prose. "All tests pass" without a named command and
   its output is unverified, and one unverified claim costs a whole round.
9. **Work outside the brief is a need, not a task.** The lane files it and
   stops. Every fan-out discovers work the split missed; a lane that fixes it
   instead breaks rule 1 (it is no longer provable alone) and rule 7.
10. **Reconcile serially and expect it to be slow.** Slot and clone operations
    are the shared resource; creating them in parallel is how a pool deadlocks or
    exhausts a host. Create one at a time, count the capacity refusal as normal,
    and give the reconcile its own measured budget per unit rather than a
    guessed flag.
11. **Review in a fresh context.** The reviewer gets the diff, the brief and the
    claim list — never the lane's reasoning. Same context, same blind spot.
12. **The run's shape is the split's shape.** If one lane takes three times as
    long as the rest, the split has a fat unit; if one lane fails and the rest
    pass, the split has a unit that was not independent. Both are fixed in the
    split, not by retrying.

## Driving it

`scripts/roll.py` is the rolling driver: a queue of briefs, a concurrency cap, a
pluggable launcher and a deadline. It is harness-neutral because the launcher
is a command template — the pool, the shared checkout and the local fan-out are
the same driver with different templates.

```
roll.py --queue briefs/ --state state.json --log roll.log \
        --concurrency 8 --deadline 16:31 \
        --launch '<your harness> --prompt-file {brief} --cwd {cwd} > {log} 2>&1'
```

Placeholders: `{brief}` (absolute path to the unit's brief), `{unit}` (its id),
`{log}` (its per-unit log), `{cwd}` (the lane directory), `{slot}` (its slot
number). The template does the isolation, not the driver: in the pool shape it
clones into `{cwd}` before the harness starts, in the shared-checkout shape it
reads the brief where it is. `--slot-delay` spaces launches out; slot creation
is serial, so leave it non-zero wherever creating a lane costs something.
`--interval` is the poll period in seconds (default 5); lower it when lanes turn
over faster than that.

`roll.py` is a reference implementation, not a requirement. If the harness can
start a subagent but not a shell command, keep the four properties the law
needs — the queue on disk (rule 5), the concurrency cap, the rolling start
(rule 4) and the stop clock (rule 6) — and build them in whatever the harness
offers; the placeholders above are only how this driver carries them.

`--dry-run` prints the launch order and the slot plan without starting anything
and without touching `state.json`: it seeds and requeues in memory only, so it
is safe to run against a driver that is still working its lanes. Do it first,
every time. A unit whose brief is missing is a fatal queue error, not a skip.

`--lane-root` is the parent of each unit's `{cwd}` (default `lanes`, resolved
against the driver's working directory). `--max-attempts` is how many launches a
unit gets (default 1): a unit whose lane exits non-zero, or that the deadline
stops, returns to `pending` until its attempts are spent, then becomes `failed`.

At `--deadline` the driver stops launching but does not exit on top of live
lanes: it keeps reaping until they finish or `--grace` runs out, then sends
`SIGTERM` to each remaining process group (`SIGKILL` after 10 s) and records the
unit as `pending` for the next attempt, or `failed` once its attempts are spent.
A driver that just exited would leave those lanes running detached, still marked
`running`, and the next start would requeue and relaunch them. `SIGTERM` or `SIGINT` on the
driver itself is the other case: it leaves the state on disk, so the next start
requeues every unit that was still running and the restart resumes rather than
repeats. An interrupt does not use up an attempt: the requeued unit is relaunched
even if it has reached `--max-attempts`, because the lane was stopped, not failed.
The driver creates `{cwd}` and nothing else — the template clones if the
shape calls for a clone.

The driver's exit status tells you how the run ended:

| Status | Meaning |
| ------ | ------- |
| 0 | Every unit finished or was skipped |
| 3 | Units failed |
| 4 | The deadline left units pending |
| 5 | The driver was interrupted (SIGTERM or SIGINT), state left on disk to resume |

Check the driver itself with `python3 skills/parallel/scripts/roll-test.py`:
dry-run purity, deadline reaping and grace drain, the attempt budget, the
interrupt path that leaves state for the next start, and the launch template.

Before the first real launch:

1. Write the queue as `briefs/<order>-<id>.md`, from `scripts/lane-brief.md`.
2. Fill the baseline block in `scripts/lane-brief.md` from a real run, once.
3. `--dry-run`, check the order and the count.
4. Start the driver, then leave it alone. Polling the logs is fine; editing a
   brief mid-flight is not — a unit already reading it will act on neither
   version.

## Reviewing the run

`scripts/review-brief.md` is the reviewer brief: one reviewer per lane, blind to
the others, given the diff and the lane's claims. The reviewer returns
`met` / `not met` per claim with the evidence it checked, and a list of changes
the diff makes that the brief did not ask for. Two outcomes to watch:

- **A cluster of the same finding across lanes** is a brief defect, not N lane
  defects. Fix the template before the next wave.
- **A finding only one lane could see** (a broken neighbour, a shared lockfile)
  is a split defect. Record it as a need.

## Failure modes

| Symptom | Cause | Fix |
| ------- | ----- | --- |
| Every lane reports the same failure | No baseline in the brief | Rule 1 |
| Lanes idle while one runs | Batched waves | Rule 4 |
| Restart loses work, duplicates units | Queue in conversation | Rule 5 |
| Green claims, red CI | Prose accepted as proof | Rule 8 |
| Tree corrupt at the end | No file ownership, or a lane committed | Shape choice; lanes never commit |
| Pool deadlocks or refuses slots | Parallel slot creation | Rule 10 |
| Run stops with half the queue | Stop time not set, or split too fine | Rule 6 |
| Every lane's diff touches the same file | Split was by intent, not by file | Cut by file |

## Worked example

The 2026-10-12 polish run: a few hundred exempla needing mechanical polish, one
pool lane per exemplum, rolling driver over a queue of briefs, reviewer per lane,
hand-in by the stop time. What it taught is rules 1, 4 and 5 above — the baseline
list, the rolling queue and `state.json` all exist because the first attempt
lacked them. Use it as the shape of a mechanical pass, not as a template for
judgement.

## Scripts

| File | What it is |
| ---- | ---------- |
| `scripts/roll.py` | Rolling driver: queue, cap, launcher template, deadline, resume |
| `scripts/roll-test.py` | Driver checks: dry-run purity, stop-time reaping and grace drain, the attempt budget, the interrupt path that leaves state for the next start, and the launch template |
| `scripts/lane-brief.md` | Lane brief template: goal, files, rules, proof, clock, hand-in |
| `scripts/review-brief.md` | Reviewer brief template: diff, claims, verdict format |
