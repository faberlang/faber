# Review brief

One reviewer per unit, in a fresh context. The reviewer receives the diff, this
unit's brief, the unit's claim list, and the proof output — never the worker's
reasoning transcript or sibling units. Same context means the same blind spot.

## What you have

| Input | Where |
| ----- | ----- |
| The diff | `<path or command that produces it>` |
| The unit brief it answered | `<path>` |
| The claim list | `<path or hand-in summary>` |
| The proof command and output | `<path or verbatim log>` |

## What to decide

For each claim in the claim list, issue one verdict:

- **met** — the diff implements this, and the named evidence is a command or
  run that could have failed. Cite the exact test name or command line from the
  output.
- **not met** — the diff does not implement this, the evidence is missing, or
  the evidence does not test the claim. State which of the three.
- **unverifiable here** — the claim needs something this review cannot execute
  (another host, hardware device, or human review). Name what settles it.

Then produce two lists:

- **Out of scope** — changes the brief did not ask for. Name them objectively
  without judging whether they look helpful; an unrequested refactor next to
  the change is still out of scope.
- **Needs** — follow-up work the diff reveals that this unit could not touch
  (what is broken, where, and the smallest next step).

## Prohibitions the review must check, not assume

1. No test weakened, skipped, or deleted to get green.
2. No checker, validator, or refusal loosened so a case gets through.
3. No construct admitted before the lowering behind it exists (an unused
   building block is fine; reachable half-built code is not).
4. Nothing outside the unit's owned files touched, including lockfiles and
   generated files.
5. Commit posture from the brief honored (no commit, push, or history rewrite
   in shared-checkout fan-out; no push or wrong-branch commit in isolated
   clones).

## Output

```yaml
verdict: met | partial | not met
claims:
  - "<claim>": met — evidence: <command> -> <result in output>
  - "<claim>": not met — <why>
out of scope:
  - <file>: <what changed that the brief did not ask for>
needs:
  - <what is broken, where, next step>
prohibitions: clean | <which one, with file and line>
```

A cluster of the same finding across several units is a brief defect: report it
once at the top, flagged `brief:`, so the coordinator fixes the template before
the next wave.
