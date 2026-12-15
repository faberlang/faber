# Review brief

One reviewer per unit, in a fresh context. The reviewer gets the diff, this
unit's brief, and the unit's claim list — never the unit's reasoning, its
transcript, or the other units. Same context means the same blind spot.

## What you have

| Input | Where |
| ----- | ----- |
| The diff | `<path or command that produces it>` |
| The unit brief it was answering | `<path>` |
| The claim list | `<path to done-when.json>` |
| The proof command and output | `<path to the unit's log>` |

## What to decide

For each claim in the claim list, one verdict:

- **met** — the diff does this, and the named evidence is a command or run that
  could have failed. Cite the exact test name or command line from the log.
- **not met** — the diff does not do this, the evidence is missing, or the
  evidence does not test the claim. Say which of the three.
- **unverifiable here** — the claim needs something this review cannot run
  (another host, a device, a person's reading). Name what would settle it.

Then two lists:

- **Out of scope** — changes the brief did not ask for. Do not judge whether they
  are good; name them so the driver can decide. A refactor next to the change is
  an out-of-scope change even when it is an improvement.
- **Needs** — work the diff shows is required and this unit could not do. Give
  what is broken, where, and the cheapest next step.

## Prohibitions the review must check, not assume

1. No test weakened, skipped or deleted to get green.
2. No checker, validator or refusal loosened so a case gets through.
3. No construct admitted before the lowering behind it exists — a building block
   nothing calls yet is fine, a program that reaches half-built code is not.
4. Nothing outside the unit's files touched, including lockfiles and generated
   files.
5. No commit, push or history rewrite by the unit.

## Output

```
verdict: met | partial | not met
claims:
  - "<claim>": met — evidence: <command> -> <result in the log>
  - "<claim>": not met — <why>
out of scope:
  - <file>: <what changed that the brief did not ask for>
needs:
  - <what is broken, where, next step>
prohibitions: clean | <which one, with the line>
```

A cluster of the same finding across several units is a brief defect: report it
once at the top, flagged `brief:`, and the driver fixes the template before the
next wave.
