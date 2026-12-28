# Unit brief

Fill every block. A worker starts with no memory of the session that wrote
this, so anything left out becomes guesswork that review will reject. Keep the
brief under one screen of text plus the file list.

## Goal

One paragraph, in the imperative: what is true when this unit is finished.
Name the artifact, not the activity — "`corpus/reference/keyword/incipit/salve-munde.fab`
passes `faber check`" beats "polish the exempla".

## This unit

| Field | Value |
| ----- | ----- |
| Files you may change | `<exact paths, or the narrow glob this unit owns>` |
| Files you must not change | everything else, including lockfiles (`Cargo.lock`, etc.) and generated files |
| Workspace & isolation | `<shared checkout (intra-PR subagent) | isolated clone on branch <name>>` |
| Commit posture | `<do not commit, push, or touch git history (shared checkout) | commit on branch <name> only, do not push (isolated clone)>` |

State the ownership rule twice — once as "may" and once as "must not". Blind
units receive their own files and nothing about the queue: no unit number, no
total count, and no sibling names.

## Rules

Quote the rules that bind this work directly rather than linking to session
notes. Include repository rules, language/style rules, and the prohibitions
that always apply:

- respect the commit posture above (in intra-PR shared-checkout fan-out, never
  commit, push, or rewrite history);
- do not touch any file outside "Files you may change";
- do not weaken, skip, or delete a test, or loosen a checker/validator, to get
  green;
- do not leave a construct admitted before the lowering behind it exists;
- half-done is worse than not started: hand in a smaller cohesive, passing
  change rather than a broken or half-edited file.

## Baseline

Failures that already exist before fan-out, from a real baseline run. Give the
command and failing set verbatim. Any failure outside this list is yours; any
failure inside it is not to be fixed or re-diagnosed here.

```text
command: <the proof command you actually ran>
already failing: <test ids, or "none">
flaky (report, do not chase): <test ids, or "none">
```

## Proof

One concrete command, run by name, that proves this unit works, along with its
expected result. If the unit cannot be proved independently, stop and report
that the unit is mis-scoped instead of making an unverified claim.

## Clock

| Milestone | UTC |
| --------- | --- |
| First edit landed | `HH:MM` |
| Hand-in ready | `HH:MM` |
| Hard stop | `HH:MM` |

A partial hand-in that builds and keeps every test passing is acceptable when
it states clearly what remains; a broken or half-edited tree is not.

## Work you find outside this brief

Record it in your hand-in under **Needs** (what is broken, where, and why it is
outside this unit). Do not fix it and do not widen the diff.

## Hand-in

Return a structured summary (and optional `done-when.json` / `commit-message`
files if requested by the coordinator):

- **Files changed:** exact paths modified.
- **Proof:** exact command(s) run and verbatim pass/fail output.
- **Claims:** one entry per goal item, marked `met` only with named command
  evidence.
- **Needs:** out-of-scope issues or prerequisites discovered.
