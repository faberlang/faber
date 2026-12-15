# Unit brief

Fill every block. A lane starts with no memory of the session that wrote this,
so anything left out is work it will guess at, and guessing is what the review
catches. Keep it under one screen of text plus the file list.

## Goal

One paragraph, in the imperative: what is true when this unit is finished.
Name the artifact, not the activity — "`corpus/exempla/foo.fab` passes
`faber check`" beats "polish the exempla".

## This unit

| Field | Value |
| ----- | ----- |
| Files you may change | `<exact paths, or the glob this unit owns>` |
| Files you must not change | everything else, including lockfiles and generated files |
| Working directory | your own lane; nobody else writes there |

State the ownership rule twice, once as "may" and once as "must not". Blind
units are told their files and nothing about the queue: no unit number, no count,
no sibling names.

## Rules

The rules that bind this work, quoted, not linked — the lane cannot open the
session's documents. Repository rules, language rules, house style, and the
three prohibitions that always apply:

- do not commit, push, or touch history;
- do not weaken, skip or delete a test, or loosen a checker, to get green;
- do not leave a construct admitted before the lowering behind it exists.

## Baseline

The failures that already exist here, from a run made before the first lane
started. Give the command and its failing set verbatim. Say plainly: any failure
outside this list is yours; anything inside it is not to be fixed or reported.

```
command: <the proof command you actually ran>
already failing: <test ids, or "none">
flaky (report, do not chase): <test ids, or "none">
```

## Proof

One command, run by name, that shows this unit works. Its expected output.
If the unit cannot be proved in one command, the unit is too big — say so in
the review rather than handing in a claim.

## Clock

| Milestone | UTC |
| --------- | --- |
| First edit landed | `HH:MM` |
| Hand-in written | `HH:MM` |
| Hard stop | `HH:MM` |

A partial hand-in that builds and keeps every test passing is a good hand-in.
Say what is left in the hand-in note instead of leaving a file half-edited.

## Work you find outside this brief

Write it in the hand-in note as a need: what is broken, where, and why it is not
this unit's. Do not fix it. Do not widen the diff.

## Hand-in

Two files in the unit's working directory, plus nothing else:

- `commit-message`: subject line, blank line, short body — what the change does
  and what a run showed, never what was intended.
- `done-when.json`: `{"items": [{"item": "...", "met": true, "evidence": "..."}]}`
  one entry per "done when" item, `met` true only with evidence named.

Then post the summary: files changed, proof command and its result, claims, and
needs found.
