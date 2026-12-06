---
name: canonical-faber
description: "Review Faber source for idiomatic language constructs."
---

# Canonical Faber

Review existing Faber source for clarity and idiomatic constructs, without
changing behavior. First check the source with `faber check`; use
`faber explain E####` for diagnostics. For writing guidance, run
`faber skill read faber` (or read the installed sibling `../faber/SKILL.md`).

Prefer constructs that express intent: collection `map`, `filter`, and
`reduce` instead of manual accumulation when they preserve semantics; a range
or collection `for` instead of a managed counter; and tensor operations instead
of scalar loops where their shapes and behavior match. Do not force a rewrite
when effects, ordering, empty inputs, or error behavior would differ.

Find version-matched examples with `faber corpus --help` and
`faber corpus search <term>`, then inspect one with `faber corpus show <id>`.
Report each finding with its location, suggested change, and evidence. Check
any proposed replacement with the installed compiler.

## Review checklist

- Use `for exclusive n` or `for inclusive n` for a zero-start range, and
  `for from xs` for a collection walk. Aligned collections can be walked with
  `with`; nested ranges can be expressed in one loop head. Search the corpus
  for `lockstep` and inspect the example before changing a loop.
- Use `.map`, `.filter`, or `.reduce` when the operation and its ordering are
  equivalent; Faber closure parameters are typed. For tensor reductions,
  investigate `reduce via sum` or `reduce via max` and use the appropriate
  number of `at` indices. Empty-input behavior matters.
- Prefer the language's range glyphs (`‥` exclusive, `…` inclusive), explicit
  optional union (`T ∪ none`), and inference type hole (`_`) over syntax from
  another language. For conversions and fallible calls, search the corpus for
  the operation and preserve its error handling rather than assuming a cast.
- Pick one reader locale per file. Keep its keywords, types, and methods in that
  locale, including in any proposed replacement.

A style finding is not a compiler error: distinguish invalid code from a legal
but less direct form. If the more direct construct cannot preserve the original
semantics, explain the constraint rather than proposing it as a mechanical fix.

For each finding, name the source location and classify it as invalid or
non-preferred; cite an installed corpus example or compiler diagnostic and
show the smallest behavior-preserving change. Check rewritten code rather than
assuming a proposed form compiles. Do not report a hand-written loop merely
because it is a loop: a deliberate ordering, mutation, early exit, or error
boundary can make a more compact expression inappropriate.
