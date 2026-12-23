# Verifying Blood emission

Run from the repository root. Follow the [build instructions](../README.md#build-and-try-it)
to select absolute paths in `FABER`, `PLUGIN`, and `BLOOD`. Use the matching
Faber compiler and Blood 0.0.19. The integration runners use `trash`
on PATH to dispose of their own temporary directories.

```sh
"$FABER" test emitters/blood
"$FABER" run --target clif-jit emitters/blood/tests/protocol.fab
"$FABER" run --target clif-jit emitters/blood/tests/ownership.fab
"$FABER" run --target clif-jit emitters/blood/tests/verify.fab
```

## Where to add a test

Keep module-level examples and assertions in the implementation file's
`+++ faber test` section. Each section is separate from the production
module. Use small S-expression inputs for individual decoder invariants.
Reserve [fixtures](fixtures/) for programs that need the compiler, plugin
or target toolchain. Add the independently expected result to the appropriate
group in [verify.fab](verify.fab).

## What each runner checks

[protocol.fab](protocol.fab) discovers an isolated executable, exercises
capabilities and command status, and compares file and stdin behavior.
It alters real HIR documents and recomputes digests so structural tests
reach the decoder. A separate case deliberately invalidates the digest.

[verify.fab](verify.fab) checks byte-for-byte agreement between repeated
host emissions and direct plugin output. It checks and executes the resulting
Blood in a disposable package, runs CLIF-JIT, then compares both outputs
with the expected text, including the final newline.

| Fixture group | Behavior |
| --- | --- |
| [Preview](fixtures/preview) | Entry points, conditionals, nested calls, binding identity, integer endpoints and console restrictions |
| [Numeric](fixtures/numeric) | Summation, modular recurrence, combined and split squared remainders, and signed division |
| [Conversions](fixtures/conversions) | Widening, checked fallback, wrapping and saturation at storage boundaries |
| [Ranges](fixtures/ranges) | Direction, endpoints, guards, filtering, local loop control and dynamic-step refusal |
| [Aggregates](fixtures/aggregates) | Scalar field writes, list access, text, optional values, closed matches, argument modes and unsafe alias or view refusals |
| [Edges](fixtures/edges) | Overflow and zero-divisor behavior, refusal of unproved cancellation and [target assertions](edges.blood) against live generated helper code |

A rejected program must leave stdout empty and produce a structured
diagnostic. A generated program that is supposed to fail at runtime must
first pass Blood checking. Run with `BLOOD_SUITE=phase2` to omit the
aggregate group during focused numeric work. The default runs all groups.

## Ownership evidence

[ownership.fab](ownership.fab) runs separate Faber and Blood programs to
compare the observed read, write and transfer behavior. It checks that a
missing mutable-call marker, missing service requirement, use after transfer
and mutation of a possible view owner fail for the expected reasons. These
are independent compiler probes. The mutable-local, consuming-literal and
aggregate fixtures in the main suite exercise actual translations.
