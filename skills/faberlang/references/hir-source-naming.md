# HIR Source Naming and Readability

Use this reference when changing or reviewing an HIR source emitter — whether
an in-tree Rust plugin (`emitters-rs/{c,go,python,rust,swift,ts}`), a
pure-Faber emitter (`emitters/*`), or a Stage-2 generated library
(`emitters-gen/*`). The goal is for emitted code to make binding roles visible
and for declarations and uses to remain mechanically easy to match.

## Binding contract

- Every parameter uses `p_` followed by its original source name.
- Every local uses `l_` followed by its original source name.
- Apply the prefix always, not only to reserved words or shadowing names. In
  Rust emitters, `radix_codegen_shared::names::prefixed_binding_name` defines
  the spelling; the two prefixes distinguish kinds and prefixing is injective.
- Keep the same spelling at the binding declaration and every reference. Use
  the HIR `DefId`/name catalog when possible, rather than reconstructing a
  spelling independently at individual emit sites.
- A target's identifier sanitizer or scope collision resolver may still handle
  characters or scope rules its language does not accept. That is separate
  from keyword escaping: a prefix means bindings should not need a target
  keyword/builtin escape.
- The unbound positional name hole `?` is not a named binding. Preserve its
  discard semantics; only introduce an internal target name when an adapter
  must forward that otherwise-discarded value.

The prefix rule applies to value parameters and locals only. Do not rename
fields, generic type parameters, function names, type names, or modules with it:
fields are serialization keys, generic parameters use their target type-name
policy, and functions/types/modules are caller-visible names with separate API
and export rules. Target-specific reserved-name tables may remain only for
those non-binding positions that still need escaping. Diagnostics and runtime
messages should display the original source spelling, not `p_`/`l_` names.

## Call-site and presentation rules

Swift parameter declarations have an external label and an internal binding:
write `func scale(width p_width: Int64)`, so a caller still writes
`scale(width: value)`. Do not leak `p_width` into the external label.

Python has no two-name parameter syntax. Its emitted parameter is `p_width`,
so a hand-written Python keyword-argument call must use that spelling. Faber's
generated calls are positional and need no call-site rewrite.

Prefer the common `p_`/`l_` prefixes unless a target's identifier grammar
prevents them. Do not use a leading underscore for a Python-only private-name
convention: parameters and locals are public parts of generated signatures and
must follow the same kind contract across targets.

## Review checklist

1. Check that every parameter and local kind is classified, including closure,
   loop, catch, pattern, coordinate, and generated adapter bindings.
2. Verify the emitted name is used consistently in declaration, assignment,
   pattern extraction, captures, calls, and reads.
3. Verify the original name remains in diagnostics, runtime text, field keys,
   API declarations, and Swift argument labels.
4. Keep reserved-word lists and escape logic only for non-binding identifier
   categories that need them.
5. Check output with the target's emitter tests (`cargo test --locked -p <emitter-crate>`
   or `faber test --library-home native emitters/<target>`), and compile/run
   emitted target output in the owning toolchain test where available.

HIR FHIR (`crates/radix-hir-fhir`) is an analyzed-HIR serialization, not a
source-language emitter, and must retain analyzed source names. The Faber
source emitter (`crates/radix-hir-faber`) likewise preserves Faber names rather
than applying target-language binding prefixes.
