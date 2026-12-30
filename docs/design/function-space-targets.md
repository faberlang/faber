# Finite function-space target admission

Finite function-space declarations describe types and do not by themselves require a target value representation. A count already folded to an ordinary integer is likewise an ordinary target value. Mapping point construction, lookup and application require a target implementation; a target must not narrow an ordinal, allocate a dense table implicitly, or run a CPU fallback to implement them.

The following evidence reflects the current compiler boundary, not hardware execution:

| Path | Erased declaration or folded integer | Live mapping lookup/value | Evidence and limits |
| --- | --- | --- | --- |
| Rust source emitter | A synthetic folded integer emits as Rust. | E1765 names the Rust target and refuses finite function-space values and queries. | The integrated in-process development CLI refused all three authored source probes in each cache configuration described below. |
| C, Go, Python, Swift, TypeScript source emitters | A scalar literal passes the shared admission gate. | E1765 names the target and refuses finite function-space values and queries. | The integrated in-process development CLI refused all three authored source probes for each target in each cache configuration described below. |
| Faber re-emission | The target is not rejected by this gate. | The target is not rejected by this gate. | This preserves authored syntax; it is not an execution claim. |
| Device MIR lookup | No mapping lookup is involved in a folded integer. | E1741 for mapping lookup and application. | The authored `function-space-device-reject` case is refused by Metal emission. The earlier focused lowering test installs mapping metadata on ordinary lookup HIR. |
| KIR Metal and WGSL profiles | Ordinary scalar types pass the mapping-value check. | Mapping-typed values recognized by the profile are refused with `function_space_device_value_not_yet` and target. | The original function is checked against its validated base type table before its projected snapshot is checked. Named mappings remain unknown when the base table also lacks reconstructed metadata; scalar-erased values and nominal structure fields are not identified by this check. |
| CLIF host mapping execution | Exact counts and factored inspection are supported within their separate budgets. | Selection, application, small closure inversion, iteration and reduction execute on the host. | See the integrated snapshot evidence and bounded inverse example in `docs/verification/space-conformance.md`. |

The source-emitter probes used an integrated development CLI for #4278
with mapping preflight and all six emitters in process. The inputs were the
English reference, a count-only mapping with no closure, and an indexed and
closure-backed comparison without inverse. Each input was tested on all six
targets with `--no-ir-cache` and twice with default cache settings. All 54
probes returned the target-specific E1765 refusal. The repeated default runs
do not establish that an IR cache hit occurred. No emitted target program or
device hardware execution was established by these probes.

The ordinary-space virtual reduction still lowers to KIR and emits Metal text, and the routed tensor contraction MIR-emission control still passes through KIR. These are controls for admission, not evidence that mapping values execute.
