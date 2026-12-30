# Finite function-space target admission

Finite function-space declarations describe types and do not by themselves require a target value representation. A count already folded to an ordinary integer is likewise an ordinary target value. Mapping point construction, lookup and application require a target implementation; a target must not narrow an ordinal, allocate a dense table implicitly, or run a CPU fallback to implement them.

The following evidence reflects the current compiler boundary, not hardware execution:

| Path | Erased declaration or folded integer | Live mapping lookup/value | Evidence and limits |
| --- | --- | --- | --- |
| Rust source emitter | A synthetic folded integer emits as Rust. | Refused by `function_space_target_unsupported_not_yet`. | The emitter test supplies checked-HIR-shaped fixtures. Authored counts and lookups remain gated by semantic analysis until their lowering issues land. |
| C, Go, Python, Swift, TypeScript source emitters | A scalar literal passes the shared admission gate. | Refused by `function_space_target_unsupported_not_yet`, with target. | Shared gate tested with synthetic HIR; no target output or execution established here. |
| Faber re-emission | The target is not rejected by this gate. | The target is not rejected by this gate. | This preserves authored syntax; it is not an execution claim. |
| Device MIR lookup | No mapping lookup is involved in a folded integer. | `function_space_device_lookup_not_yet`. | Device lowering test starts with analyzed ordinary lookup HIR and installs mapping metadata, since authored lookup is currently rejected with E2039. |
| KIR Metal and WGSL profiles | Ordinary scalar types pass the mapping-value check. | Mapping-typed values recognized by the profile are refused with `function_space_device_value_not_yet` and target. | The original function is checked against its validated base type table before its projected snapshot is checked. Named mappings remain unknown when the base table also lacks reconstructed metadata; scalar-erased values and nominal structure fields are not identified by this check. |
| CLIF host mapping execution | A folded integer follows the ordinary host path. | Not established here. | Runtime construction and application are tracked separately; this gate does not block their future host implementation. |

These checks do not establish Metal, WGSL, CUDA, AMD or CPU device hardware execution. In particular, a source count that has not been folded to a scalar is still refused by the source-emitter gate; MIR-only folding is too late for those emitters.

The ordinary-space virtual reduction still lowers to KIR and emits Metal text, and the routed tensor contraction MIR-emission control still passes through KIR. These are controls for admission, not evidence that mapping values execute.
