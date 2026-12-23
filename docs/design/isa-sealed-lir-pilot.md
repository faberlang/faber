# Sealed LIR pilot: decision record for review (#1598)

This is a historical pilot record. For the shipped generated ISA provider, see
[`emitters-gen/isa/README.md`](../../emitters-gen/isa/README.md).

Status: the operator approved an ISA-first typed LIR pilot with standalone parity. This changes #1456's suggested KIR-first pilot sequence but does not approve a shared representation or cutover. Baseline: commit `143f698fd2b5d07e65c3a28fbdbf1af34e079fec`, Faber 1.42. The generated ISA adapter does not exist at this baseline. #1456 owns the shared decision; #1477 owns the eventual provider cutover. Registry and composition remain in their current owners.

## Observed boundary and dependency direction

```text
compiler lowering -> validated radix_lir::Program
  -> CLI eligibility/dispatch -> EmitterInput::SealedIr(&dyn Any)
     -> bundled Rust ISA today; proposed generated ISA adapter
  -> document formatting -> standalone ISA CLI -> bounded Norma LIR decode
     -> header requirements -> Norma validation -> ISA LirProgram -> target lowering
```

`crates/faber/src/commands/emit_lir.rs::prepare_sealed_lir_program` prepares a validated in-memory program; `emitter_plugin.rs` chooses sealed input only for eligible, supporting in-process emitters and otherwise retains document/package paths. `crates/faber-emitter-api/src/lib.rs` holds a request-scoped `SealedIr(&dyn Any)` and defaults `supports_sealed_ir` to false. The token passed by this route is the program, not the `ValidatedLir` proof wrapper: a future adapter must establish its validation precondition at its own public boundary rather than infer it from `Any`. `radix-lir/src/validate.rs` defines the borrowed validation proof, distinct from consumer capability checks. The generated wrappers present at baseline are fortran, haskell, wasm and wgsl; document helpers reject sealed input. `emitters/isa/src/main.fab` is a standalone CLI, and `isa_lir.fab::parse_program_sexp` bounds parsing, checks canonical requirements, validates, then converts to ISA's own mutable `LirProgram`. Data and function authored sections are explicitly refused there.

Dependencies must continue toward the API and bundle rather than pulling CLI, registry, or a target backend into the IR. The existing generated wrapper pattern and its generation/build path (`scripta/generate-fab-emitters`, `emitters-gen/*`) are candidate integration seams, not proof that generated Faber can receive a borrowed Rust object today.

## Field and conversion map

Compare `crates/radix-lir/src/{program,ir,types}.rs`, `native/norma/src/lir/{program,ir,types}.fab`, and `emitters/isa/src/isa_lir.fab` before target lowering. The first two model the same logical schema; exact enum coverage must be checked exhaustively, not inferred from matching names.

| Source | Norma typed mapping | Current ISA projection / obligations |
| --- | --- | --- |
| Program name, ordered data/imports/functions/entries | Same fields and order | ISA projection omits name; preserve it at the comparison seam. |
| Data ID, name, alignment, readonly, section, bytes | Signed IDs and dimensions; optional string; byte list | `LirData` formats ID, converts bytes to integers, refuses authored section. Check bounds and preserve empty/byte values. |
| Import ID, name, signature parameters, returns, calling convention | `Import` and `Sig` | `LirImport` formats ID and type strings; calling convention is not stored. Test valid ABI and unsupported conventions before projection. |
| Function ID/name/signature/section, slots and ordered blocks | `Function`, `StackSlot`, `Block` | `convert_func` formats IDs and type names, copies lists; it refuses authored section. Signature convention must not silently disappear. |
| Block ID, hint, parameters, instructions and terminator | `ir.Block` | `convert_block` creates string identifiers and mutable lists; compare order, cold hint, value/type pairs, branch arguments and terminator payload. |
| Instruction results, operation tags and operands; constants, types, memory flags and call signatures | `ir.Inst`, `Op`, `types` variants | `convert_inst` maps into generic `LirInst` fields; check every variant and all operands including widths, overflow, alignment, volatility and call convention; reject unrepresentable variants rather than default. |
| Entry name, function ID, kind | `Entry` | Three parallel lists; test positional alignment, entry ABI and multiple/unknown references. |
| Wire family, version and required features | `DecodedLir.header`, separate from `Program` | `check_canonical_requires` runs before validation; direct path has no wire header. It needs an explicit, equivalent capability/feature check derived from the program, not a fabricated empty requirements list. |

The current decoder builds a parsed S-expression tree and Norma objects; the ISA conversion then constructs formatted ID/type strings, nested lists and data-byte copies. Direct construction of typed Norma values removes text but still constructs and copies those objects; the current ISA projection adds more allocations either way. A view of source IR can avoid copying source IR only if accessors return scoped borrowed data and generated code does not materialize it. Neither claim says that target lowering, output, or diagnostics allocate nothing.

## Options for #1456

| Question | Direct shared typed Norma LIR | Scoped validated read-only view |
| --- | --- | --- |
| Lifetime | Owned converted value can outlive source; conversion must finish while source is borrowed. | View and every returned reference cannot outlive the validated source or dispatch call; no retained handles, mutation, callbacks after return, or cross-thread escape without an explicit safe contract. |
| Allocation | Copies nested containers, strings and bytes, plus current ISA conversion; measure rather than call it zero-copy. | Can borrow source fields; accessor/FFI/generated-runtime ownership and ISA projection may still copy. Prove separately. |
| Unsupported features | Exhaustive conversion must preserve or refuse every variant before consumers; retain capability checks. | Accessors must expose each supported variant without lossy defaults and refuse unknowns; same capability checks. |
| Version skew | Version the bridge contract and fail closed on unrecognized variants; generated shared Norma types must match adapter. | Version accessor table/capabilities and fail closed on missing fields or unknown tags; source and generated runtime must agree. |
| Smallest pilot seam | One LIR conversion plus an entry accepting typed program, shared validation/refusal path, and existing standalone decoder. | One request-scoped LIR view with ordered traversal and typed field/variant access needed by ISA, plus a lifetime-safe generated-code bridge and shared checks. Feasibility of Faber borrow/host ABI remains unproven. |

The pilot uses direct typed conversion; it does not select the eventual shared representation. The Faber entry accepts existing `norma:lir/decode.DecodedLir`, checks the supplied header, validates the program, checks program-derived feature tags, and projects to the existing ISA representation. Document input uses bounded decode and the same typed validation/projection; each encoder shares private target lowering. Do not introduce a new public IR or wire schema as a prerequisite. Downcast failures, unsupported operations, ABI/sections and target options must produce deliberate refusals before output publication. Keep serialized input available.

The host still needs an exhaustive lossless `radix_lir::Program` to generated Norma LIR conversion, authentic header/feature requirements, a generated ISA wrapper, downcast and dispatch integration, and parity instrumentation. A separate Stage-1 probe reported a generated Rust type mismatch in Norma `types::parse_ty`; resolve and verify that compiler issue before claiming the host bridge works. The typed Faber entry is not itself proof of zero serialization in the host, or of zero copying.

## Evidence required before a decision

Use #1599's frozen-input conformance plan. Instrument the actual direct route at both document formatting and Norma parse/decode entrypoints; a direct invocation must produce zero hits even when equivalent document route counters are nonzero. Exercise eligibility and fallback separately so a silently chosen document route cannot pass. For zero-copy, additionally track allocations and bytes copied by conversion/accessor boundaries and demonstrate source-backed string, byte and container identities/lifetimes through the full consumer call; validate with varying program size and mutation/escape-negative checks. A zero formatter count alone proves neither absence of tree construction nor zero copying. Record target lowering and output allocations separately. Feasibility, cross-language lifetime enforcement, exhaustive variant coverage and precise canonical feature derivation are open.
