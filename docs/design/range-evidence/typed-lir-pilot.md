# Typed LIR host-bridge probe

The ISA-first typed Norma LIR pilot is approved. This discovery does not change the registry, canonical IR or public routes. It is not a usable ISA bridge.

## Boundary

The proposed ISA seam accepts `decoder.DecodedLir`, containing `header: types.LirHeader` and `prog: program.Program`, together with target and display settings. The header carries format, version and required tags. The typed path must also check requirements derived from the program so an incomplete supplied header cannot bypass refusal. It must validate the converted program and enforce the same capability and unsupported-feature checks as standalone decoding.

`lir-consumer.fab` accepts the actual Norma `Program`. A compile-only host prototype in the local build output converts an empty `radix_lir::Program` into that generated type. It validates the source and refuses any data, imports, functions, entries or required feature tags; it copies the program name. It type-checks but has not been executed or used by an emitter. This is evidence that a restricted typed conversion is possible, not an exhaustive conversion or proof of parity. The generated Faber API takes the program by value, with owned strings and vectors.

## Combined generation experiment

The tracked [envelope probe](lir-envelope.fab) accepts the real `DecodedLir`; the [validation probe](lir-validation.fab) also invokes the Norma validator. Both contain co-located Faber tests and explanations. In the experiment, a Stage-1 Rust emitter with optional-union and list alternate-exit support was combined with Norma containing the digit-subtraction and projected-alias fixes. Both Faber tests passed under that compiler and Norma. These fixes were present in local development checkouts for the experiment and are prerequisites to reproducing this exact result; this note does not claim they have landed.

With that combination, Rust library emission for the envelope probe succeeds. Compiling the generated library against `faber-rt-rust` fails with 14 errors: six `E0308` optional-value or `?` type mismatches and eight `E0382` uses after move. They occur inside the generated decoder and its dependencies, before any host bridge is added. The separate [optional-union probe](optional-union.fab) records the earlier fixed `Some` conversion defect; its resolution does not resolve the remaining errors.

Rust library emission for the validation probe also succeeds. Compiling it with the leaf-enabled runtime fails with 21 errors: eleven `E0308` type mismatches, one `E0605` invalid cast and nine `E0382` uses after move. The Faber validation test passing does not establish that the generated Rust validator is usable. No validation is bypassed or replaced in this experiment.

To reproduce from a checkout containing those fixes, select the patched compiler and the parent directory containing the patched `norma` provider, then run:

```sh
faber test --library-home <provider-parent> docs/design/range-evidence/lir-envelope.fab
faber test --library-home <provider-parent> docs/design/range-evidence/lir-validation.fab
faber emit -t rust --library --library-home <provider-parent> docs/design/range-evidence/lir-envelope.fab > generated.rs
faber emit -t rust --library --library-home <provider-parent> docs/design/range-evidence/lir-validation.fab > generated-validation.rs
```

Place `generated.rs` as the library source of an isolated Cargo package with a dependency named `faber` on this repository's `faber-rt-rust` package, then run a targeted `cargo check`. The errors above are from that compilation, not Faber test failures. Compiler and provider must be from the same fixes described above; baseline output can fail earlier for different reasons.

## Next step

Resolve the generated decoder and validator type, cast and ownership errors; regenerate and compile both actual consumers. Then extend conversion as a fallible, exhaustive mapping of IDs, constants, types, instructions, terminators, block hints, sections, data and entry roles. Reject unsupported or unrepresentable input, preserve exact values and authentic header requirements including unknown tags, and validate both sides at the trust boundary. Compare valid, malformed and unsupported inputs with standalone decoding and capability refusal. Source validation alone does not establish conversion equivalence.

The sealed input is scoped to the provider call. An owned conversion copies data and must not retain borrowed compiler state. Demonstrating no text serialization and demonstrating zero copying are separate tasks. Standalone parity, generated ISA execution, canonical-byte parity and allocation behavior remain unverified.

A separate integrated ISA generation experiment reported by the parallel investigation emitted 1,525,084 bytes of Rust using the updated Stage-1. A metadata-only Rust compilation against the leaf-enabled runtime failed with 902 diagnostics, including a missing `crate::lir::LirInst` and method errors on `Rc<RefCell<HashMap<...>>>`; many diagnostics may be cascading. This broader result is separate from the two minimal probes above and does not establish 902 independent defects.

## #1476 follow-up

The integrated ISA module now uses `emitters/isa/src/isa_lir.fab` for its local LIR adapter, avoiding the name collision with Norma's `lir` module. Stage-1 emits the full integrated Rust source. In a controlled compilation against the leaf-enabled runtime, that rename reduced the diagnostic count from 921 to 326. These are cascading diagnostics, not counts of independent root causes.

The remaining generated Rust blockers include malformed `crate::lir::types.CodecError` references, direct `.get` and `.contains_key` calls on `Rc<RefCell<HashMap<...>>>`, optional-value type mismatches, and uses after move. The typed host bridge and generated ISA route remain unverified; no public route has been switched.
