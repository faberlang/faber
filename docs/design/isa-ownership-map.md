# ISA ownership map

This document records the current ownership boundaries in the in-tree pure-Faber
ISA emitter. It is an inventory for #1901 and does not create a new public wire
format, target, CLI route, or default provider. The eventual ISA boundary can
reuse the records and passes listed here while making their contracts explicit.

## Boundary in one sentence

Norma owns decoding and canonical LIR validation. `emitters/isa/src/isa_lir.fab`
projects that validated LIR into mutable emitter records. `opt.fab` mutates
those records for target-neutral simplification and allocation preparation.
`aarch64.fab` and `x86_64.fab` choose ABI locations, lower operations, and
encode instructions. `macho.fab` and `elf.fab` write the final relocatable
objects. The host owns plugin dispatch, file publication, and linking.

## Trace of two representative inputs

The trace below uses the existing scalar diamond fixture in
[`reg_loop_diamond.fab`](../../emitters/isa/src/reg_loop_diamond.fab). Its
`diamond_payload()` contains four functions with a conditional, local slots,
and a trapping division arm. The call path is the same for the indirect-call
fixture in [`reg_ops_indirect.fab`](../../emitters/isa/src/reg_ops_indirect.fab).

### Input and projection

1. The fixture or the plugin host calls `object.emit_payload` in
   [`object.fab`](../../emitters/isa/src/object.fab). The `arch` string selects
   the AArch64 or x86-64 route. Assembly uses the corresponding
   `emit_assembly_*` function and shares the same lowering below.
2. The selected public compiler function, such as
   `aarch64.compile_lir_sexp_to_macho_with_tokens` or
   `x86_64.compile_lir_sexp_to_elf_with_tokens`, calls
   `isa_lir.parse_program_sexp`.
3. `parse_program_sexp` uses the bounded Norma LIR decoder. The decoder checks
   the envelope and creates a `DecodedLir`. `convert_program` then checks the
   header requirements, validates the canonical program, derives feature tags
   from the typed program, and checks them again.
4. `convert_program` copies data, imports, functions, blocks, instructions,
   terminators, and entries into `LirProgram`. `convert_inst`, `convert_block`,
   and `convert_func` translate typed IDs and types into the emitter's string
   names and mutable lists. Authored data and function section placement is
   refused before target lowering. The direct typed route calls
   `compile_lir_decoded` and enters the same `convert_program` seam without
   decoding text.

### Diamond and call lowering

1. `lower_projected_program` in each native module builds symbol maps, resolves
   entry exports, lays out data, and visits every projected function. A `main`
   entry receives a private body symbol plus a generated entry adapter. Explicit
   non-main entries receive global aliases. This is symbol and entry policy,
   not an ISA optimization.
2. Each function enters `lower_function`. It first calls
   `lir.check_scalar_int_func`, which is the current scalar path gate. With
   `opt_basic`, it mutates a local `LirFunc` through
   `opt.optimize_function_lir`, computes target-specific immediate constants
   and fused-value elision, and orders blocks with `lir.order_blocks`.
3. `opt.optimize_function_lir` performs slot initialization propagation,
   intra-block slot forwarding, constant comparison narrowing, dead-store and
   pure-operation elimination, empty-jump threading, pure-diamond if
   conversion, block merging, simple-loop rotation, counted-loop unrolling,
   bounded modular-add rewriting, and a final trapping-aware select sink. The
   `reg_loop_diamond` test asserts that pure diamonds become one-block
   functions with `select`, while the guarded division remains a multi-block
   conditional.
4. The target module selects an allocation plan. AArch64 calls
   `allocate_aarch64`; x86-64 calls `allocate_x86_64`. Both return the shared
   `opt.AllocPlan`, but each computes a different register pool and reserves
   different scratch, argument, return, and callee-saved locations. The
   `--opt=none` path calls `opt.allocate_baseline` and keeps values and slots in
   frame storage. The target then shifts stack offsets for outgoing call
   arguments.
5. The target lowerer walks each instruction in `lower_inst`. A scalar diamond
   reaches comparison, branch, select, and move helpers. A direct call loads
   arguments using `abi.compute_darwin_args` or `abi.compute_sysv_args`, emits a
   symbol call, and stores results. An indirect call loads the callee into a
   reserved scratch register, uses the signature carried by the instruction,
   and stores its results through the same ABI-specific helpers. `copies.schedule`
   supplies the simultaneous block-argument transfer sequence and uses the
   target's scratch location to break cycles.
6. The target emitter accumulates machine words or bytes, labels, fixups, and
   relocations. `lower_projected_program` packages those buffers with data and
   symbol records into `MachOInput` or `ElfInput`. `macho.emit_arm64_object` or
   `elf.emit_x86_64_object` owns section headers, symbol tables, relocation
   sections, alignment, and final object bytes. Linking remains outside this
   emitter.

The trace shows the current architectural seam. The mutable `LirFunc` survives
from projection through optimization and into target lowering, so a future
first-class ISA value must decide which mutations are legal before a target
profile is selected. The existing path does not yet have a verifier between
optimization, allocation, and encoding.

## Current ownership table

| Boundary or decision | Current owner | Input and output | Mutation or invariant | Needs target facts? | Candidate ISA ownership |
| --- | --- | --- | --- | --- | --- |
| Wire envelope and bounded decode | Norma LIR codec, called by `isa_lir.parse_program_sexp` | LIR bytes or a document payload to `DecodedLir` | Bounds, schema family, section shape, and codec errors are checked. | No | Keep in LIR and expose a validated input contract. |
| Canonical LIR validation | Norma LIR validator, called by `convert_program` | `Program` to validation errors | IDs, references, types, signatures, block arguments, and operation shapes must be valid before projection. | No | Keep in LIR. ISA consumes a proof or explicitly validates its own adapter precondition. |
| Required-feature derivation | Norma encoder metadata plus `check_canonical_requires` | Typed program or header to accepted/refused feature set | Header tags are sorted and unique. Typed callers cannot hide required features. | Consumer capability set, not instruction selection | ISA profile checks can consume this result. |
| Typed-to-mutable projection | `isa_lir.convert_program`, `convert_func`, `convert_block`, and `convert_inst` | `DecodedLir` to `LirProgram` and nested records | IDs and types become strings. Lists are copied. Authored section placement is refused. | Current support list, but no register facts | Initial ISA adapter. Replace generic strings with typed values incrementally. |
| Value and terminator traversal | `isa_lir.inst_used_vals`, `term_used_vals`, `term_targets`, `collect_val_types`, `find_block_idx`, `order_blocks` | Mutable LIR records to maps and block order | The current helpers assume the projected records are internally consistent. `order_blocks` puts `bb0`, normal blocks, then cold blocks. | Cold layout is a target-policy input only when layout matters | Shared ISA graph utilities with explicit validity checks. |
| Scalar path gate | `isa_lir.check_scalar_int_func` | Function to success/refusal | Only scalar integer parameters, results, block parameters, result types, loads, and conversion targets pass this gate. Other operation families are checked later by target lowerers. | The supported operation set is target-dependent today | ISA capability classification should replace scattered late refusals. |
| Slot promotion and forwarding | `opt.find_promotable_slots`, `propagate_single_init_entry_slots`, `forward_intrablock_slots` | `LirFunc` to mutated slots and values | Promotion requires local, non-escaping, uniform-width storage. Calls, volatile accesses, address escapes, and incompatible widths block promotion. | Register availability and call clobbers affect final placement, not the proof of promotability | Target-neutral ISA optimization, with an explicit effect model. |
| Dead stores and pure-operation elimination | `opt.eliminate_dead_stores_and_pure_ops` | `LirFunc` to mutated instruction lists and substitutions | Uses value use counts, operation purity, and trap/effect rules. It must retain observable stores, calls, and trapping operations. | Target lowering must preserve trap and effect semantics | Shared ISA pass, verified against the original operation IDs. |
| CFG simplification and if conversion | `opt.thread_empty_jumps`, `if_convert_pure_diamonds`, `merge_single_pred_blocks` | `LirFunc` to changed blocks, edges, and `select` operations | A diamond can become a select only when both arms are pure and non-trapping. The division guard in the fixture remains conditional. | Target facts are needed for the eventual select implementation, not for this safety proof | Shared ISA simplification with an effect-aware verifier. |
| Loop transforms | `opt.rotate_simple_loops`, `unroll_small_counted_loops`, `rewrite_bounded_mod_add_loops` | `LirFunc` to changed loops and generated values/blocks | Rewrites are gated by recognized loop shape and value bounds. New IDs are allocated in the mutable function. | Code-size and instruction-cost policies vary by target | Shared ISA transforms only when their legality and cost inputs are explicit. |
| Immediate folding and elision | `aarch64.compute_foldable_imm_consts`, `x86_64.compute_foldable_imm_consts`, and each `compute_fused_elided_vals` | Function to constants and values omitted from normal emission | The value remains semantically available through a constant or fused instruction. Immediate range, width, and encoding constraints differ. | Yes, target immediate ranges and instruction forms | Target profiles and instruction selectors, after shared ISA optimization. |
| Parallel block-argument copies | `copies.schedule`, called by both native lowerers | Source and destination locations to ordered `CopyStep` values | Transfers are simultaneous. Identity moves are omitted and cycles use a scratch location absent from both lists. | Yes, location class and scratch location | Shared algorithm over typed locations, with target-provided scratch constraints. |
| Baseline storage plan | `opt.allocate_baseline` | Function to `AllocPlan` | Every slot and value receives a stack offset, with 16-byte frame alignment and 16-byte placement for `i128`. | Alignment and frame ABI are target-sensitive at the boundary | ISA stack-plan representation, verified before a writer consumes it. |
| Native register allocation | `aarch64.allocate_aarch64`, `x86_64.allocate_x86_64`, and `opt.allocate_optimized` | Function, block order, register policy to `AllocPlan` | Linear scan records register or stack locations, promoted slots, use counts, callee-saved registers, and frame size. | Yes, register classes, reserved registers, calls, return locations, and scratch needs | Per-target register plan over common ISA operations. |
| Frame and outgoing call adjustment | `shift_alloc_plan_stack` and `max_outgoing_arg_bytes` in each target module | `AllocPlan` and function signature facts to adjusted offsets | Stack locations are shifted for outgoing arguments and frame size is realigned. | Yes, ABI stack alignment and argument area | Target ABI plan, separate from the shared virtual ISA. |
| Native ABI argument and return placement | `abi.compute_darwin_args`, `abi.compute_sysv_args`, plus target load/store helpers | Type lists and allocation plan to register/stack moves | The calling convention determines GPR, FP/vector, `i128`, and stack locations. | Yes, entirely | Target ABI lowering. Keep the calling convention in the typed ISA contract rather than infer it from symbol names. |
| Operation selection and machine lowering | `aarch64.lower_inst` and `x86_64.lower_inst`, with operation helpers | `LirInst`, `AllocPlan`, symbols, and target constants to emitter buffers | Checks operation, type, width, and target restrictions while emitting instructions. Produces labels, fixups, and relocations. | Yes, entirely | Target-specific instruction selection over verified ISA plans. |
| Machine buffer and fixups | `ArmEmitter` and `X86Emitter` | Selected instructions to words or bytes, labels, fixups, relocations | Buffers are mutable. Labels are resolved after function lowering; unresolved symbols become relocations. | Yes | Target-specific encoding state. |
| Symbol, entry, and data layout | `lower_projected_program`, `layout_data_objects`, and target symbol helpers | Program records to symbol maps, sections, entry adapters, and relocation inputs | Names are sanitized and disambiguated. Main gets an adapter. Explicit exports get aliases. Authored sections are refused. | Yes for object format and ABI | Target object preparation. Keep semantic entry identity separate from output symbol names. |
| Relocatable object format | `macho.emit_arm64_object` and `elf.emit_x86_64_object` | `MachOInput` or `ElfInput` to object bytes | Owns headers, sections, symbol tables, relocation records, alignment, and section offsets. | Yes, format-specific | Target container writer. It should consume a verified object plan and never rediscover machine semantics. |
| Plugin protocol and publication | `protocol.fab`, `main.fab`, and the host CLI | CLI/document and emitter result to protocol response | Refusals are JSON on stderr. The host owns output publication and linking. | Target capability negotiation | Keep outside the ISA IR. |

## Records to reuse, extend, or retire

| Record | Current role | Decision for an ISA boundary |
| --- | --- | --- |
| `LirSlot`, `LirImport`, `LirInst`, `LirSwitchCase`, `LirBlock`, `LirFunc`, `LirData`, `LirProgram` | Mutable projection of canonical LIR used by every current native lowerer | Reuse as the first implementation substrate, then replace lossy string fields with typed values and stable origin IDs. `LirProgram` currently omits the program name. `LirImport` and `LirFunc` omit the source calling convention. Those facts must be retained or refused before the boundary is considered complete. |
| `AllocPlan` | Shared map-based register/stack result consumed by both native targets | Keep the conceptual split between virtual values, slots, registers, and stack locations. Replace untyped maps with a verified plan that records register classes, widths, fixed constraints, live ranges, clobbers, and frame facts. A stack-machine consumer must not receive a fictitious physical register file. |
| `CopyStep` | Target-independent parallel transfer pair | Reuse the scheduling algorithm. Generalize `src` and `dst` to typed locations and make scratch constraints an explicit profile input. |
| `ArmEmitter` and `X86Emitter` | Mutable target instruction buffers | Keep as target-private encoding state. They are not the ISA representation. |
| `MachOInput` and `ElfInput` | Target object-writer inputs | Keep as format-private writer inputs. They should be built from a verified target plan rather than from raw mutable LIR. |
| String operation tags and string value IDs | Convenient current projection representation | Retire as the long-term ISA contract. They make width, origin, calling convention, and capability requirements implicit. Preserve textual dumps as diagnostics, not as the in-process semantic representation. |

## Target facts and transformation placement

The current split has three classes of decisions.

| Decision | Current placement | Target fact required | Placement rule |
| --- | --- | --- | --- |
| Whether a rewrite preserves effects and traps | `opt.fab` | LIR operation semantics and effect facts | Keep in shared ISA only after the verifier can prove the condition. |
| Whether an operation is legal for a target | Late checks in `check_scalar_int_func` and both `lower_inst` functions | Profile features, widths, ABI, and runtime requirements | Move to an explicit ISA capability decision that yields a native form, an expansion, a runtime requirement, or a refusal. |
| Which machine instruction realizes a legal operation | `aarch64.fab` or `x86_64.fab` | Instruction set, register classes, immediate ranges | Keep in the target selector and encoder. |
| Where a value lives | `AllocPlan` and target allocator | Register classes, liveness, calls, fixed operands, stack alignment | Keep in a verified target plan. |
| How branches transfer block arguments | `copies.schedule` plus target move helpers | Location kinds and scratch availability | Keep the scheduling algorithm shared and location realization target-specific. |
| How symbols and sections are written | `lower_projected_program`, `macho.fab`, `elf.fab` | ABI, object format, relocation model | Keep in the target container path. |

## AMD precedent and LLVM boundary

The architectural precedent is the direct AMD family. Its lowering produces a
family-specific virtual program and binding plan, then performs legalization,
liveness, allocation, verification, and encoding within that family. The
important precedent is the explicit representation and checks between portable
input and the final encoder. AMD's wavefront rules, register classes, and
GPU-specific operations remain AMD-owned.

ISA should follow that shape for direct instruction-set targets while defining
its own contract for both register machines and a Wasm operand-stack consumer.
The AMD LLVM route remains a separate provider and comparison path. It should
not become an implicit owner of ISA records or target-neutral ISA passes.

## Verification anchors

The following existing tests provide focused checks for the map.

| Question | Existing anchor |
| --- | --- |
| Do pure diamonds simplify while a trapping arm stays conditional? | `reg_loop_diamond.fab`, especially `converts pure diamonds but preserves the trapping division guard` |
| Does a call exercise symbol and result placement? | `reg_legacy_scalar.fab` and `reg_legacy_wide_calls.fab` |
| Do indirect calls carry a typed signature and use a table or foreign callback? | `reg_ops_indirect.fab` |
| Does the same projection serve document and typed input? | `object.fab` tests for `emit_payload` and `emit_program` |
| Do the two native paths produce their own object formats? | `reg_native.fab`, `reg_diff_cfg.fab`, and `reg_diff_traps.fab` |
| Does parallel transfer preserve swaps and chains? | `copies.fab` tests for `parallel_copy_breaks_swap_cycle` and `parallel_copy_orders_chain_without_scratch` |

These tests establish current behavior. They do not yet prove a first-class ISA
boundary because there is no independent verifier between optimization,
allocation, and encoding, and because target lowerers still consume mutable
projected LIR directly.
