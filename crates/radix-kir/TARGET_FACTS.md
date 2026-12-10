# Built-in target and capability fact review

Reviewed 2026-11-11. These are compiler target-family contracts, not device
queries and **not evidence that a KIR printer implements every advertised
operation**. Runtime admission must still match the target row. `unverified`
means no hardware/spec verification was performed for this review; do not turn
it into a runtime guarantee. This inventory covers every `Target` field.

## Sources and field rows

Paths below are relative to `crates/`.

| Row / fields | Value | Source or verification status |
| --- | --- | --- |
| All: identity / kind | `metal`, `nvptx-sm80`, `amdgcn-gfx942`, `wgsl`, `cranelift` | KIR naming policy, `radix-kir/src/target.rs::{TargetId,TargetKind,Target::builtins}`; AMD architecture name/parser moved from `radix-kir-llvm/src/target.rs::AmdgcnArch` into KIR, not duplicated |
| All: fill.grid_partial_cap | 1024 | Builder policy from `radix-mir/src/kernel_plan/plan.rs` grid-reduction partial cap; hardware-independent, not a device limit |
| All: fill.gemv_rows_per_workgroup | 8 | **Unverified as a universal policy.** The retired MIR Metal emitter selected 4 rows below 1024 and 8 otherwise; that policy was deleted with the emitter. The KIR skeleton's fixed 8 is a recipe default, not launch equivalence proof; a future fill migration must retain the shape-dependent policy |
| Metal: subgroup_width, max_workgroup, shared_bytes | 32, 1024, 32 KiB | Apple-family assumptions from [Metal feature-set tables](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf); **unverified for an arbitrary bound device**, must match runtime facts |
| Metal: max_grid, shared_banks, max_private_bytes | u32::MAX per axis, none, none | **Unverified** grid limit; banking/private-memory limit unknown (none is not zero) |
| Metal: shared_pad | 0 | KIR builder policy, no hardware banking claim |
| Metal: vector_width_bytes, vector_align | 16, element | KIR builder policy; 16-byte preferred width is not maximum device vector width |
| Metal: uniform_control_required | false | KIR subgroup-control policy; **unverified** for all subgroup operations/device families; workgroup barriers always need uniform control independently |
| Metal: fragments | f32 8x8x8 exact, default and relaxed | KIR fragment table (`f32` 8x8x8 as `simdgroup_float8x8`); **unverified as a universal device capability** |
| Metal: math_library | precise / fast | `radix-kir-msl/src/kir.rs` math selection; feature-specific refusal still applies |
| NVPTX: subgroup_width, max_workgroup, max_grid | 32, 1024, [2^31-1,65535,65535] | [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/), compute capability technical specifications (sm_80 contract); not measured here |
| NVPTX: shared_bytes, shared_banks | 48 KiB default allocation, 32 x 4 bytes | CUDA programming guide shared-memory and technical-specification tables; 48 KiB is a conservative non-opt-in allocation, not total SM capacity |
| NVPTX: shared_pad | 1 | **Unverified** builder padding policy; not a hardware property |
| NVPTX: vector_width_bytes, vector_align | 16, natural | [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/), vector memory instructions and natural alignment; preferred width is builder policy |
| NVPTX: uniform_control_required | false | **Unverified** subgroup-control policy; individual shuffle masks/convergence must still be correct |
| NVPTX: fragments | f32/tf32 16x8x8 relaxed only | PTX ISA `mma.sync.aligned.m16n8k8` tf32 form; reduced precision is not default-tier f32 semantics |
| NVPTX: math_library | libdevice | `radix-kir-ptx` math lowering; [libdevice](https://docs.nvidia.com/cuda/libdevice-users-guide/) numeric contracts |
| NVPTX: max_private_bytes | 512 KiB | CUDA programming guide local-memory-per-thread limit; actual kernel stack/resource admission still required |
| AMDGCN: architecture, identity, max_workgroup | Gfx942, amdgcn-gfx942, 1024 | Single KIR `AmdgcnArch` type, re-exported by `radix-kir-llvm/src/target.rs`; LLVM `amdgpu-flat-work-group-size="1,1024"` consumes the same fact. LLVM emission methods remain in LLVM |
| AMDGCN: subgroup_width | 64 | Existing LLVM `+wavefrontsize64` target-feature pin in `radix-kir-llvm/src/target.rs`; 32-lane shuffle cooperation there is a separate algorithm choice |
| AMDGCN: shared_bytes | 64 KiB | CDNA3 LDS family assumption; **unverified against a bound device** in this review |
| AMDGCN: max_grid, shared_banks, shared_pad | u32::MAX per axis, 32 x 4 bytes, 1 | **Unverified**, including padding policy |
| AMDGCN: vector_width_bytes, vector_align, uniform_control_required, max_private_bytes | 16, natural, false, none | **Unverified** preferred vector width/alignment/control assumptions; no declared private-memory cap |
| AMDGCN: fragments | f32 16x16x4 exact at default; xf32 16x16x8 relaxed | **Unverified** KIR table against generated MFMA code/hardware; check AMD CDNA3 ISA MFMA forms when that printer lands |
| AMDGCN: math_library | OCML | `radix-kir-llvm/src/printer/intrinsics.rs` AMD math selection; individual KIR lowering support remains unverified |
| WGSL: subgroup_width | 1 | Policy: assume no subgroup feature, not a claim about physical subgroup width |
| WGSL: max_workgroup, max_grid, shared_bytes | 256, 65535 per axis, 16 KiB | Verified 2026-11-20 against the [WebGPU limits](https://www.w3.org/TR/webgpu/#limits) table's `Default` column (`maxComputeInvocationsPerWorkgroup` 256, `maxComputeWorkgroupsPerDimension` 65535, `maxComputeWorkgroupStorageSize` 16384 bytes); the portable floor, **no actual adapter queried** |
| WGSL: shared_banks, shared_pad, max_private_bytes | none, 0, none | Banking/private cap unknown; zero padding is builder policy |
| WGSL: vector_width_bytes, vector_align, uniform_control_required | 16, natural, true | [WGSL](https://www.w3.org/TR/WGSL/) uniformity rule verified 2026-11-20 (a barrier call site must be uniform, error severity); vector layout and the 16-byte preferred width are policy |
| WGSL: fragments, math_library | none, WGSL builtins | KIR policy; no matrix extension assumed; builtin numeric behavior from WGSL spec, not measured here |
| Cranelift: subgroup_width, fragments, math_library | 1, none, host exact | CPU route policy. `HostExact` names the host-math route; it does **not** promise correctly rounded transcendentals or mixed-target bit identity |
| Cranelift: max_workgroup, max_grid, shared_bytes | 1024, [u32::MAX,1,1], 32 KiB | **Unverified** skeleton limits; shared arrays are host storage, not hardware threadgroup memory |
| Cranelift: shared_banks, shared_pad, max_private_bytes | none, 0, none | CPU policy / no declared private cap |
| Cranelift: vector_width_bytes, vector_align, uniform_control_required | 16, element, false | **Unverified** preferred width/alignment; lane-grid/barrier-free design policy |

## Routine rows (`Target.routines`)

A routine row names a provider whose implementation serves one
`RoutineOpKind` at one element type. Every builtin row is empty today: a
routine stage is refused (`RoutineUnavailable`) until a target declares a
row. The planned first row is Accelerate `Gemm`/`F32` on the Cranelift row
(`accelerate_routines()`, [`ACCELERATE_GEMM_MIN_WORK`]); its `min_work`
floor is **provisional** and is to be set by measurement in the part that
wires the CPU provider. No source in this repository confirms an Accelerate
handoff yet.

| Routine | Metal / NVPTX / AMDGCN | WGSL | Cranelift | Source/status |
| --- | --- | --- | --- | --- |
| Gemm / F32 (Accelerate) | none | none | planned, **unverified** | Provider row exists in code; measured floor pending |

## Capability rows (every Feature)

`Feature` is a family-level expectation. `capability::report` computes program
requirements; a printer must independently refuse missing implementations by
name. In particular the minimal Metal KIR printer in
`radix-kir-msl/src/kir.rs` supports a much smaller subset than the legacy MIR
recipe emitter. This review does not widen any capability row.

| Features | Metal / NVPTX / AMDGCN | WGSL | Cranelift | Source/status |
| --- | --- | --- | --- | --- |
| SharedMemory | yes | yes | yes | Target-family storage policy; CPU host-buffer lowering **unverified** |
| WorkgroupBarrier | yes | yes | no | KIR printer and `radix-kir-llvm/src/target.rs` lowerings; WGSL uniformity spec. KIR printer coverage **unverified** |
| SubgroupFold, SubgroupBroadcast, SubgroupShuffle | yes | SubgroupFold only | SubgroupFold only | Legacy GPU cooperation algorithms / LLVM shuffle helpers; **unverified as complete KIR operation coverage**, no WGSL subgroup extension assumed. WGSL's and Cranelift's subgroup is one lane, so WGSL's printer lowers a subgroup fold over a private array and Cranelift's runs it as a serial fold in the defined order |
| AtomicWorkgroup, AtomicDevice | yes | yes | no | Family-level expectation, **unverified per type/op/scope**; WGSL core atomics are integer-only, so a feature bit alone is never sufficient admission |
| TileMma | yes, additionally needs fragment table | no | no | Fragment rows above; **unverified KIR printer coverage** |
| Dot | yes | yes | yes | Named KIR algorithm; native or ascending-Fma lowering contract, **unverified complete printer coverage** |
| MulHi | yes | no | yes | Integer wide-multiply algorithm expectation, **unverified complete printer coverage** |
| Decimal128 | yes | no | yes | Software carrier expectation, **unverified complete printer coverage**; WGSL lacks the assumed 64-bit carrier |
| Packed | yes | yes | yes | Storage-family expectation, **unverified**; ordinary Load/Store cannot yet express unpack/pack and type validation refuses it by name |
| Float64 | no / yes / no | no | yes | MSL/WGSL core lack f64; CUDA and host support f64. AMDGCN omits `Float64` and refuses `f64` pending a verified native path |
| Int64 | yes | no | yes | Core WGSL omits runtime 64-bit integer types (`i64`, `u64`, `b64`); Metal, CUDA/PTX, AMDGCN, and Cranelift support them |
| WideIntegerCarrier | no | no | no | No current KIR target advertises a carrier wider than the signed 64-bit word; `carrier.rs` refuses unproven signed-word arithmetic outside a faithful landing |
| WideUnsignedCarrier | yes | no | yes | The Metal KIR printer holds an exact `u32` product in `ulong`, where its value can pass `i64::MAX`; the Cranelift printer holds the product of two loaded `u32` cells in one `imul` as an unsigned word (`kir/words.rs`); WGSL keeps the signed 64-bit carrier |
| Scan | yes | no | no | GPU recipe expectation, **unverified complete KIR printer coverage**; absence on WGSL/CPU is intentional scope, not hardware impossibility |

## Validation boundaries

* `Kernel.signature` is the independent ABI snapshot. Native KIR construction
  snapshots declaration order; MIR migration must use
  `radix-kir-lower/src/signature.rs::{project,pin}` with a resource projection
  from coherent MIR type/layout facts. No lowerer in the current skeleton
  produces a MIR-derived body yet; those seams continue refusing by name.
* Lane-domain plain stores require a proved linear-X stripe partition, across
  all plain stores to the same storage object. Private storage is per thread;
  shared stripes use local thread ids; global/scratch stripes use global lane
  ids. Unknown/nonlinear/multidimensional mappings refuse, not pass silently.
  Atomics are exempt from that proof. Floating atomic addition requires at
  least relaxed and is never admitted for deterministic accumulation.
* Range expression encoding and packed ordinary accesses are still undefined
  by the skeleton; type checking refuses those expressions by name. The type
  checker does not pretend to implement their missing numeric semantics.
