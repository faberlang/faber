//! LIR: a typed, target-independent SSA IR for Faber's CPU host and native ISA backends.
//!
//! LIR sits between MIR and every native CPU backend, mirroring the role of `radix-kir`
//! on the device/GPU side:
//!
//! ```text
//! HIR -> MIR -> LIR ----> Cranelift, LLVM, WASM, AArch64, x86-64, RISC-V
//!  |      ^
//!  +-> AIR +    MIR -> KIR ----> MSL, LLVM (NVPTX, AMDGCN), WGSL, Cranelift (CPU device)
//! ```
//!
//! # Settled decisions
//!
//! * **Crate isolation.** `radix-lir` has **no `radix-mir` edge**, direct or transitive.
//!   MIR-to-LIR lowering lives in a sibling crate (`radix-lir-lower`), and the test-only
//!   reference executor (`radix-lir-oracle`) depends on `radix-lir` alone so self-containment
//!   is enforced by Cargo.
//! * **CFG + SSA with block arguments.** Unlike `KIR` (structured AST for GPU printers),
//!   CPU backends own instruction selection and register allocation. Block arguments
//!   (Cranelift/MLIR style) map directly to Cranelift/LLVM, simplify liveness and regalloc
//!   for direct ISA backends, and stay simple to interpret in `radix-lir-oracle`.
//! * **Exact-and-fast integer arithmetic.** `MIR -> LIR` lowering lifts `fast_store`-style
//!   hot/cold splits out of Cranelift into LIR: hot paths use native overflow-checked ops
//!   ([`ir::IntOvfOp`]) and [`ir::BlockHint::Cold`] branches; cold blocks replay exact wide
//!   arithmetic (`I128` or runtime limb calls) so recoverable intermediates and trap
//!   diagnostics match the MIR oracle bit-for-bit.
//! * **Multi-return `⇥` error channel.** Functions may return up to two scalar values in v1
//!   (`(payload, err_tag)` in registers, zero DWARF unwinding), falling back to an explicit
//!   [`program::SlotKind::OutParam`] stack slot when the payload exceeds register width.
//! * **Neutral runtime ABI.** Runtime calls are plain typed [`program::Import`]s against
//!   `faber-rt-v1` with the `arena: Ptr` parameter threaded explicitly—no hidden-parameter
//!   magic in backends.
//! * **No escape hatch.** There is no `Intrinsic` or `TargetOp` node; every operation is a
//!   named [`ir::Op`].
//! * **Target-independent document.** Lowering and [`validate`] do not take a [`target::Target`].
//!   A program is written once. Target specifics live in the consumer: [`capability::report`]
//!   compares [`capability::required`] features (`V128`/`Simd128`, `Fma`, `I128Arith`, `MulOvf64`,
//!   and the rest of [`capability::Feature`]) with that consumer's own target and is not part of
//!   validation. [`program::Program`] does not store a [`target::TargetId`].
//! * **Canonical 8-byte pointers.** [`types::Ty::Ptr`] is [`types::CANONICAL_PTR_BYTES`] (8).
//!   `Bitcast` on a pointer is only `Ptr <-> I64`, and `PtrAdd` offsets are `I64`. WASM is not a
//!   LIR target (it is served from MIR); there is no 4-byte pointer form in this IR. Built-in
//!   64-bit [`target::Target`] rows share one profile (little-endian, 8-byte pointers, 16-byte stack
//!   alignment, 16-byte SIMD, two fast returns, every feature) and differ only in red zone, which
//!   lowering and validation do not read. A 4-byte-pointer consumer is still named by
//!   [`target::Target::wasm32`] (kept for [`capability::report`] and oracle `run_for_target`);
//!   [`types::Ty::byte_size`] with its `ptr_bytes`, [`types::Ty::ptr_int_ty`], and
//!   `Scalar::to_le_bytes(ptr_bytes)` are consumer-side ABI helpers, never read by lowering or
//!   validation, which use [`types::Ty::canonical_byte_size`]. Such a consumer narrows:
//!   `Ptr -> I64` zero-extends, `I64 -> Ptr` keeps the low 32 bits, `PtrAdd` wraps in 32 bits,
//!   and `Load`/`Store` of `Ty::Ptr` transfer 4 bytes.
//! * **Canonical S-expression format.** [`sexp`] provides the schema-gated `(lir (schema 1) ...)`
//!   round-trip codec and `+++ sexp lir` section formatter via `radix_sexp::sexp`.

pub mod capability;
pub mod ir;
pub mod program;
pub mod semantics;
pub mod sexp;
pub mod target;
pub mod types;
pub mod validate;

pub use capability::{CapabilityReport, Feature, Requirement};
pub use ir::{
    AtomicOp, BitOp, Block, BlockHint, BlockId, CmpOp, Constant, ConvertOp, DataId, FloatBinOp,
    FuncId, ImportId, Inst, IntBinOp, IntOvfOp, IntSatOp, Op, Ordering, SlotId, SwitchCase, Term,
    ValId,
};
pub use program::{DataObject, Entry, EntryKind, Function, Import, Program, SlotKind, StackSlot};
pub use target::{Endian, Target, TargetId};
pub use types::{
    AlignFact, CANONICAL_PTR_BYTES, CallConv, LaneTy, MAX_FAST_RETURNS, MemFlags, RoundingMode,
    Sig, TrapKind, Ty,
};
pub use validate::{ValidatedLir, ValidationError, validate};
