//! The KIR printer for Cranelift (the CPU device): [`radix_kir::Program`] to
//! native lane-chunk executors, plus the CLIF text it was printed to.
//!
//! The CPU device runs the same kernel IR as the GPUs. This printer lowers
//! the **lane-grid, barrier-free, one-dimensional** subset (design unit 9a),
//! and refuses everything else by name ([`PrintError::NotImplemented`]);
//! nothing is approximated.
//!
//! # The kernel ABI
//!
//! A printed stage is the same machine entry as today's MIR-to-Cranelift lane
//! kernels ([`crate::kernel::abi`]): `(lane_start, lane_end, args, args_len,
//! status_out)`, one `PackedArgRepr` row per binding, a three-word status
//! record, the lane loop inside the body. [`compile_lane_stage`] returns the
//! finalized [`LaneKernelJit`] with the stage's [`PrintedStage`]; the
//! dispatcher calls `entry()` with one row per `bindings` slot.
//!
//! * **Slots.** A binding's slot is its row: the kernel's parameters in
//!   declaration order, then the program scratch the stage touches (in name
//!   order), as in the LLVM printer. A `Buffer` row's `read` view is what
//!   loads observe (the launch snapshot) and its `scratch` view is what
//!   stores write (the private copy); `len` bounds both. An `Extent` row is
//!   one little-endian `u32`, a `Scalar` row its inline bytes, a `Range` row
//!   the two `u32` words `[first, end)` the runtime rewrites per partition.
//! * **Lanes.** The chunk interval is the position in the one-dimensional
//!   grid: `ThreadId(X) = lane % G`, `GroupId(X) = lane / G`, `GroupSize(X)
//!   = G` for the launch's workgroup size `G`. A split stage's window is the
//!   body's business: it adds the `Range` window's `first` to its position
//!   and does nothing at or past `end` (the chunk interval is the
//!   partition's own share of the grid).
//! * **Status.** `Fault { code }` is a recoverable status: the faulting lane
//!   and `detail = code`, the fault-record slot. A zero integer divisor, a
//!   store or conversion that does not fit its destination (every policy but
//!   saturating and wrapping), a non-finite trapping float, a `d64` store
//!   with the sticky `bad` flag set, and a 64-bit overflow of exact integer
//!   arithmetic are `FATAL_ARITHMETIC`. An index outside its buffer's
//!   `len / element` cells is `FATAL_BOUNDS`, checked before the address is
//!   formed. A chunk stops at its first faulting lane (the lowest), as the
//!   CPU runtime's prefix rule needs.
//!
//! # Numbers
//!
//! Integers travel as exact `i64` (a result that leaves 64 bits is a fatal
//! arithmetic status, never wrapped); width limits apply at a store or a
//! `Convert`, with the destination's policy. A `u64` value is exact up to
//! `2^63 - 1` (index and offset arithmetic); one above that has no carrier
//! and is the same fatal status, and a conversion to `u64` of a negative
//! value is fatal under every policy but saturating. `f32` and `f64` are
//! native.
//! Four `f32` lanes travel packed in one Cranelift `f32x4` value: a `W4`
//! load or store is one vector memory access, `Extract` is `extractlane`, and
//! an `Fma` over four lanes is one vector fused multiply-add, lane for lane
//! the bits of four scalar ones. An `Fma` whose multiplicand is one scalar of
//! the addends' element type splats it once and then fuses, which is how a
//! row of a product adds four columns a step.
//! `Math` is the host libm (`HostExact`). Cranelift never contracts
//! `a * b + c`, so only an explicit `Fma` fuses, which satisfies both
//! determinism modes. A load reads the launch snapshot, except for a cell of a
//! row this lane provably stores to itself, which reads its own private copy
//! (see `lane::Lane::owns_cell`): the private copy is shared by every lane of a
//! chunk, so another lane's cell always reads the snapshot.
//!
//! # Refused by name
//!
//! `u64` cells and scalar parameters (the carrier is a signed 64-bit word),
//! vector buffer elements and vector scalar parameters, packed elements, shared and
//! private arrays, barriers, atomics, fences, folds other than the serial
//! float ones below, scans, matrix fragments, subgroup operations other than the
//! subgroup fold (the subgroup is one lane), `Erf`, `toward_zero` conversions to a
//! float, conversions to `bf16` as a value (a store narrows it), a store of
//! `f64` into a `bf16` cell, the detail of a recoverable fault (a fatal fault's
//! detail, the offending index, is dropped: its status names the reason and the lane),
//! raw-bits conversions, an integer `Dot`, and launches with more than one dimension.
//!
//! # Folds
//!
//! A serial fold (scope `Serial`, a defined order, `f32` or `f64`) of `Sum`,
//! `Product`, `Max` or `Min` lowers in place: a lane that reaches it reduces
//! the whole domain, in the order the node defines (module `fold`). A row
//! statistic one lane per row is the use. A wider scope, a grid stage, a
//! hardware order and every other operation are refused by name.
//!
//! # Records and `d64`
//!
//! The IR has no operation on a record's fields or on `Decimal128` yet, so
//! both are whole values: a load gives a pointer into the launch snapshot, a
//! `Let`, `Var`, `Assign` or `Select` of one carries its bytes, and a store
//! copies them into the row's private copy. A `Decimal128` store with its
//! sticky `bad` flag word (offset 20) set is the fatal arithmetic status.
//! The oracle refuses non-scalar buffer elements, so these are tested against
//! expected bytes.

use cranelift_codegen::Context;
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId, Module, default_libcall_names};
use radix_kir::printer::{
    Artifact, PrintError, Printed, PrintedStage, Printer, admit, kernel_stages_only,
};
use radix_kir::{Program, Target, TargetKind};
use std::collections::BTreeSet;

use crate::kernel::{ChunkEntry, LaneKernelJit, define_error, host_isa};

mod decimal;
mod expressions;
mod fold;
mod lane;
mod math;
mod memory;
mod numeric;
mod packed;
mod statements;
mod values;

#[cfg(test)]
#[path = "kir/aggregate_test.rs"]
mod aggregate_tests;
#[cfg(test)]
#[path = "kir/decimal_test.rs"]
mod decimal_tests;
#[cfg(test)]
#[path = "kir/fold_test.rs"]
mod fold_tests;
#[cfg(test)]
#[path = "kir/lane_test.rs"]
mod lane_tests;
#[cfg(test)]
#[path = "kir/numeric_test.rs"]
mod numeric_tests;
#[cfg(test)]
#[path = "kir/product_test.rs"]
mod product_tests;
#[cfg(test)]
#[path = "kir/refusal_test.rs"]
mod refusal_tests;
#[cfg(test)]
#[path = "kir/row_test.rs"]
mod row_tests;
#[cfg(test)]
#[path = "kir/statements_test.rs"]
mod statements_tests;

const PRINTER: &str = "clif";

/// A feature this crate will never support (language rule, target or ABI limit,
/// or operator ruling).
fn impossible(feature: impl Into<String>) -> PrintError {
    PrintError::impossible(feature, PRINTER)
}

/// A valid feature this crate has not implemented yet.
fn not_yet(feature: impl Into<String>) -> PrintError {
    PrintError::not_yet(feature, PRINTER)
}

/// An internal consistency error, not a feature refusal.
fn internal(feature: impl Into<String>) -> PrintError {
    PrintError::internal(feature, PRINTER)
}

/// The Cranelift KIR printer.
#[derive(Debug, Clone, Copy, Default)]
pub struct ClifPrinter;

impl Printer for ClifPrinter {
    fn kind(&self) -> TargetKind {
        TargetKind::Cranelift
    }

    /// Lower every stage and return the CLIF text, with each stage's entry
    /// symbol, launch and bindings. The text is the lowering's output before
    /// code generation; [`compile_lane_stage`] is what runs.
    fn print(&self, program: &Program, target: &Target) -> Result<Printed, PrintError> {
        admit(program, target, self.kind(), PRINTER)?;
        kernel_stages_only(program, PRINTER)?;
        let mut module = new_module()?;
        let mut taken = BTreeSet::new();
        let mut text =
            String::from("; Generated from KIR by the Cranelift printer. Do not edit.\n");
        let mut stages = Vec::new();
        for index in 0..program.stages.len() {
            let entry = unique_entry(program.stages[index].name(), &mut taken);
            let lowered = lane::lower_stage(&mut module, program, index, &entry)?;
            text.push('\n');
            text.push_str(&lowered.context.func.display().to_string());
            stages.push(lowered.stage);
        }
        Ok(Printed {
            artifact: Artifact::Text(text),
            stages,
            extent_map: program.extent_map.clone(),
            scratch: program.scratch.clone(),
        })
    }
}

/// A compiled stage: the native chunk executor and what the dispatcher binds.
pub struct KirLaneStage {
    jit: LaneKernelJit,
    /// The entry symbol, launch and one binding per row of `args`.
    pub stage: PrintedStage,
}

impl KirLaneStage {
    /// The native chunk entry: call it with the chunk's lane interval, one
    /// `PackedArgRepr` row per [`PrintedStage::bindings`] slot, and a
    /// three-word status record. The native-boundary contract of
    /// `radix-device-cpu` applies. The stage must outlive every call.
    #[must_use]
    pub fn entry(&self) -> ChunkEntry {
        self.jit.entry()
    }
}

/// Print stage `stage` of `program` and compile it to a native chunk executor
/// for the host.
///
/// # Errors
///
/// [`PrintError::Invalid`] or [`PrintError::Refused`] when the program does
/// not validate for `target`, and [`PrintError::NotImplemented`] for a
/// construct outside the lane-grid subset (see the module documentation) or a
/// stage index that is not in the program.
pub fn compile_lane_stage(
    program: &Program,
    target: &Target,
    stage: usize,
) -> Result<KirLaneStage, PrintError> {
    admit(program, target, TargetKind::Cranelift, PRINTER)?;
    kernel_stages_only(program, PRINTER)?;
    if stage >= program.stages.len() {
        return Err(internal(format!("stage {stage}, which the program lacks")));
    }
    let mut module = new_module()?;
    // The entry the printer gave the stage: unique among the stages before it.
    let mut taken = BTreeSet::new();
    let mut entry = String::new();
    for earlier in &program.stages[..=stage] {
        entry = unique_entry(earlier.name(), &mut taken);
    }
    let mut lowered = lane::lower_stage(&mut module, program, stage, &entry)?;
    module
        .define_function(lowered.id, &mut lowered.context)
        .map_err(|error| internal(format!("code generation: {}", define_error(error))))?;
    module
        .finalize_definitions()
        .map_err(|error| internal(format!("code generation: {error}")))?;
    let code = module.get_finalized_function(lowered.id);
    // SAFETY: the function was declared with the chunk entry's signature
    // `(u32, u32, *const PackedArgRepr, usize, *mut u32) -> void` and the
    // image is kept alive by the `LaneKernelJit` that takes the module.
    let entry_fn: ChunkEntry = unsafe { std::mem::transmute::<*const u8, ChunkEntry>(code) };
    // SAFETY: `entry_fn` points into `module`'s finalized code.
    let jit = unsafe { LaneKernelJit::from_finalized(module, entry_fn) };
    Ok(KirLaneStage {
        jit,
        stage: lowered.stage,
    })
}

/// The result of lowering one stage into a module, before code generation.
pub(crate) struct Lowered {
    pub id: FuncId,
    pub context: Context,
    pub stage: PrintedStage,
}

fn new_module() -> Result<JITModule, PrintError> {
    let isa = host_isa().map_err(|error| internal(format!("the host ISA: {error}")))?;
    let mut builder = JITBuilder::with_isa(isa, default_libcall_names());
    builder.symbols(crate::lower::jit_libcall_symbols());
    builder.symbols(math::libm_symbols());
    builder.symbols(decimal::symbols());
    builder.symbols(packed::symbols());
    Ok(JITModule::new(builder))
}

/// An entry symbol from a kernel name: letters, digits and underscores only.
fn unique_entry(kernel: &str, taken: &mut BTreeSet<String>) -> String {
    let stem: String = kernel
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let base = format!("kir_{stem}");
    let mut entry = base.clone();
    let mut suffix = 1u32;
    while !taken.insert(entry.clone()) {
        suffix += 1;
        entry = format!("{base}_{suffix}");
    }
    entry
}
