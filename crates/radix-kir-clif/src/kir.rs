//! The KIR printer for Cranelift (the CPU device): [`radix_kir::Program`] to
//! native lane-chunk executors, plus the CLIF text it was printed to.
//!
//! The CPU device runs the same kernel IR as the GPUs. This printer lowers
//! the kernel programs the KIR recipes build for the Cranelift target — lane
//! grids and tensor expressions, row statistics, `Fma`-tiled products,
//! table-row gathers, whole-grid reductions — each as a
//! **lane-grid, barrier-free, one-dimensional** stage (design unit 9a), and
//! refuses every construct outside that subset by name
//! ([`PrintError::NotImplemented`]);
//! nothing is approximated.
//!
//! # The kernel ABI
//!
//! Like the MIR-to-Cranelift lane entry, a [`KirChunkEntry`] takes one
//! `PackedArgRepr` row per binding and loops over the chunk inside the body.
//! KIR uses 64-bit interval endpoints and a four-word status record.
//! [`compile_lane_stage`] returns the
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
// `Binding` is read only on the macOS host path; the Linux build imports it unused.
#[allow(unused_imports)]
use radix_kir::printer::{
    Artifact, Binding, BindingSource, PrintError, Printed, PrintedStage, Printer, admit,
    kernel_stages_only,
};
use radix_kir::{Program, StageWork, Target, TargetKind};
use std::collections::BTreeSet;

use crate::{LaneKernelJit, define_error, host_isa};

mod decimal;
mod expressions;
mod fold;
mod lane;
mod math;
mod memory;
mod numeric;
mod packed;
mod statements;
mod stripe;
mod values;
mod words;

#[cfg(test)]
#[path = "kir/aggregate_test.rs"]
mod aggregate_tests;
#[cfg(test)]
#[path = "kir/decimal_test.rs"]
mod decimal_tests;
#[cfg(test)]
#[path = "kir/exact_u32_product_test.rs"]
mod exact_u32_product_tests;
#[cfg(test)]
#[path = "kir/f16_fma_test.rs"]
mod f16_fma_tests;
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
#[path = "kir/sincos_test.rs"]
mod sincos_tests;
#[cfg(test)]
#[path = "kir/slab_origin_test.rs"]
mod slab_origin_tests;
#[cfg(test)]
#[path = "kir/statements_test.rs"]
mod statements_tests;
#[cfg(test)]
#[path = "kir/stripe_test.rs"]
mod stripe_tests;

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
    /// code generation; [`compile_lane_stage`] is what runs. A host routine
    /// stage has no CLIF text: on macOS its record is the native entry
    /// [`compile_lane_stage`] serves, and other hosts refuse it by name before
    /// any code is generated.
    fn print(&self, program: &Program, target: &Target) -> Result<Printed, PrintError> {
        admit(program, target, self.kind(), PRINTER)?;
        #[cfg(not(target_os = "macos"))]
        kernel_stages_only(program, PRINTER)?;
        let mut module = new_module()?;
        let mut taken = BTreeSet::new();
        let mut text =
            String::from("; Generated from KIR by the Cranelift printer. Do not edit.\n");
        let mut stages = Vec::new();
        for index in 0..program.stages.len() {
            #[cfg(target_os = "macos")]
            if matches!(&program.stages[index].work, StageWork::Routine(_)) {
                stages.push(printed_routine_stage(&program.stages[index], index + 1)?);
                continue;
            }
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

/// Machine entry for a KIR stage. `args` points at `args_len` live packed
/// bindings; `status_out` points at four writable `u32` words:
/// `[kind, lane low, detail, lane high]`. No lane is encoded as `u64::MAX`.
pub type KirChunkEntry = unsafe extern "C" fn(
    lane_start: u64,
    lane_end: u64,
    args: *const crate::abi::PackedArgRepr,
    args_len: usize,
    status_out: *mut u32,
);

/// A compiled stage: the native chunk executor and what the dispatcher binds.
pub struct KirLaneStage {
    #[expect(
        dead_code,
        reason = "keeps the JIT image alive while its entry is callable"
    )]
    jit: Option<LaneKernelJit<KirChunkEntry>>,
    entry: KirChunkEntry,
    /// The entry symbol, launch and one binding per row of `args`.
    pub stage: PrintedStage,
}

impl KirLaneStage {
    /// The native chunk entry: call it with the chunk's lane interval, one
    /// `PackedArgRepr` row per [`PrintedStage::bindings`] slot, and a
    /// four-word status record. The native-boundary contract of
    /// `radix-device-cpu` applies. The stage must outlive every call.
    #[must_use]
    pub fn entry(&self) -> KirChunkEntry {
        self.entry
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
    if stage >= program.stages.len() {
        return Err(internal(format!("stage {stage}, which the program lacks")));
    }
    if let StageWork::Routine(_call) = &program.stages[stage].work {
        #[cfg(target_os = "macos")]
        return compile_native_routine_stage(&program.stages[stage], stage + 1);
        #[cfg(not(target_os = "macos"))]
        return Err(PrintError::RoutineStage {
            stage: stage + 1,
            routine: _call.name.clone(),
            printer: PRINTER,
        });
    }
    kernel_stages_only(program, PRINTER)?;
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
    // `(u64, u64, *const PackedArgRepr, usize, *mut u32) -> void` and the
    // image is kept alive by the `LaneKernelJit` that takes the module.
    let entry_fn: KirChunkEntry = unsafe { std::mem::transmute::<*const u8, KirChunkEntry>(code) };
    // SAFETY: `entry_fn` points into `module`'s finalized code.
    let jit = unsafe { LaneKernelJit::from_finalized(module, entry_fn, Vec::new()) };
    Ok(KirLaneStage {
        jit: Some(jit),
        entry: entry_fn,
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
    builder.symbols(crate::jit_libcall_symbols());
    builder.symbols(math::libm_symbols());
    builder.symbols(decimal::symbols());
    builder.symbols(packed::symbols());
    Ok(JITModule::new(builder))
}

// The fixed native entry can only interpret this parameter order and these
// dimensions. Other valid KIR calls must not reach it.
#[cfg(any(test, target_os = "macos"))]
fn native_gemm_layout(call: &radix_kir::RoutineCall) -> bool {
    use radix_kir::{Param, RoutineOp, Size};
    let RoutineOp::Gemm {
        left,
        right,
        out,
        m,
        k,
        n,
    } = &call.op;
    matches!(call.params.get(0), Some(Param::Buffer { name, .. }) if name == left)
        && matches!(call.params.get(1), Some(Param::Buffer { name, .. }) if name == right)
        && matches!(call.params.get(2), Some(Param::Buffer { name, .. }) if name == out)
        && matches!((call.params.get(3), m), (Some(Param::Extent { buffer, axis }), Size::Extent { buffer: b, axis: a }) if buffer == b && axis == a)
        && matches!((call.params.get(4), k), (Some(Param::Extent { buffer, axis }), Size::Extent { buffer: b, axis: a }) if buffer == b && axis == a)
        && matches!((call.params.get(5), n), (Some(Param::Extent { buffer, axis }), Size::Extent { buffer: b, axis: a }) if buffer == b && axis == a)
}

/// The extents block of the pinned native-gemm record: the printed block lays
/// `m`, `k`, and `n` at +0, +4, and +8 and pads to the 8-byte block alignment.
#[cfg(any(test, target_os = "macos"))]
const NATIVE_GEMM_EXTENTS_LEN: usize = 16;

/// A host routine uses the same chunk ABI as a JIT lane stage. The routine
/// product record has three buffer rows followed by one constants-block row
/// holding its `m`, `k`, and `n` extents at +0, +4, and +8.
/// The printed record of a host routine stage: the native entry the compiler
/// serves, the stage's launch, and one binding per row of that record. A
/// routine the native entry cannot serve is refused by name.
#[cfg(any(test, target_os = "macos"))]
fn printed_routine_stage(
    stage: &radix_kir::Stage,
    stage_number: usize,
) -> Result<PrintedStage, PrintError> {
    use radix_kir::BoundParam;
    let StageWork::Routine(call) = &stage.work else {
        return Err(internal("the routine printer received a kernel stage"));
    };
    if !native_gemm_layout(call) {
        return Err(PrintError::RoutineStage {
            stage: stage_number,
            routine: call.name.clone(),
            printer: PRINTER,
        });
    }
    let mut bindings: Vec<Binding> = stage
        .params()
        .iter()
        .filter_map(|param| match BoundParam::of(param) {
            Some(bound @ BoundParam::Buffer { .. }) => Some(bound),
            _ => None,
        })
        .enumerate()
        .map(|(slot, param)| {
            Ok(Binding {
                slot: u32::try_from(slot)
                    .map_err(|_| internal("a KIR routine has too many bindings"))?,
                source: BindingSource::Param(param),
            })
        })
        .collect::<Result<Vec<_>, PrintError>>()?;
    let block = radix_kir::ConstantsBlock::layout(call.name.as_str(), stage.params())
        .map_err(|error| internal(error.to_string()))?;
    bindings.push(Binding {
        slot: u32::try_from(bindings.len())
            .map_err(|_| internal("a KIR routine has too many bindings"))?,
        source: BindingSource::Constants(block),
    });
    Ok(PrintedStage {
        entry: format!("native_{}", call.name),
        launch: stage.launch.clone(),
        bindings,
    })
}

#[cfg(any(test, target_os = "macos"))]
fn compile_native_routine_stage(
    stage: &radix_kir::Stage,
    stage_number: usize,
) -> Result<KirLaneStage, PrintError> {
    Ok(KirLaneStage {
        jit: None,
        entry: native_gemm_entry,
        stage: printed_routine_stage(stage, stage_number)?,
    })
}

#[cfg(any(test, target_os = "macos"))]
unsafe extern "C" fn native_gemm_entry(
    lane_start: u64,
    lane_end: u64,
    args: *const crate::abi::PackedArgRepr,
    args_len: usize,
    status_out: *mut u32,
) {
    use crate::abi::{FATAL_ARITHMETIC, FATAL_BOUNDS, STATUS_FATAL, STATUS_OK};
    const LANE_NONE: u64 = u64::MAX;
    // SAFETY: the native chunk contract supplies a writable four-word status record.
    let write_status = |kind, lane: u64, detail| unsafe {
        std::ptr::write(status_out, kind);
        std::ptr::write(status_out.add(1), lane as u32);
        std::ptr::write(status_out.add(2), detail);
        std::ptr::write(status_out.add(3), (lane >> 32) as u32);
    };
    if lane_start == 0 && lane_end > 0 {
        if args.is_null() || args_len < 4 {
            write_status(STATUS_FATAL, LANE_NONE, FATAL_BOUNDS);
            return;
        }
        // SAFETY: the dispatcher passes `args_len` packed rows for this stage.
        let rows = unsafe { std::slice::from_raw_parts(args, args_len) };
        if rows[0].read.is_null() || rows[1].read.is_null() || rows[2].scratch.is_null() {
            write_status(STATUS_FATAL, LANE_NONE, FATAL_BOUNDS);
            return;
        }
        // Row 3 is the stage's constants block, a packed byte row: its `m`,
        // `k`, and `n` extents sit at +0, +4, and +8.
        if rows[3].read.is_null() || rows[3].len < NATIVE_GEMM_EXTENTS_LEN {
            write_status(STATUS_FATAL, LANE_NONE, FATAL_BOUNDS);
            return;
        }
        let extent = |offset: usize| -> Option<i32> {
            let mut raw = [0; 4];
            // SAFETY: the block row holds `NATIVE_GEMM_EXTENTS_LEN` little-
            // endian bytes by the KIR ABI, checked above.
            unsafe {
                std::ptr::copy_nonoverlapping(rows[3].read.add(offset), raw.as_mut_ptr(), raw.len())
            };
            i32::try_from(u32::from_le_bytes(raw)).ok()
        };
        let (Some(m), Some(k), Some(n)) = (extent(0), extent(4), extent(8)) else {
            write_status(STATUS_FATAL, LANE_NONE, FATAL_ARITHMETIC);
            return;
        };
        let required = |a: i32, b: i32| (a as usize).checked_mul(b as usize)?.checked_mul(4);
        if [(0, m, k), (1, k, n), (2, m, n)]
            .into_iter()
            .any(|(slot, a, b)| {
                required(a, b).is_none_or(|len| {
                    let ptr = if slot == 2 {
                        rows[slot].scratch.cast_const()
                    } else {
                        rows[slot].read
                    };
                    rows[slot].len < len || (len != 0 && !ptr.cast::<f32>().is_aligned())
                })
            })
        {
            write_status(STATUS_FATAL, LANE_NONE, FATAL_BOUNDS);
            return;
        }
        if m == 0 || n == 0 {
            write_status(STATUS_OK, LANE_NONE, 0);
            return;
        }
        // Empty inputs are not read when k=0; use aligned placeholders to
        // satisfy the bridge's pointer contract even for byte-aligned rows.
        let left = if k == 0 {
            std::ptr::NonNull::<f32>::dangling().as_ptr()
        } else {
            rows[0].read.cast()
        };
        let right = if k == 0 {
            std::ptr::NonNull::<f32>::dangling().as_ptr()
        } else {
            rows[1].read.cast()
        };
        // SAFETY: dimensions, byte lengths, and alignment are checked above;
        // the dispatcher gives live snapshots and disjoint output scratch.
        #[cfg(target_os = "macos")]
        unsafe {
            crate::matmul::product(left, right, rows[2].scratch.cast(), m, k, n);
        }
        // Test-only reference multiply for non-macOS hosts where Accelerate BLAS is absent.
        #[cfg(not(target_os = "macos"))]
        unsafe {
            let (m_u, k_u, n_u) = (
                m.cast_unsigned() as usize,
                k.cast_unsigned() as usize,
                n.cast_unsigned() as usize,
            );
            let out: *mut f32 = rows[2].scratch.cast();
            for row in 0..m_u {
                for col in 0..n_u {
                    let mut sum = 0.0f32;
                    for inner in 0..k_u {
                        sum += *left.add(row * k_u + inner) * *right.add(inner * n_u + col);
                    }
                    *out.add(row * n_u + col) = sum;
                }
            }
        }
    }
    write_status(STATUS_OK, LANE_NONE, 0);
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

#[cfg(test)]
#[path = "kir/wide_abi_test.rs"]
mod wide_abi_test;

#[cfg(test)]
mod bool_scalar_test;
