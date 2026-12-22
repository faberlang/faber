//! The KIR printer for NVIDIA PTX: [`radix_kir::Program`] to PTX text, with no
//! LLVM at build time or run time.
//!
//! The CUDA driver compiles PTX itself (`cuModuleLoadData` JITs it), so this
//! printer emits PTX text directly: `.version`, `.target sm_80`,
//! `.address_size 64`, one `.entry` per stage, virtual registers per value
//! (`ptxas` does register allocation), structured control flow as predicated
//! branches. It depends on `radix-kir` alone. The existing NVPTX path prints
//! LLVM IR, lowers it through NVVM and clang, and links libdevice; this path
//! replaces it for CUDA. Operator ruling 2026-11-20: LLVM has no Tier 1 use,
//! and CUDA gets its own printer.
//!
//! This is the first pass. It prints what the landed recipes use and refuses
//! the rest by name ([`PrintError::NotImplemented`]); nothing is approximated.
//!
//! # What prints
//!
//! * **Types.** `f32`, `f64`, `i32`, `u32`, `i64`, `u64` and `bool` values; buffer
//!   elements of those numbers and `bf16`, which is storage only (a load
//!   widens it to `f32` exactly, a store narrows to it), and `bool`, a byte
//!   (nonzero is true; a store writes 0 or 1).
//! * **Statements.** `Let`, `Var`, `Assign`, `Store` (one element, plain
//!   policy), `If`, `For` (a 32-bit counter), `Loop` and `Break`, `Return`,
//!   `Barrier` (`bar.sync 0`), `Fence` (`fence.acq_rel`, not relaxed),
//!   `Fault` (a compare-and-swap on the bound fault record, then `ret`),
//!   `Store` with the trapping policy into an integer cell (below),
//!   `Atomic` add on a 32-bit integer cell (`atom.add` at the stated order and
//!   scope), `Fold`s of `f32` and `f64`, and the `tf32` matrix tile.
//! * **Expressions.** Constants, locals, scalar, extent and range parameters,
//!   work-item ids, the subgroup lane and width, `Unary`, `Arith` (integer
//!   `Div` and `Rem` on `u32` and `u64` over a divisor proven nonzero),
//!   `Fma`, `Compare`, `Select`, `Convert` (plain policy, nearest-even),
//!   `Math` (the exact functions and the `f32` transcendentals, below),
//!   `d64` decimal arithmetic (below),
//!   one-element and `Dot` loads, wide `f32` and `i32` loads bound with `Let`
//!   (one vector load when `AlignFact::Bytes` proves it, else one load per
//!   lane) and read with `Extract`, plain wide `f32` and `i32` stores (one
//!   element store per lane: `st.v4` needs the 16-byte alignment a `Store`
//!   does not state), subgroup broadcast and shuffle.
//! * **Not yet** (refused by name): the `f64` transcendentals the expansions
//!   do not cover (`tanh`, `erf`, `atan2`, `pow`), `Scan` statements,
//!   trapping conversions and trapping stores into float cells, `bf16` and
//!   `decimal128` private arrays, wide stores under a narrowing policy and
//!   vector loads not bound with `Let` or in a `Dot`, exact left shifts,
//!   integer fragments, atomics other than 32-bit integer add, serial and
//!   grid-scope folds.
//!
//! # Numerics
//!
//! * **Pointwise extrema.** Unsafe bounded float extrema use native `min`/`max`
//!   (with `.ftz` for f32). Strict f32 extrema use SM 80 `min.NaN`/`max.NaN`
//!   when the strict expansion is recognizable; f64 retains that expansion.
//! * **Contraction follows determinism.** A [`Determinism::Bounded`] program's
//!   `add`, `sub` and `mul` carry no rounding modifier (`add.f32`): the
//!   rounding is still to nearest even, and `ptxas` may fuse a multiply with
//!   an add (the default tier's permitted deviation). A
//!   [`Determinism::Deterministic`] program's carry `.rn` (`add.rn.f32`): a
//!   PTX instruction with an explicit rounding modifier is never contracted,
//!   so only an explicit `Fma` fuses. An explicit `Fma` is always `fma.rn`.
//!   A fold's combine step follows the same rule: a bounded `Sum` or
//!   `Product` folds its partials with `add`/`mul` (contractible), a
//!   deterministic one with `add.rn`/`mul.rn`; a `Dot` prints `fma.rn`, whose
//!   rounding modifier is required and never contracted.
//! * **Division and square root** are `div.rn` and `sqrt.rn`, correctly
//!   rounded, at the default tier; `relaxed` and `unsafe` use `.approx` and
//!   flush `f32` to zero (`.ftz`) on every `f32` instruction that takes it.
//!   `f64` has no approximate forms.
//! * **`Math`** prints `abs`, `floor`, `ceil`, `trunc` and `sqrt`, which are
//!   exact. The transcendentals never call libdevice. At the default tier, and
//!   under `Deterministic`, an `f32` `exp`, `exp2`, `log`, `log2`, `sin`, `cos`,
//!   `tanh`, `erf`, `pow` or `rsqrt` prints as its [`radix_kir_math`]
//!   expansion: fused multiply-adds, exactly rounded arithmetic, integer bit
//!   operations and selects, one instruction per operation, every one with an
//!   explicit rounding (`fma.rn`, `add.rn`, `div.rn`, ...) so `ptxas` cannot
//!   contract it, and none with `.ftz`. The result is bit-identical to the
//!   expansion crate's reference evaluator, whose exhaustive `f32` sweeps hold
//!   each function to the CUDA Math API's documented maximum error (the bound
//!   libdevice documents; operator ruling 2026-11-20), tabled in
//!   `radix_kir::math_bounds`. Under `relaxed` and `unsafe` the hardware's
//!   approximate instructions print instead (`ex2.approx.ftz`, `lg2.approx.ftz`,
//!   `sin.approx.ftz`, `cos.approx.ftz`, `tanh.approx`, `rsqrt.approx.ftz`;
//!   `pow` as `ex2(y * lg2(x))`); `erf` has none and prints its expansion. A
//!   large `sin` or `cos` argument branches to a Payne-Hanek reduction that
//!   only the lanes that need it run. The `f64` functions the expansions cover
//!   (`exp`, `exp2`, `log`, `log2`, `sin`, `cos`, `rsqrt`) print the same way (an
//!   `f64` `sin` or `cos` reduces by Cody-Waite below 2^20 and by an integer
//!   Payne-Hanek reduction above, which only the lanes that need it run); the
//!   rest of the `f64` transcendentals are refused by name.
//!
//! # `d64` decimals
//!
//! A `Decimal128` value is a 128-bit mantissa (two 64-bit registers), a scale
//! and a sticky `bad` flag. Negation and `FromInt` are emitted inline from
//! the shared emitters in [`decimal_asm`]. Other operations use a `.func`
//! of the library in [`decimal`], emitted once per module that calls one (a
//! power-of-ten table in `.const` and the functions `kir_dec_add`, `_sub`,
//! `_mul`, `_div`, `_sqrt`, `_neg`, `_from_int`, `_cmp`, `_store`, `_to_int`).
//! Their meaning is `radix_kir::decimal`'s, which the tests run the library
//! against (in a small PTX simulator, and on a GPU through
//! `tests/gpu/decimal_driver.c`). Nothing in the library faults: the lowering
//! tests the flag and takes the fault.
//!
//! # Trapping stores
//!
//! A trapping store into an integer cell compares the value with the cell's
//! bounds (only the bounds the value's own type can cross) and, outside them,
//! takes the fatal arithmetic fault; a value whose type fits the cell stores
//! unchecked.
//!
//! # Folds
//!
//! The order is the fold's, never the launch's, as in the LLVM printer. A
//! `Subgroup`-scope fold runs on one warp: lane `l` holds partials
//! `l + j * 32`, register steps run down to 32, and steps 16 to 1 use
//! `shfl.sync.down.b32`; the warp reads lane 0 (`shfl.sync.idx.b32`). Under a
//! literal one-dimensional workgroup of `G` lanes, lane `l` holds partials
//! `l + j * G`; steps of at least 64 go through a `.shared` array with
//! `bar.sync 0` after each, warp 0 reads step 32 back, steps 16 to 1 use
//! `shfl.sync.down.b32`, and lane 0 broadcasts through `[0]`. A workgroup of
//! 32 lanes keeps the whole shared tree. `Max` and `Min` carry each partial's
//! element coordinate and combine under the ordered law, never
//! `max.f32`/`min.f32`.
//!
//! # Matrix tiles
//!
//! The `f32` `16x8x8` fragment at the `relaxed` tier prints as
//! `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32`; inputs are rounded to
//! `tf32` with `cvt.rna.tf32.f32`. At the default tier the builder writes a
//! plain `Fma` tile and nothing here is special.
//!
//! # Validation
//!
//! No `ptxas` runs on macOS. The tests lint the printed text structurally
//! (declared registers, defined labels, known opcodes) and read the entry
//! signatures with the CUDA runtime's own parser. A `ptxas -arch=sm_80` run on
//! a Linux machine (the CUDA toolkit's assembler needs no GPU) is the real
//! syntax check, and `scripta/gpu-verify` the real execution check.

use radix_kir::printer::{Artifact, PrintError, Printed, PrintedStage, Printer, admit};
use radix_kir::{Kernel, Launch, Program, Size, Target, TargetKind};
use std::collections::BTreeSet;
use std::fmt::Write;

#[cfg(test)]
mod carrier_test;
mod cells;
pub mod decimal;
mod decimal_asm;
pub mod document;
#[cfg(test)]
mod document_test;
mod dot;
pub mod expand;
mod expressions;
mod fmod;
mod folds;
#[cfg(test)]
mod folds_test;
mod kernel;
mod math;
mod memory;
#[cfg(test)]
mod narrow_local_test;
#[cfg(test)]
mod no_class_abi_test;
mod packed;
#[cfg(test)]
mod private_array_test;
pub mod protocol;
#[cfg(test)]
mod record_test;
#[cfg(test)]
mod refusal_test;
mod statements;
mod tiles;
mod trapping;
mod types;
mod word_uses;

pub use document::{DocumentError, EmitError, EmittedProgram, emit_cuda_document, emit_ptx_module};

use kernel::KernelPrinter;

const PRINTER: &str = "ptx";

/// The PTX ISA version printed: 7.8, the first with `cvt.rn.bf16.f32` on
/// `sm_80`, and one every driver that runs `sm_80` hardware at CUDA 11.8 or
/// later accepts.
const PTX_VERSION: &str = "7.8";

/// The PTX printer for NVIDIA (`sm_80` and up).
#[derive(Debug, Clone, Copy, Default)]
pub struct PtxPrinter;

impl PtxPrinter {
    /// The NVIDIA PTX printer.
    pub const fn nvptx() -> Self {
        Self
    }
}

/// A feature this crate will never support (language rule, target or ABI limit,
/// or operator ruling).
pub(crate) fn impossible(feature: impl Into<String>) -> PrintError {
    PrintError::impossible(feature, PRINTER)
}

/// A valid feature this crate has not implemented yet.
pub(crate) fn not_yet(feature: impl Into<String>) -> PrintError {
    PrintError::not_yet(feature, PRINTER)
}

/// An internal consistency error, not a feature refusal.
pub(crate) fn internal(feature: impl Into<String>) -> PrintError {
    PrintError::internal(feature, PRINTER)
}

/// The launch's workgroup shape as literal sizes, which the entry's
/// `.maxntid` needs. A workgroup sized by an extent expression is refused by
/// name.
pub(crate) fn literal_workgroup(launch: &Launch) -> Result<[u32; 3], PrintError> {
    let axis = |size: &Size| match size {
        Size::Literal(n) => {
            // target: PTX workgroup extents are 32-bit
            u32::try_from(*n).map_err(|_| impossible("a workgroup axis wider than 2^32 - 1"))
        }
        _ => Err(not_yet("a workgroup sized by an extent expression")),
    };
    Ok([
        axis(&launch.workgroup[0])?,
        axis(&launch.workgroup[1])?,
        axis(&launch.workgroup[2])?,
    ])
}

/// A PTX identifier from a KIR name: letters, digits and underscores only.
pub(crate) fn identifier(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn unique_entry(kernel: &str, taken: &mut BTreeSet<String>) -> String {
    let base = format!("kir_{}", identifier(kernel));
    let mut entry = base.clone();
    let mut suffix = 1u32;
    while !taken.insert(entry.clone()) {
        suffix += 1;
        entry = format!("{base}_{suffix}");
    }
    entry
}

/// Module-level text shared by the kernels of one program.
#[derive(Default)]
pub(crate) struct Module {
    /// `.shared` declarations, in order.
    globals: Vec<String>,
    /// Whether a kernel calls the `d64` library, which the module then carries.
    pub(crate) decimal: bool,
    /// Whether a kernel calls `fmod`, whose `.func` the module then carries.
    pub(crate) fmod: bool,
    /// Whether a kernel calls `fmod` on `f32` operands, whose `.func` the
    /// module then carries.
    pub(crate) fmod_f32: bool,
}

impl Module {
    /// Declare a `.shared` array of `bytes` bytes aligned to `align`.
    pub(crate) fn shared(&mut self, symbol: &str, align: u32, bytes: u64) {
        self.globals
            .push(format!(".shared .align {align} .b8 {symbol}[{bytes}];"));
    }

    /// Declare a `.const` initialized lookup array.
    pub(crate) fn const_array(
        &mut self,
        symbol: &str,
        align: u32,
        ty_name: &str,
        len: u64,
        items: &[String],
    ) {
        self.globals.push(format!(
            ".const .align {align} .{ty_name} {symbol}[{len}] = {{ {} }};",
            items.join(", ")
        ));
    }
}

fn print_stage(
    program: &Program,
    stage_kernel: &Kernel,
    launch: &Launch,
    lane_window: Option<&str>,
    entry: &str,
    subgroup: u32,
    module: &mut Module,
) -> Result<(String, PrintedStage), PrintError> {
    let mut printer = KernelPrinter::new(
        &program.scratch,
        subgroup,
        program.tier,
        program.determinism,
        stage_kernel,
        launch,
        entry,
        module,
    )?;
    printer.lane_window = lane_window.map(str::to_owned);
    let text = printer.print()?;
    let stage = PrintedStage {
        entry: entry.to_owned(),
        launch: launch.clone(),
        bindings: printer.bindings,
    };
    Ok((text, stage))
}

impl Printer for PtxPrinter {
    fn kind(&self) -> TargetKind {
        TargetKind::Nvptx
    }

    fn print(&self, program: &Program, target: &Target) -> Result<Printed, PrintError> {
        let (text, stages) = self.print_module(std::slice::from_ref(program), target)?;
        Ok(Printed {
            artifact: Artifact::Text(text),
            stages,
            extent_map: program.extent_map.clone(),
            scratch: program.scratch.clone(),
        })
    }
}

impl PtxPrinter {
    /// Print several independent KIR programs as one PTX module, sharing helper definitions
    /// and assigning distinct entry names. Launch metadata remains per program and is omitted.
    pub fn print_text_module(
        &self,
        programs: &[Program],
        target: &Target,
    ) -> Result<String, PrintError> {
        self.print_module(programs, target).map(|(text, _)| text)
    }

    fn print_module(
        &self,
        programs: &[Program],
        target: &Target,
    ) -> Result<(String, Vec<PrintedStage>), PrintError> {
        let mut module = Module::default();
        let mut entries = BTreeSet::new();
        let mut stages = Vec::new();
        let mut bodies = Vec::new();
        for program in programs {
            admit(program, target, self.kind(), PRINTER)?;
            radix_kir::printer::kernel_stages_only(program, PRINTER)?;
            for stage in &program.stages {
                let Some(kernel) = stage.kernel() else {
                    return Err(PrintError::not_implemented("kernel stage body", PRINTER));
                };
                let mut kernel = kernel.clone();
                radix_kir::narrow_proven(&mut kernel);
                let entry = unique_entry(stage.name(), &mut entries);
                let (text, printed) = print_stage(
                    program,
                    &kernel,
                    &stage.launch,
                    stage.lane_window(),
                    &entry,
                    target.subgroup_width,
                    &mut module,
                )?;
                bodies.push(text);
                stages.push(printed);
            }
        }
        let mut text = String::from("// Generated from KIR by the PTX printer. Do not edit.\n");
        let _ = writeln!(
            text,
            ".version {PTX_VERSION}\n.target sm_80\n.address_size 64"
        );
        if module.decimal {
            text.push('\n');
            text.push_str(&decimal::library());
        }
        if module.fmod {
            text.push('\n');
            text.push_str(&fmod::library());
        }
        if module.fmod_f32 {
            text.push('\n');
            text.push_str(&fmod::library_f32());
        }
        for global in &module.globals {
            text.push('\n');
            text.push_str(global);
            text.push('\n');
        }
        for body in &bodies {
            text.push('\n');
            text.push_str(body);
        }
        Ok((text, stages))
    }
}

#[cfg(test)]
mod float_narrow_test;

pub mod in_process;
/// Static in-process emitter plugin handle for registration in Faber binaries.
pub static PLUGIN: in_process::Emitter = in_process::Emitter;
