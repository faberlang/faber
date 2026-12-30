//! The KIR printer for Metal: legalized [`radix_kir::Program`] to MSL text.
//!
//! This is the first printer of the kernel IR and implements a **minimal
//! subset**. Everything outside the subset is refused by name
//! ([`PrintError::NotImplemented`]); nothing is approximated, and no existing
//! recipe emitter is consulted.
//!
//! # The subset
//!
//! * **Types.** `f32`, `i32`, `i64`, `u32`, `u64` and `bool` values; buffer
//!   elements of those numbers, the narrow integers `i8`, `i16`, `u8` and
//!   `u16`, `bool` (a byte) and `bf16`, which is storage only (a load widens it
//!   to `float` exactly, a store of a `float` narrows it); scalar parameters
//!   of the value numbers and bool. `f64` is refused by the target's capability check
//!   (Metal has none). Integer carriers and numeric policies are selected by
//!   KIR legalization; this printer renders those explicit operations.
//! * **Statements.** `Let`, `Var`, `Assign` (a value assigns to a variable of
//!   its own type or a wider integer), `Store` (one element, to a buffer,
//!   shared array or program scratch (with saturating and trapping policies
//!   already lowered to explicit expressions and statements), `If`, `For`
//!   (an `i32` or `u32`
//!   counter), `Loop` and `Break`, `Return`, `Barrier`, `Fence`, an `Atomic`
//!   add on a 32-bit integer cell, and subgroup and workgroup `Fold`s
//!   (below). MSL atomics are relaxed, so only a relaxed atomic prints; a
//!   fence prints as a sequentially consistent thread fence of the fence's
//!   scope, never as a barrier, so a lane may fence alone.
//! * **Fragments.** `FragFill`, `FragLoad`, `FragStore` and `TileMma` over
//!   `f32` `8x8x8` print as `simdgroup_float8x8` operations (the target
//!   table's Metal row); see `tile`. A fragment access is to `f32` memory
//!   only.
//! * **Parameters** also include a `Range` window (`constant uint2&`, read
//!   only through `Extract`), and program scratch is bound as `device`
//!   pointers after a stage's parameters.
//! * **Shared arrays** of literal length, declared `threadgroup` at kernel
//!   scope.
//! * **Expressions.** Constants, locals, scalar and extent parameters,
//!   `ThreadId`, `GroupId`, `GroupSize`, `Unary` (`Neg` on signed and float
//!   values, `Not`), `Arith` (`Add`, `Sub`, `Mul` on numbers, `Div` on floats,
//!   `BitAnd`, `BitOr`, `BitXor` on integers, `And`, `Or` on bools), legalized
//!   `Word` and `Overflows`, `Fma`, `Compare`, `Select`, `Convert` (nearest-even),
//!   `Math`, and one-element `Load` from a buffer.
//!
//! Legalized arithmetic uses its explicit carrier; `Word` runs on the
//! corresponding unsigned MSL type and casts back, while `Overflows` calls the
//! carrier-specific checked helper. An expression has no fault to write (a
//! zero divisor is a fault in KIR, undefined in MSL), so
//! `u32` and `u64` `Div` and `Rem` print only when the divisor is proven
//! nonzero: a nonzero literal, or `x == 0 ? c : x` with `c` a nonzero
//! literal. `i64` `Div` and `Rem` are the exact floor quotient and remainder;
//! a lane kernel's lowering writes the zero-divisor fault ahead of them, and
//! the printed division stays defined (zero) for a zero divisor. Every other
//! integer `Div` and `Rem` is refused. Shifts are refused.
//!
//! # Packed buffers
//!
//! A `Packed` buffer parameter is bound as `device const uchar*` and read only
//! by `PackedLoad` (one, two or four bytes at any byte offset, as a `uint`),
//! `IntDot` (the exact four-byte-lane dot, per signedness, as a file-scope
//! helper) and `FloatFromBits` (binary16 or bfloat16 widened to `float`); see
//! the `packed` module.
//!
//! # Folds
//!
//! The SIMD-group width `S` is the target's subgroup width. A
//! `Subgroup`-scope fold runs on one SIMD group: lane `l`
//! (`thread_index_in_simdgroup`) holds partials `l + j * S`, register steps
//! run down to `S`, steps `S / 2` to 1 use `simd_shuffle_down`, and the group
//! reads lane 0 with `simd_broadcast_first`. No threadgroup memory or
//! barrier, so several rows can fold side by side in one workgroup.
//!
//! A `Workgroup`-scope `f32` fold (`Sum`, `Product`, `Max`, `Min`) in a
//! `Defined` order (a grid stage marks the lower stage of a grid fold and
//! prints the same), under a literal one-dimensional
//! workgroup of `G` lanes, `G` a power of two from `S` to the partial count
//! `P`. Lane `l` holds partials `l + j * G` in registers and folds their
//! elements ascending; tree steps of at least `G` run in registers, steps
//! `G / 2` down to `2 S` through a threadgroup array, step `S` as the first
//! SIMD group reads it back, steps `S / 2` to 1 with `simd_shuffle_down`.
//! Every lane then reads the result. Each step is the defined order's
//! `part[p] = part[p] op part[p + step]`, so the bits do not depend on `G`.
//! The same rule holds for subgroup folds. A deterministic `Max` or `Min`
//! carries each partial's element coordinate and combines under the ordered
//! law (`kir_outranks_*`: a number beats NaN, NaN beats unseen, ties go to the
//! first coordinate). A bounded one uses the hardware's `fmax`/`fmin` with a
//! NaN identity instead and carries no coordinate, so signed-zero ties and
//! NaN payloads may differ.
//!
//! A fold of `i64` or `u64` elements (`Sum`, `Product`, `Max`, `Min`) is the
//! same fold in the 64-bit word: a sum or product is the ring arithmetic of
//! the unsigned word (a signed overflow is undefined in MSL, and the word does
//! not trap), an extremum a plain comparison with no coordinate (integers are
//! totally ordered), and the SIMD group moves a 64-bit value as its two
//! 32-bit halves. The partial's identity for an extremum is the type's extreme.
//!
//! A `Target`-order fold (`Subgroup` scope, `f32` `Sum` only; anything else is
//! refused by name) is the hardware's order: lane `l` adds elements `l`,
//! `l + S`, ... ascending into one register and `simd_sum` combines the lanes.
//!
//! # Dot
//!
//! `Dot` of two `W2` or `W4` loads of `f32` elements prints MSL's native
//! `dot` over `packed_floatN` loads, which need only element alignment on
//! Apple GPUs. A wide `f32` or `i32` load is also printed where it is bound
//! with `Let` (one `packed_floatN` or `packed_intN` read, `Extract` of the
//! variable reading a field); a wide load anywhere else is refused by name.
//!
//! # The kernel ABI
//!
//! One `kernel void kir_<name>` per stage, parameters in declaration order,
//! **slot = position in the kernel's parameter list**, shared by every kind:
//!
//! | KIR parameter | MSL parameter | Bound as |
//! | --- | --- | --- |
//! | `Buffer` | `device const T* b_<name>` (`Read`), `device T* b_<name>` | a buffer |
//! | `Scalar` of a record type | `constant uchar* s_<name>` | the packed record as inline bytes (one argument, however many fields) |
//!
//! The `Range` window, `SlabOrigin`, `Extent` and number-`Scalar` parameters,
//! plus any `Param::Constants` slots, fold into **one aligned constants
//! block** ([`ConstantsBlock`], [`BindingSource::Constants`]):
//! `constant uint2* k_<name> [[buffer(slot)]]`, named by the `Param::Constants`
//! name if there is one and `stage` otherwise, declared at the position of the
//! first folded parameter and bound with the block's packed bytes. A window
//! is the eight-byte `uint2` at its slot (`k[offset / 8]`), a slab origin is
//! two `ulong` words, an
//! extent the `u32` at its offset (`((constant uint*)k)[offset / 4]`), and a
//! scalar the value at its offset
//! (`*(constant T*)((constant uchar*)k + offset)`). Binding slots are dense:
//! every binding's slot is its position, as the Metal driver binds `args[i]`
//! at `[[buffer(i)]]`.
//!
//! A field of a record parameter (`FieldOf`) is read at its byte offset in
//! the packed bytes, as `*reinterpret_cast<constant T*>(s_<name> + offset)`.
//!
//! This is how the existing lane kernels bind buffers and run-time extents
//! (`<tensor>_extent<axis>` as a value in the stage's constants block, set
//! with inline bytes). A stage whose body has a `Fault` binds the device fault
//! record last (`device atomic_uint* kir_fault`, [`BindingSource::FaultRecord`]):
//! the faulting thread wins the low 32 bits of the lane word (`lane + 1`)
//! with a compare-exchange loop when its lane is the lowest so far, writes the code
//! and detail words, and exits; a `Fault` in a launch with a Y or Z extent is
//! refused. The thread position, threadgroup position and threadgroup size
//! come from the `thread_position_in_threadgroup`,
//! `threadgroup_position_in_grid` and `threads_per_threadgroup` attributes.
//! The launch is `grid` threadgroups of `workgroup` threads (a threadgroup
//! count, not a thread count), as [`PrintedStage::launch`] states.
//!
//! # Numeric policy
//!
//! * **FMA is explicit.** `Fma` prints as `fma(a, b, c)`, a real fused
//!   operation, for both `f32` (`float`) and `f16` (`half`).
//! * **Pointwise extrema.** Unsafe bounded float extrema use native `fmin`/`fmax`;
//!   strict and deterministic extrema retain their NaN- and signed-zero-aware expansion.
//! * **Contraction follows the program's determinism, not its tier.** The
//!   Metal compiler fuses a separate multiply and add into one fused operation
//!   by default, and the product compile path (`radix-device-metal`'s
//!   `load_module`) has no option to turn that off (it sets only
//!   `set_fast_math_enabled(false)`). Contraction is a permitted deviation at
//!   every tier, so a [`Determinism::Bounded`] program gets no pragma and the
//!   compiler may fuse a plain `a * b + c`. A [`Determinism::Deterministic`]
//!   program promises bit-reproducible results on one target, so its printer
//!   emits `#pragma clang fp contract(off)` as the first line of each kernel
//!   body, at any tier: a plain multiply and add stay two roundings and an
//!   explicit `Fma` stays the only fused operation. The pragma is scoped to
//!   that compound statement, so it never changes another kernel compiled in
//!   the same library. File-scope helpers carry include guards for the same
//!   reason. Measured on hardware
//!   (`tests/kir_metal.rs`, `contraction_probe`), a plain `a * b + c` kernel
//!   returns the fused bits with no pragma and the separately rounded bits
//!   with the pragma (`#pragma METAL fp contract(off)` behaves the same).
//! * **`Math`** prints exact functions (`fabs`, `floor`, `ceil`, `trunc`, `fmod`)
//!   plain, `precise::*` (and `1.0f / precise::sqrt` for `rsqrt`) at
//!   `Default` + `Bounded`, `fast::*` under `Relaxed` / `Unsafe` + `Bounded`,
//!   and `kir_math_*` expansions under `--deterministic` (plus `kir_math_erf`
//!   and `kir_math_hypot` at every tier, since MSL has no native `erf` or
//!   `hypot`).
//! * **f32 division follows the tier.** `/` prints plain at the default tier
//!   (IEEE divide) and `fast::divide(a, b)` under `relaxed` and `unsafe`,
//!   which Metal documents as a single `fast::` operation with reduced
//!   precision; integer division is unaffected (it has no fast form and
//!   carries its own definedness helpers).
//! * **Denormals.** Under the default-tier contract (`radix-kir`'s charter),
//!   flush-to-zero sits under `relaxed` alone, with a target-named Metal
//!   denormal exception (operator ruling on #388; MSL permits flushing
//!   subnormals in `f32` and `f16` arithmetic). On Apple M5 Max, `f32`
//!   denormal *arithmetic* results flush to zero at every tier under every
//!   `MTLCompileOptions` row (measured by `radix-device-metal`'s
//!   `tests/metal_denormal_test.rs`; loads and stores preserve the bits),
//!   while `f16` (`half`) arithmetic and `fma(half, half, half)` preserve
//!   subnormals and single-rounding bit-exact across all `MTLCompileOptions`
//!   rows, 2M adversarial/random triples (including 210k subnormal outputs),
//!   1,055 `f32`-double-rounding traps, and all 65,536 EXL3 `MUL1` inputs
//!   (`tests/kir_metal.rs`, `f16_fma_matches_single_rounded_ieee_on_metal`).
//!   Native `fma(half, half, half)` is emitted on Metal under this target
//!   policy rather than refusing unmeasured Metal devices.

use radix_kir::constants_block::{ConstantValue, ConstantsBlock};
use radix_kir::fold::{Fold, FoldOp, FoldOrder, FoldScope};
use radix_kir::ir::{
    ArithOp, Axis, CompareOp, Constant, MathFn, Place, Rounding, StorePolicy, UnaryOp, VarId,
};
use radix_kir::legalize::{Legal, LegalizeError, legalize};
use radix_kir::param::{BoundParam, Param};
use radix_kir::printer::{
    Artifact, Binding, BindingSource, PrintError, Printed, PrintedStage, Printer, admit,
};
use radix_kir::range::Facts;
use radix_kir::types::{AccessWidth, ElemType, ScalarType, Type};
use radix_kir::{
    Determinism, Expr, Kernel, KernelTier, Launch, Program, Size, Stmt, Target, TargetKind,
};
use std::collections::{BTreeMap, BTreeSet};

mod decimal;
mod dot;
mod expressions;
mod folds;
mod hardware;
mod invariant;
mod math;
mod matmul2d;
mod numbers;
mod packed;
pub mod schedule;
mod statements;
mod tile;
#[cfg(test)]
mod tile_epilogue_test;
pub use tile::{FragEpilogue, StoreElem, epilogue_lines, store_lines};

use math::{axis_name, float_literal};

const PRINTER: &str = "metal";

/// Turns floating-point contraction off for the enclosing compound statement;
/// emitted as the first line of each kernel body of a deterministic program,
/// so it never reaches another kernel that shares the library (see the module
/// docs). Verified on hardware (`tests/kir_metal.rs`).
const NO_CONTRACTION: &str = "#pragma clang fp contract(off)";

/// The Metal KIR printer.
#[derive(Debug, Clone, Copy, Default)]
pub struct MetalPrinter;

impl Printer for MetalPrinter {
    fn kind(&self) -> TargetKind {
        TargetKind::Metal
    }

    fn print(&self, program: &Program, target: &Target) -> Result<Printed, PrintError> {
        let mut module = MetalModule::default();
        let mut printed = self.print_into(&mut module, program, target)?;
        printed.artifact = Artifact::Text(module.text());
        Ok(printed)
    }
}

impl MetalPrinter {
    /// Print `program` into `module`: its kernels keep the helpers they call
    /// (the library prints each once), its entries are named unique among the module's, and
    /// its kernels follow the module's. Nothing is added when the program
    /// does not print. The returned [`Printed`] carries each stage's entry
    /// and bindings as the program's record needs them, and as its artifact
    /// only the program's own kernels; the library text is
    /// [`MetalModule::text`].
    ///
    /// # Errors
    ///
    /// As [`Printer::print`].
    pub fn print_into(
        &self,
        module: &mut MetalModule,
        program: &Program,
        target: &Target,
    ) -> Result<Printed, PrintError> {
        admit(program, target, self.kind(), PRINTER)?;
        let legal = legalize(program, target).map_err(legalize_error)?;
        let program = legal.program();
        radix_kir::printer::kernel_stages_only(program, PRINTER)?;
        let mut stages = Vec::new();
        let mut entries = BTreeSet::new();
        let mut kernels = Vec::new();
        for stage in &program.stages {
            let Some(kernel) = stage.kernel() else {
                return Err(PrintError::not_implemented("kernel stage body", PRINTER));
            };
            let entry = unique_entry(stage.name(), &module.entries, &mut entries);
            let mut printer = KernelPrinter::new(&legal, target, kernel, &stage.launch, &entry)?;
            printer.lane_window = stage.lane_window().map(str::to_owned);
            let mut printed = printer.print()?;
            stages.push(PrintedStage {
                entry,
                launch: stage.launch.clone(),
                bindings: std::mem::take(&mut printed.bindings),
            });
            kernels.push(printed);
        }
        let own = kernels
            .iter()
            .map(|kernel| kernel.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        module.entries.extend(entries);
        module.kernels.extend(kernels);
        Ok(Printed {
            artifact: Artifact::Text(own),
            stages,
            extent_map: program.extent_map.clone(),
            scratch: program.scratch.clone(),
        })
    }
}

/// One MSL library of printed KIR programs: the header once, each helper
/// once, then every kernel. Several programs, and kernels the old emitter
/// prints, share one library: helpers sit inside include guards, a kernel's
/// contraction pragma is scoped to its own body, and entry names are chosen
/// by the module, so none of them reaches another kernel.
#[derive(Debug, Clone, Default)]
pub struct MetalModule {
    entries: BTreeSet<String>,
    kernels: Vec<PrintedKernel>,
}

impl MetalModule {
    /// Start an empty library with entry names already reserved so new kernels
    /// disambiguate against them.
    pub fn with_taken_entries(entries: impl IntoIterator<Item = String>) -> Self {
        Self {
            entries: entries.into_iter().collect(),
            kernels: Vec::new(),
        }
    }

    /// The entry symbols of every kernel printed into the module so far.
    pub fn entries(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(String::as_str)
    }

    /// How many kernels the module holds, the next kernel's index.
    pub fn kernel_count(&self) -> usize {
        self.kernels.len()
    }

    /// The library text.
    pub fn text(&self) -> String {
        self.text_of(0..self.kernels.len())
    }

    /// A library of only the kernels in `kernels` (indices from
    /// [`Self::kernel_count`]) and the helpers those kernels call: what one
    /// program compiles to on its own, so a failure in another program's
    /// kernels or helpers cannot reach it.
    pub fn text_of(&self, kernels: std::ops::Range<usize>) -> String {
        let kernels = &self.kernels[kernels];
        let helpers: BTreeSet<Helper> = kernels
            .iter()
            .flat_map(|kernel| kernel.helpers.iter().copied())
            .collect();
        let mut text = String::new();
        text.push_str("// Generated from KIR by the Metal printer. Do not edit.\n");
        text.push_str("#include <metal_stdlib>\n");
        if kernels.iter().any(|kernel| kernel.uses_matmul2d) {
            text.push_str("#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n");
        }
        text.push_str("using namespace metal;\n");
        for helper in &helpers {
            text.push('\n');
            text.push_str(&helper.guarded());
        }
        for kernel in kernels {
            text.push('\n');
            text.push_str(&kernel.text);
        }
        text
    }
}

/// A feature this crate will never support (language rule, target or ABI limit,
/// or operator ruling).
fn impossible(feature: impl Into<String>) -> PrintError {
    PrintError::impossible(feature, PRINTER)
}

/// A valid feature this crate has not implemented yet.
fn not_yet(feature: impl Into<String>) -> PrintError {
    PrintError::not_yet(feature, PRINTER)
}

fn legalize_error(error: LegalizeError) -> PrintError {
    let feature = match error {
        LegalizeError::U64Mixed { operation, other } => {
            let operation = match operation.as_str() {
                "div" | "rem" => "integer division",
                operation => operation,
            };
            format!(
                "{operation} between a u64 and {} (a u64 does not fit the i64 the operands widen to)",
                other.name()
            )
        }
        LegalizeError::PlainStoreMayOverflow { from, to } => format!(
            "a plain store of {} into a {} cell (its value may leave the cell's range; only a trapping store has a fault to write)",
            from.name(),
            to.name()
        ),
        LegalizeError::TrappingConversion { from, to } => format!(
            "a trapping conversion of {} to {} (a value outside the destination needs a fault, which only a store writes)",
            from.name(),
            to.name()
        ),
        LegalizeError::UnsupportedNumeric { operation } => operation,
        LegalizeError::TargetMismatch => "a program built for a different target".to_owned(),
        LegalizeError::InvalidLegalProgram(errors) => {
            format!("invalid legalized KIR: {errors:?}")
        }
    };
    not_yet(feature)
}

/// An internal consistency error, not a feature refusal.
fn internal(feature: impl Into<String>) -> PrintError {
    PrintError::internal(feature, PRINTER)
}

#[cfg(test)]
#[path = "kir/fault_test.rs"]
mod fault_test;

#[cfg(test)]
#[path = "kir_refusal_test.rs"]
mod refusal_tests;

#[cfg(test)]
#[path = "kir/floor_div_test.rs"]
mod floor_div_test;

#[cfg(test)]
#[path = "kir/checked_arith_test.rs"]
mod checked_arith_test;

#[cfg(test)]
#[path = "kir/folds_bool_test.rs"]
mod folds_bool_test;

/// An MSL identifier from a KIR name: letters, digits and underscores only.
fn identifier(name: &str) -> String {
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

/// `kir_<name>`, made unique among the entries of one library.
fn unique_entry(kernel: &str, taken: &BTreeSet<String>, pending: &mut BTreeSet<String>) -> String {
    let base = format!("kir_{}", identifier(kernel));
    let mut entry = base.clone();
    let mut suffix = 1u32;
    while taken.contains(&entry) || pending.contains(&entry) {
        suffix += 1;
        entry = format!("{base}_{suffix}");
    }
    pending.insert(entry.clone());
    entry
}

/// The value and storage types the subset prints. `F16` and `Bf16` are
/// storage only: a load widens them to `float` exactly and a store narrows
/// a `float` to them, so no `half` or `bfloat` value is ever computed on.
/// The narrow integers are cell types: arithmetic on one promotes it to `i64`
/// first (see `numbers`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ty {
    F32,
    F16,
    Bf16,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    Bool,
    /// A `d64` expression value (`faber_d128`): never a cell, parameter or
    /// scratch element, only a local.
    Decimal,
}

impl Ty {
    fn of_scalar(ty: ScalarType) -> Result<Self, PrintError> {
        match ty {
            ScalarType::F32 => Ok(Self::F32),
            ScalarType::F16 => Ok(Self::F16),
            ScalarType::Bf16 => Ok(Self::Bf16),
            ScalarType::I8 => Ok(Self::I8),
            ScalarType::I16 => Ok(Self::I16),
            ScalarType::I32 => Ok(Self::I32),
            ScalarType::I64 => Ok(Self::I64),
            ScalarType::U8 => Ok(Self::U8),
            ScalarType::U16 => Ok(Self::U16),
            ScalarType::U32 => Ok(Self::U32),
            ScalarType::U64 => Ok(Self::U64),
            ScalarType::Bool => Ok(Self::Bool),
            other => Err(not_yet(format!("type {other}"))),
        }
    }

    fn of_type(ty: &Type) -> Result<Self, PrintError> {
        match ty {
            Type::Scalar(scalar) => Self::of_scalar(*scalar),
            other => Err(not_yet(format!("type {other}"))),
        }
    }

    /// A value type: everything but storage-only `f16` and `bf16`.
    fn value(self) -> Result<Self, PrintError> {
        match self {
            // language: f16 and bf16 are storage only
            Self::F16 => Err(impossible("an f16 value (f16 is storage only)")),
            Self::Bf16 => Err(impossible("a bf16 value (bf16 is storage only)")),
            _ => Ok(self),
        }
    }

    const fn msl(self) -> &'static str {
        match self {
            Self::F32 => "float",
            Self::F16 => "half",
            Self::Bf16 => "bfloat",
            Self::I8 => "char",
            Self::I16 => "short",
            Self::I32 => "int",
            Self::I64 => "long",
            Self::U8 => "uchar",
            Self::U16 => "ushort",
            Self::U32 => "uint",
            Self::U64 => "ulong",
            Self::Bool => "bool",
            Self::Decimal => "faber_d128",
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::U64 => "u64",
            Self::Bool => "bool",
            Self::Decimal => "decimal128",
        }
    }

    const fn is_integer(self) -> bool {
        matches!(
            self,
            Self::I8
                | Self::I16
                | Self::I32
                | Self::I64
                | Self::U8
                | Self::U16
                | Self::U32
                | Self::U64
        )
    }

    const fn is_number(self) -> bool {
        !matches!(self, Self::Bool | Self::Decimal)
    }
}

#[derive(Debug, Clone)]
struct PrintedKernel {
    text: String,
    bindings: Vec<Binding>,
    helpers: BTreeSet<Helper>,
    uses_matmul2d: bool,
}

/// A file-scope MSL function a kernel calls, printed once per library.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Helper {
    /// The fault record lock and write.
    FaultWrite,
    /// The ordered combine law's rank class: unseen, NaN, number.
    OrderedClass,
    /// Whether `b` strictly outranks `a` for a maximum.
    OutranksMax,
    /// Whether `b` strictly outranks `a` for a minimum.
    OutranksMin,
    /// Two bytes of a packed buffer as a little-endian `uint`.
    PackedLoad2,
    /// Four bytes of a packed buffer as a little-endian `uint`.
    PackedLoad4,
    /// The four-lane integer dot product, per operand signedness.
    IntDot(bool, bool),
    /// Floor division of `i64`: the quotient rounds toward negative infinity.
    FloorDiv,
    /// The remainder matching floor division: the divisor's sign.
    FloorRem,
    /// Floor quotient of i32 operands, widened to i64.
    FloorDiv32,
    /// Floor remainder of i32 operands.
    FloorRem32,
    /// Ceiling division of 32-bit sizes.
    DivCeil,
    /// Division of `u64`, defined for a zero divisor (`0`).
    UnsignedDiv,
    /// The remainder of `u64`, defined for a zero divisor (`0`).
    UnsignedRem,
    /// A float truncated toward zero into an integer type, saturating: a NaN
    /// is zero and a value past either bound is that bound.
    SaturatingFloatToInt,
    /// Branchless signed 32-bit float conversion, with sanitized cast input.
    SaturatingFloatToI32,
    /// Whether checked word operations leave a signed or unsigned 64-bit carrier.
    CheckedArithmetic,
    /// The `d64` carrier and its arithmetic (`faber_d128_*`), and the
    /// whole-value wrappers the printer calls.
    Decimal,
    /// A `radix-kir-math` transcendental expansion (`kir_math_<name>`).
    Math(radix_kir_math::Function),
    /// Shared sine/cosine reduction used by a same-input quotient.
    SinCosDiv,
    SinCosPair,
    /// Two-operand hypotenuse `kir_math_hypot(y, x)` helper.
    Hypot,
    /// Subnormal-safe `bf16` ↔ `f32` integer bit-manipulation helpers.
    Bfloat16,
}

impl Helper {
    /// The helper inside an include guard, so the printed text of several
    /// programs can share one Metal library without redefining it.
    fn guarded(self) -> String {
        if self == Self::Decimal {
            return format!(
                "#ifndef KIR_HELPER_D64\n#define KIR_HELPER_D64\n{}{}#endif\n",
                crate::d64_msl::D64_HELPERS,
                decimal::WRAPPERS
            );
        }
        if self == Self::SinCosPair {
            return format!(
                "#ifndef KIR_HELPER_SINCOS_PAIR\n#define KIR_HELPER_SINCOS_PAIR\n{}#endif\n",
                math::sincos_pair_helper()
            );
        }
        if self == Self::SinCosDiv {
            return format!(
                "#ifndef KIR_HELPER_SINCOS_DIV\n#define KIR_HELPER_SINCOS_DIV\n{}#endif\n",
                math::sincos_div_helper()
            );
        }
        if let Self::Math(func) = self {
            let guard = format!("KIR_HELPER_MATH_{}", func.name().to_ascii_uppercase());
            return format!(
                "#ifndef {guard}\n#define {guard}\n{}#endif\n",
                math::expansion_helper(func)
            );
        }
        let guard = match self {
            Self::FaultWrite => "KIR_HELPER_FAULT_WRITE",
            Self::OrderedClass => "KIR_HELPER_ORDERED_CLASS",
            Self::OutranksMax => "KIR_HELPER_OUTRANKS_MAX",
            Self::OutranksMin => "KIR_HELPER_OUTRANKS_MIN",
            Self::PackedLoad2 => "KIR_HELPER_PACKED2",
            Self::PackedLoad4 => "KIR_HELPER_PACKED4",
            Self::IntDot(false, false) => "KIR_HELPER_DOT4_UU",
            Self::IntDot(false, true) => "KIR_HELPER_DOT4_US",
            Self::IntDot(true, false) => "KIR_HELPER_DOT4_SU",
            Self::IntDot(true, true) => "KIR_HELPER_DOT4_SS",
            Self::FloorDiv => "KIR_HELPER_FLOOR_DIV",
            Self::FloorRem => "KIR_HELPER_FLOOR_REM",
            Self::FloorDiv32 => "KIR_HELPER_FLOOR_DIV32",
            Self::FloorRem32 => "KIR_HELPER_FLOOR_REM32",
            Self::DivCeil => "KIR_HELPER_DIV_CEIL",
            Self::UnsignedDiv => "KIR_HELPER_UDIV",
            Self::UnsignedRem => "KIR_HELPER_UREM",
            Self::SaturatingFloatToInt => "KIR_HELPER_SAT_F2I",
            Self::SaturatingFloatToI32 => "KIR_HELPER_SAT_F2I32",
            Self::CheckedArithmetic => "KIR_HELPER_CHECKED_ARITHMETIC",
            Self::Hypot => "KIR_HELPER_MATH_HYPOT",
            Self::Bfloat16 => "KIR_HELPER_BFLOAT16",
            Self::Decimal | Self::Math(_) | Self::SinCosDiv | Self::SinCosPair => "kir_math",
        };
        format!("#ifndef {guard}\n#define {guard}\n{}#endif\n", self.text())
    }

    /// The helper's MSL name.
    const fn symbol(self) -> &'static str {
        match self {
            Self::FaultWrite => "kir_fault_write",
            Self::OrderedClass => "kir_ordered_class",
            Self::OutranksMax => "kir_outranks_max",
            Self::OutranksMin => "kir_outranks_min",
            Self::PackedLoad2 => "kir_packed2",
            Self::PackedLoad4 => "kir_packed4",
            Self::IntDot(false, false) => "kir_dot4_uu",
            Self::IntDot(false, true) => "kir_dot4_us",
            Self::IntDot(true, false) => "kir_dot4_su",
            Self::IntDot(true, true) => "kir_dot4_ss",
            Self::FloorDiv => "kir_floor_div",
            Self::FloorRem => "kir_floor_rem",
            Self::FloorDiv32 => "kir_floor_div32",
            Self::FloorRem32 => "kir_floor_rem32",
            Self::DivCeil => "kir_div_ceil",
            Self::UnsignedDiv => "kir_udiv",
            Self::UnsignedRem => "kir_urem",
            Self::SaturatingFloatToInt => "kir_sat_f2i",
            Self::SaturatingFloatToI32 => "kir_sat_f2i32",
            Self::CheckedArithmetic => "kir_add_overflows",
            Self::Hypot => "kir_math_hypot",
            Self::Bfloat16 => "kir_f32_to_bf16_rne",
            Self::Decimal => "kir_dec",
            Self::Math(_) | Self::SinCosDiv | Self::SinCosPair => "kir_math",
        }
    }

    const fn text(self) -> &'static str {
        match self {
            // The lane word also locks the code and detail; the winner fences
            // their stores before publishing its lane and releasing the lock.
            Self::FaultWrite => {
                r#"static __attribute__((noinline)) void kir_fault_write(device atomic_uint* kir_fault, uint kir_f_want, uint code, ulong detail) {
    uint kir_f_old = atomic_load_explicit(&kir_fault[2], memory_order_relaxed);
    while (true) {
        const uint kir_f_low = kir_f_old & 0x7fffffffu;
        if (kir_f_low != 0u && kir_f_low <= kir_f_want) { break; }
        if ((kir_f_old & 0x80000000u) != 0u) {
            kir_f_old = atomic_load_explicit(&kir_fault[2], memory_order_relaxed);
            continue;
        }
        if (atomic_compare_exchange_weak_explicit(&kir_fault[2], &kir_f_old, kir_f_want | 0x80000000u, memory_order_relaxed, memory_order_relaxed)) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            atomic_store_explicit(&kir_fault[0], code, memory_order_relaxed);
            atomic_store_explicit(&kir_fault[4], uint(detail), memory_order_relaxed);
            atomic_store_explicit(&kir_fault[5], uint(detail >> 32), memory_order_relaxed);
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            atomic_store_explicit(&kir_fault[2], kir_f_want, memory_order_relaxed);
            break;
        }
    }
}
"#
            }
            Self::PackedLoad2 => {
                "static inline uint kir_packed2(device const uchar* p, ulong i) {\n    \
                 return uint(as_type<ushort>(uchar2(*(device const packed_uchar2*)(p + i))));\n}\n"
            }
            Self::PackedLoad4 => {
                "static inline uint kir_packed4(device const uchar* p, ulong i) {\n    \
                 return as_type<uint>(uchar4(*(device const packed_uchar4*)(p + i)));\n}\n"
            }
            // The four products sum within i32; adding c only afterward avoids
            // overflowing an intermediate when later lanes cancel.
            Self::IntDot(a_signed, b_signed) => match (a_signed, b_signed) {
                (false, false) => {
                    "static inline int kir_dot4_uu(uint a, uint b, int c) {\n    \
                     uchar4 x = as_type<uchar4>(a); uchar4 y = as_type<uchar4>(b);\n    \
                     return c + (int(x.x) * int(y.x) + int(x.y) * int(y.y) + int(x.z) * int(y.z) + int(x.w) * int(y.w));\n}\n"
                }
                (false, true) => {
                    "static inline int kir_dot4_us(uint a, uint b, int c) {\n    \
                     uchar4 x = as_type<uchar4>(a); char4 y = as_type<char4>(b);\n    \
                     return c + (int(x.x) * int(y.x) + int(x.y) * int(y.y) + int(x.z) * int(y.z) + int(x.w) * int(y.w));\n}\n"
                }
                (true, false) => {
                    "static inline int kir_dot4_su(uint a, uint b, int c) {\n    \
                     char4 x = as_type<char4>(a); uchar4 y = as_type<uchar4>(b);\n    \
                     return c + (int(x.x) * int(y.x) + int(x.y) * int(y.y) + int(x.z) * int(y.z) + int(x.w) * int(y.w));\n}\n"
                }
                (true, true) => {
                    "static inline int kir_dot4_ss(uint a, uint b, int c) {\n    \
                     char4 x = as_type<char4>(a); char4 y = as_type<char4>(b);\n    \
                     return c + (int(x.x) * int(y.x) + int(x.y) * int(y.y) + int(x.z) * int(y.z) + int(x.w) * int(y.w));\n}\n"
                }
            },
            Self::FloorDiv => {
                "static inline long kir_floor_div(long a, long b) {\n    \
                 if (b == 0l || (a == (-9223372036854775807l - 1l) && b == -1l)) { return 0l; }\n    \
                 long q = a / b; long r = a - q * b;\n    \
                 return (r != 0l && ((r < 0l) != (b < 0l))) ? q - 1l : q;\n}\n"
            }
            Self::FloorRem => {
                "static inline long kir_floor_rem(long a, long b) {\n    \
                 if (b == 0l || b == -1l) { return 0l; }\n    \
                 long r = a % b;\n    \
                 return (r != 0l && ((r < 0l) != (b < 0l))) ? r + b : r;\n}\n"
            }
            Self::FloorDiv32 => {
                "static inline long kir_floor_div32(int a, int b) {\n    \
                 if (b == 0) { return 0l; }\n    \
                 if (b == -1) { return -(long)a; }\n    \
                 int q = a / b; int r = a - q * b;\n    \
                 return (r != 0 && ((r < 0) != (b < 0))) ? (long)q - 1l : (long)q;\n}\n"
            }
            Self::FloorRem32 => {
                "static inline int kir_floor_rem32(int a, int b) {\n    \
                 if (b == 0 || b == -1) { return 0; }\n    \
                 int r = a % b;\n    \
                 return (r != 0 && ((r < 0) != (b < 0))) ? r + b : r;\n}\n"
            }
            Self::DivCeil => {
                "static inline uint kir_div_ceil(uint a, uint b) {\n    \
                 uint q = a / b; return q + (q * b != a ? 1u : 0u);\n}\n"
            }
            Self::UnsignedDiv => {
                "static inline ulong kir_udiv(ulong a, ulong b) {\n    \
                 return b == 0ul ? 0ul : a / b;\n}\n"
            }
            Self::UnsignedRem => {
                "static inline ulong kir_urem(ulong a, ulong b) {\n    \
                 return b == 0ul ? 0ul : a % b;\n}\n"
            }
            Self::SaturatingFloatToI32 => {
                "static inline int kir_sat_f2i32(float x) {\n    \
                 bool fits = x >= -2147483648.0f && x < 2147483648.0f;\n    \
                 int value = int(select(0.0f, x, fits));\n    \
                 value = select(value, (-2147483647 - 1), x < -2147483648.0f);\n    \
                 return select(value, 2147483647, x >= 2147483648.0f);\n}\n"
            }
            Self::SaturatingFloatToInt => {
                "template <typename T>\nstatic inline T kir_sat_f2i(float x, float low_f, \
                 float high_f, T low, T high) {\n    \
                 return isnan(x) ? T(0) : (x >= high_f ? high : (x <= low_f ? low : T(x)));\n}\n"
            }
            Self::CheckedArithmetic => {
                r#"static inline bool kir_add_overflows(long a, long b) {
    return (b > 0l && a > 9223372036854775807l - b) ||
           (b < 0l && a < (-9223372036854775807l - 1l) - b);
}
static inline bool kir_sub_overflows(long a, long b) {
    return (b > 0l && a < (-9223372036854775807l - 1l) + b) ||
           (b < 0l && a > 9223372036854775807l + b);
}
// Both multiply checks read the high half of the 128-bit product with the
// `mulhi` device function: the signed one compares it against the low
// product's sign extension, the unsigned one against zero. They divide by
// nothing — a run-time division inside a fault-guarded branch is a shape the
// Metal shader compiler service fails to legalize on this host's OS (the
// pipeline creation dies with XPC_ERROR_CONNECTION_INTERRUPTED), which made
// every kernel whose checked arithmetic named two run-time words refuse to
// launch.
static inline bool kir_mul_overflows(long a, long b) {
    long lo = as_type<long>(as_type<ulong>(a) * as_type<ulong>(b));
    return mulhi(a, b) != (lo >> 63);
}
static inline bool kir_add_overflows(ulong a, ulong b) { return a > (~0ul - b); }
static inline bool kir_sub_overflows(ulong a, ulong b) { return a < b; }
static inline bool kir_mul_overflows(ulong a, ulong b) {
    return mulhi(a, b) != 0ul;
}
static inline bool kir_shl_overflows(long a, long b) {
    if (b < 0l) { return true; }
    if (a == 0l) { return false; }
    if (b >= 64l) { return true; }
    if (b == 63l) { return a != -1l; }
    long factor = 1l << b;
    return a > 0l ? a > 9223372036854775807l / factor : a < (-9223372036854775807l - 1l) / factor;
}
static inline bool kir_shl_overflows(ulong a, ulong b) {
    if (a == 0ul) { return false; }
    if (b >= 64ul) { return true; }
    return a > (~0ul >> b);
}
"#
            }
            Self::Bfloat16 => {
                "static inline float kir_bf16_to_f32(bfloat x) {\n    \
                 return as_type<float>(static_cast<uint>(as_type<ushort>(x)) << 16u);\n}\n\
                 static inline float2 kir_bf16x2_to_f32(ushort2 bits) {\n    \
                 return as_type<float2>(uint2(bits) << 16u);\n}\n\
                 static inline float4 kir_bf16x4_to_f32(ushort4 bits) {\n    \
                 return as_type<float4>(uint4(bits) << 16u);\n}\n\
                 static inline ushort kir_f32_to_bf16_rne(float x) {\n    \
                 uint bits = as_type<uint>(x);\n    \
                 if ((bits & 0x7fffffffu) > 0x7f800000u) { return static_cast<ushort>((bits >> 16u) | 0x0040u); }\n    \
                 uint rounding_bias = 0x7fffu + ((bits >> 16u) & 1u);\n    \
                 return static_cast<ushort>((bits + rounding_bias) >> 16u);\n}\n"
            }
            Self::Hypot => math::HYPOT_HELPER,
            Self::Decimal => decimal::WRAPPERS,
            Self::Math(_) | Self::SinCosDiv | Self::SinCosPair => "",
            Self::OrderedClass => {
                "static inline uint kir_ordered_class(float v, uint i) {\n    \
                 return i == 0xffffffffu ? 0u : (isnan(v) ? 1u : 2u);\n}\n"
            }
            Self::OutranksMax => {
                "static inline bool kir_outranks_max(float av, uint ai, float bv, uint bi) {\n    \
                 uint ca = kir_ordered_class(av, ai);\n    \
                 uint cb = kir_ordered_class(bv, bi);\n    \
                 if (ca != cb) { return cb > ca; }\n    \
                 if (ca == 0u) { return false; }\n    \
                 if (ca == 1u) { return bi < ai; }\n    \
                 return bv > av || (!(bv < av) && bi < ai);\n}\n"
            }
            Self::OutranksMin => {
                "static inline bool kir_outranks_min(float av, uint ai, float bv, uint bi) {\n    \
                 uint ca = kir_ordered_class(av, ai);\n    \
                 uint cb = kir_ordered_class(bv, bi);\n    \
                 if (ca != cb) { return cb > ca; }\n    \
                 if (ca == 0u) { return false; }\n    \
                 if (ca == 1u) { return bi < ai; }\n    \
                 return bv < av || (!(bv > av) && bi < ai);\n}\n"
            }
        }
    }
}

/// The index an unseen ordered partial carries.
const UNSEEN: &str = "0xffffffffu";

/// The threadgroup arrays a workgroup fold combines its lanes through.
const FOLD_VALUES: &str = "kir_fold_v";
const FOLD_INDICES: &str = "kir_fold_i";

struct BufferInfo {
    name: String,
    elem: Ty,
}

struct KernelPrinter<'a> {
    program: &'a Program,
    /// The target's SIMD-group width: a subgroup fold's width.
    simd: u32,
    /// Scratch buffers bound to this stage: KIR name to (MSL name, element).
    scratch: BTreeMap<String, (String, Ty)>,
    tier: KernelTier,
    determinism: Determinism,
    kernel: &'a Kernel,
    launch: &'a Launch,
    entry: &'a str,
    /// The interval facts of the body, shared with the other printers.
    facts: Facts,
    /// Enable loop induction only in kernels that contain a candidate select.
    word_induction: bool,
    /// Whether the stage binds the device fault record.
    fault_record: bool,
    /// Shared arrays: KIR name to (MSL name, element type).
    shared: BTreeMap<String, (String, Ty)>,
    /// Private arrays: KIR name to (MSL name, element type, read-only).
    private: BTreeMap<String, (String, Ty, bool)>,
    /// File-scope constant declarations emitted immediately before this kernel.
    module_scope: Vec<String>,
    /// Threadgroup declarations at kernel scope, before any statement.
    kernel_scope: Vec<String>,
    /// Mutable private array declarations (`T p_name[len] = {};`), emitted
    /// after any leading pure entry early-return guards so an early-exiting
    /// thread skips private-array zero-initialization.
    private_scope: Vec<String>,
    helpers: BTreeSet<Helper>,
    /// Whether this kernel emits Metal 4 `mpp::tensor_ops::matmul2d`.
    uses_matmul2d: bool,
    /// Folds printed so far, for fresh names.
    folds: u32,
    /// The threadgroup fold arrays declared so far: the value arrays by name,
    /// and whether the index array is.
    fold_arrays: (BTreeSet<String>, bool),
    buffers: BTreeMap<String, BufferInfo>,
    /// Packed buffer parameters: KIR name to MSL name (`device const uchar*`).
    packed: BTreeMap<String, String>,
    /// `(buffer, axis)` to the MSL read of the extent.
    extents: BTreeMap<(String, u8), String>,
    scalars: BTreeMap<String, (String, Ty)>,
    /// Record-typed scalar parameters: KIR name to MSL name and the layout.
    records: BTreeMap<String, (String, radix_kir::types::Record)>,
    /// `Range` parameters: KIR name to MSL name.
    ranges: BTreeMap<String, String>,
    slab_origins: BTreeMap<String, String>,
    /// The `Range` parameter of a stage that splits its lanes: a fault's lane
    /// is the window's `first` plus the grid position.
    lane_window: Option<String>,
    var_types: BTreeMap<VarId, Ty>,
    /// Immutable u64 values backed by a zero-extended u32 local.
    widened_words: BTreeSet<VarId>,
    /// Wrapping ring `Let` chains consumed only by a 32-bit wrapping conversion.
    reduced_bindings: BTreeSet<VarId>,
    /// Immutable reduced 32-bit `uint` locals emitted for `reduced_bindings`.
    reduced_words: BTreeSet<VarId>,
    /// Straight-line `var == base + const_offset` index relationships (all bounded in `u32`).
    index_offsets: BTreeMap<VarId, (VarId, u32)>,
    /// The fragments declared in each enclosing block, innermost last: a
    /// fragment defined again assigns the one variable of its first
    /// definition instead of shadowing it (see `tile`).
    frag_scopes: Vec<BTreeSet<radix_kir::FragId>>,
    /// Variables bound to a wide load: the element type and the lane count.
    wide_vars: BTreeMap<VarId, (Ty, u32)>,
    declarations: Vec<String>,
    bindings: Vec<Binding>,
    body: String,
    depth: usize,
}

impl<'a> KernelPrinter<'a> {
    fn new(
        legal: &'a Legal,
        target: &Target,
        kernel: &'a Kernel,
        launch: &'a Launch,
        entry: &'a str,
    ) -> Result<Self, PrintError> {
        let program = legal.program();
        let fault_record = kernel.faults_with_scratch(&program.scratch);
        let word_induction = invariant::has_loop_minmax(&kernel.body, false);
        let mut printer = Self {
            program,
            simd: target.subgroup_width,
            scratch: BTreeMap::new(),
            tier: program.tier,
            determinism: program.determinism,
            kernel,
            launch,
            entry,
            facts: if word_induction {
                Facts::analyze_without_checks_with_assumptions(
                    &kernel.body,
                    &kernel.params,
                    Some(launch),
                    &kernel.assumptions,
                )
            } else {
                Facts::analyze_kernel(kernel, Some(launch))
            },
            word_induction,
            fault_record,
            shared: BTreeMap::new(),
            private: BTreeMap::new(),
            module_scope: Vec::new(),
            kernel_scope: Vec::new(),
            private_scope: Vec::new(),
            helpers: BTreeSet::new(),
            uses_matmul2d: false,
            folds: 0,
            fold_arrays: (BTreeSet::new(), false),
            buffers: BTreeMap::new(),
            packed: BTreeMap::new(),
            extents: BTreeMap::new(),
            scalars: BTreeMap::new(),
            records: BTreeMap::new(),
            ranges: BTreeMap::new(),
            slab_origins: BTreeMap::new(),
            lane_window: None,
            var_types: BTreeMap::new(),
            widened_words: BTreeSet::new(),
            reduced_bindings: radix_kir::word_uses::reduced_bindings(&kernel.body),
            reduced_words: BTreeSet::new(),
            index_offsets: BTreeMap::new(),
            frag_scopes: vec![BTreeSet::new()],
            wide_vars: BTreeMap::new(),
            declarations: Vec::new(),
            bindings: Vec::new(),
            body: String::new(),
            depth: 1,
        };
        printer.parameters()?;
        Ok(printer)
    }

    fn parameters(&mut self) -> Result<(), PrintError> {
        // One aligned constants block per stage: the window, slab origins,
        // extents and scalars (and any `Param::Constants` slots) fold
        // into it, wherever in the parameter list they appear.
        let block_name = self
            .kernel
            .params
            .iter()
            .find_map(|param| match param {
                Param::Constants { name, .. } => Some(name.clone()),
                _ => None,
            })
            .unwrap_or_else(|| "stage".to_owned());
        let block = ConstantsBlock::layout(&block_name, &self.kernel.params)
            .map_err(|error| not_yet(error.to_string()))?;
        let mut names = BTreeSet::new();
        // The block's MSL name, once it is declared.
        let mut block_msl: Option<String> = None;
        for param in &self.kernel.params {
            // The folded kinds keep their MSL naming for the collision check,
            // but have no binding of their own: they read the block.
            let folded = matches!(
                param,
                Param::Extent { .. }
                    | Param::Range { .. }
                    | Param::SlabOrigin { .. }
                    | Param::Constants { .. }
            ) || matches!(
                param,
                Param::Scalar {
                    ty: Type::Scalar(_),
                    ..
                }
            );
            if folded {
                let folded_name = match param {
                    Param::Extent { buffer, axis } => {
                        Some(format!("e_{}_{axis}", identifier(buffer)))
                    }
                    Param::Scalar { name, .. } => Some(format!("s_{}", identifier(name))),
                    Param::Range { name } => Some(format!("r_{}", identifier(name))),
                    Param::SlabOrigin { buffer } => Some(format!("o_{}", identifier(buffer))),
                    _ => None,
                };
                if let Some(folded_name) = folded_name
                    && !names.insert(folded_name)
                {
                    return Err(not_yet(
                        "parameter names that collide once made MSL identifiers",
                    ));
                }
                // Declare the block once, at the position of the first folded
                // parameter.
                if block_msl.is_none() {
                    let slot_index = u32::try_from(self.bindings.len())
                        // target: parameter slots are 32-bit
                        .map_err(|_| impossible("more than 2^32 parameters"))?;
                    let msl_name = format!("k_{}", identifier(&block_name));
                    if !names.insert(msl_name.clone()) {
                        return Err(not_yet(
                            "parameter names that collide once made MSL identifiers",
                        ));
                    }
                    self.declarations.push(format!(
                        "constant uint2* {msl_name} [[buffer({slot_index})]]"
                    ));
                    self.bindings.push(Binding {
                        slot: slot_index,
                        source: BindingSource::Constants(block.clone()),
                    });
                    block_msl = Some(msl_name);
                }
                continue;
            }
            let slot_index = u32::try_from(self.bindings.len())
                // target: parameter slots are 32-bit
                .map_err(|_| impossible("more than 2^32 parameters"))?;
            let (declaration, name) = match param {
                Param::Buffer {
                    name,
                    elem: ElemType::Packed(_),
                    access,
                    ..
                } => {
                    if *access != radix_kir::Access::Read {
                        return Err(not_yet("a packed buffer that is not read-only"));
                    }
                    let msl_name = format!("b_{}", identifier(name));
                    self.packed.insert(name.clone(), msl_name.clone());
                    (
                        format!("device const uchar* {msl_name} [[buffer({slot_index})]]"),
                        msl_name,
                    )
                }
                Param::Buffer {
                    name,
                    elem: ElemType::Value(ty),
                    access,
                    ..
                } => {
                    let ty = Ty::of_type(ty)?;
                    let msl_name = format!("b_{}", identifier(name));
                    let qualifier = match access {
                        radix_kir::Access::Read => "device const",
                        radix_kir::Access::Write | radix_kir::Access::ReadWrite => "device",
                    };
                    self.buffers.insert(
                        name.clone(),
                        BufferInfo {
                            name: msl_name.clone(),
                            elem: ty,
                        },
                    );
                    (
                        format!(
                            "{qualifier} {}* {msl_name} [[buffer({slot_index})]]",
                            ty.msl()
                        ),
                        msl_name,
                    )
                }
                Param::Scalar {
                    name,
                    ty: Type::Record(record),
                } => {
                    let msl_name = format!("s_{}", identifier(name));
                    self.records
                        .insert(name.clone(), (msl_name.clone(), record.clone()));
                    (
                        format!("constant uchar* {msl_name} [[buffer({slot_index})]]"),
                        msl_name,
                    )
                }
                Param::Scalar { ty, .. } => {
                    // A scalar of a non-number type is refused by name.
                    Ty::of_type(ty)?;
                    return Err(not_yet("bool scalar parameters"));
                }
                other => {
                    return Err(impossible(format!(
                        "folded parameter {other:?} is bound on its own"
                    )));
                }
            };
            if !names.insert(name) {
                return Err(not_yet(
                    "parameter names that collide once made MSL identifiers",
                ));
            }
            self.declarations.push(declaration);
            self.bindings.push(Binding {
                slot: slot_index,
                source: BindingSource::Param(BoundParam::of(param).ok_or_else(|| {
                    internal("a folded parameter was not bound in the constants block")
                })?),
            });
        }
        // The maps the body reads, from the block's layout: two `u32` words at
        // an eight-byte slot, one `u32` extent word, or a scalar at its offset.
        if let Some(msl_name) = block_msl {
            for entry in &block.entries {
                match &entry.value {
                    ConstantValue::Window(name) => {
                        self.ranges
                            .insert(name.clone(), format!("{msl_name}[{}]", entry.offset / 8));
                    }
                    ConstantValue::SlabOrigin { buffer } => {
                        self.slab_origins
                            .insert(buffer.clone(), format!(
                                "ulong2(((constant ulong*){msl_name})[{}], ((constant ulong*){msl_name})[{}])",
                                entry.offset / 8, entry.offset / 8 + 1
                            ));
                    }
                    ConstantValue::Extent { buffer, axis } => {
                        self.extents.insert(
                            (buffer.clone(), *axis),
                            format!("((constant uint*){msl_name})[{}]", entry.offset / 4),
                        );
                    }
                    ConstantValue::Scalar { name, ty } => {
                        let ty = Ty::of_scalar(*ty)?.value()?;
                        let expression = if ty == Ty::Bool {
                            format!(
                                "((*(constant uchar*)((constant uchar*){msl_name} + {})) != 0)",
                                entry.offset
                            )
                        } else {
                            format!(
                                "(*(constant {}*)((constant uchar*){msl_name} + {}))",
                                ty.msl(),
                                entry.offset
                            )
                        };
                        self.scalars.insert(name.clone(), (expression, ty));
                    }
                }
            }
        }
        // The program scratch this stage touches, bound after its parameters.
        for name in self.kernel.scratch_names() {
            let declaration = self
                .program
                .scratch
                .iter()
                .find(|s| s.name == name)
                .ok_or_else(|| internal(format!("scratch `{name}` is not declared")))?;
            // A boolean scratch element is a plain `device bool*`: the staged
            // grid partials of `all` and `any` load and store it like any
            // other cell, and `Decimal` never reaches a declaration.
            let ty = Ty::of_type(&declaration.elem)?;
            let slot_index = u32::try_from(self.bindings.len())
                // target: parameter slots are 32-bit
                .map_err(|_| impossible("more than 2^32 parameters"))?;
            let msl_name = format!("x_{}", identifier(&name));
            if !names.insert(msl_name.clone()) {
                return Err(not_yet(
                    "scratch names that collide once made MSL identifiers",
                ));
            }
            self.declarations.push(format!(
                "device {}* {msl_name} [[buffer({slot_index})]]",
                ty.msl()
            ));
            self.bindings.push(Binding {
                slot: slot_index,
                source: BindingSource::Scratch(name.clone()),
            });
            self.scratch.insert(name, (msl_name, ty));
        }
        if self.fault_record {
            let slot_index = u32::try_from(self.bindings.len())
                // target: parameter slots are 32-bit
                .map_err(|_| impossible("more than 2^32 parameters"))?;
            self.declarations.push(format!(
                "device atomic_uint* kir_fault [[buffer({slot_index})]]"
            ));
            self.bindings.push(Binding {
                slot: slot_index,
                source: BindingSource::FaultRecord,
            });
        }
        for array in &self.kernel.shared {
            if array.stride.is_some() {
                return Err(not_yet("strided shared arrays"));
            }
            let Size::Literal(len) = array.len else {
                return Err(not_yet("a shared array whose length is not a literal"));
            };
            let ty = Ty::of_type(&array.elem)?.value()?;
            let msl_name = format!("sh_{}", identifier(&array.name));
            if !names.insert(msl_name.clone()) {
                return Err(not_yet(
                    "shared array names that collide once made MSL identifiers",
                ));
            }
            self.kernel_scope
                .push(format!("threadgroup {} {msl_name}[{len}];", ty.msl()));
            self.shared.insert(array.name.clone(), (msl_name, ty));
        }
        let mut const_names = BTreeSet::new();
        for array in &self.kernel.private {
            let Size::Literal(len) = array.len else {
                return Err(not_yet("a private array whose length is not a literal"));
            };
            if len == 0 {
                return Err(not_yet("zero-length private arrays"));
            }
            // A private element is storage, so `f16` and `bf16` are kept as
            // they are: a load widens one to `float` and a store narrows back.
            let ty = Ty::of_type(&array.elem)?;
            if let Some(values) = &array.init {
                let msl_name = format!("{}_c_{}", self.entry, identifier(&array.name));
                if !const_names.insert(msl_name.clone()) {
                    return Err(not_yet(
                        "private array names that collide once made MSL identifiers",
                    ));
                }
                let mut items = Vec::with_capacity(values.len());
                for item in values {
                    items.push(Self::const_array_item(item, ty)?);
                }
                self.module_scope.push(format!(
                    "constant {} {msl_name}[{len}] = {{ {} }};",
                    ty.msl(),
                    items.join(", ")
                ));
                self.private
                    .insert(array.name.clone(), (msl_name, ty, true));
            } else {
                let msl_name = format!("p_{}", identifier(&array.name));
                if !names.insert(msl_name.clone()) {
                    return Err(not_yet(
                        "private array names that collide once made MSL identifiers",
                    ));
                }
                self.private_scope
                    .push(format!("{} {msl_name}[{len}] = {{}};", ty.msl()));
                self.private
                    .insert(array.name.clone(), (msl_name, ty, false));
            }
        }
        Ok(())
    }

    fn print(mut self) -> Result<PrintedKernel, PrintError> {
        let body = self.kernel.body.clone();
        let leading_guards = body
            .iter()
            .take_while(|stmt| is_pure_entry_early_return(stmt))
            .count();
        if leading_guards > 0 && !self.private_scope.is_empty() {
            let private_decls = std::mem::take(&mut self.private_scope);
            self.flow_block_with_private(&body, leading_guards, &private_decls)?;
        } else {
            self.flow_block(&body)?;
        }
        let mut text = String::new();
        for declaration in &self.module_scope {
            text.push_str(declaration);
            text.push('\n');
        }
        if !self.module_scope.is_empty() {
            text.push('\n');
        }
        text.push_str(&format!("kernel void {}(\n", self.entry));
        for declaration in &self.declarations {
            text.push_str("    ");
            text.push_str(declaration);
            text.push_str(",\n");
        }
        text.push_str("    uint3 kir_tid [[thread_position_in_threadgroup]],\n");
        text.push_str("    uint3 kir_gid [[threadgroup_position_in_grid]],\n");
        text.push_str("    uint3 kir_gsz [[threads_per_threadgroup]],\n");
        text.push_str("    uint kir_sl [[thread_index_in_simdgroup]])\n{\n");
        if self.determinism == Determinism::Deterministic {
            text.push_str("    ");
            text.push_str(NO_CONTRACTION);
            text.push('\n');
        }
        for declaration in &self.kernel_scope {
            text.push_str("    ");
            text.push_str(declaration);
            text.push('\n');
        }
        for declaration in &self.private_scope {
            text.push_str("    ");
            text.push_str(declaration);
            text.push('\n');
        }
        text.push_str(&self.body);
        text.push_str("}\n");
        Ok(PrintedKernel {
            text,
            bindings: self.bindings,
            helpers: self.helpers,
            uses_matmul2d: self.uses_matmul2d,
        })
    }

    fn flow_block_with_private(
        &mut self,
        block: &[Stmt],
        emit_private_after: usize,
        private_decls: &[String],
    ) -> Result<(), PrintError> {
        self.index_offsets.clear();
        let mut marks = Vec::new();
        for stmt in &block[..emit_private_after] {
            self.stmt(stmt)?;
            if let Stmt::If { cond, .. } = stmt {
                marks.push(self.facts.push_flow_guard(cond, false));
            }
        }
        for declaration in private_decls {
            self.line(declaration);
        }
        let rest_result = self.flow_block(&block[emit_private_after..]);
        for mark in marks.into_iter().rev() {
            self.facts.pop_guards(mark);
        }
        rest_result
    }

    fn line(&mut self, text: &str) {
        for _ in 0..self.depth {
            self.body.push_str("    ");
        }
        self.body.push_str(text);
        self.body.push('\n');
    }

    fn flow_block(&mut self, block: &[Stmt]) -> Result<(), PrintError> {
        self.index_offsets.clear();
        let mut marks = Vec::new();
        let mut iter = block.iter().peekable();
        while let Some(stmt) = iter.next() {
            if self.tier == KernelTier::Default
                && let Some(next) = iter.peek().copied()
                && let Some((first, second, input, sine_first)) =
                    radix_kir::ir::adjacent_sincos(stmt, next)
            {
                let (x, ty) = self.expr(&Expr::Var(input))?;
                if ty == Ty::F32 {
                    self.helpers.insert(Helper::SinCosPair);
                    self.line(&format!(
                        "const float2 kir_sc_v{} = kir_math_sincos_pair({x});",
                        first.0
                    ));
                    let (a, b) = if sine_first { ("x", "y") } else { ("y", "x") };
                    self.line(&format!(
                        "const float v{} = kir_sc_v{}.{a};",
                        first.0, first.0
                    ));
                    self.line(&format!(
                        "const float v{} = kir_sc_v{}.{b};",
                        second.0, first.0
                    ));
                    self.var_types.insert(first, ty);
                    self.var_types.insert(second, ty);
                    self.index_offsets.retain(|k, (base, _)| {
                        *k != first && *k != second && *base != first && *base != second
                    });
                    if let Stmt::Let { value, .. } = stmt {
                        self.facts.pin_let(first, value);
                    }
                    if let Stmt::Let { value, .. } = next {
                        self.facts.pin_let(second, value);
                    }
                    iter.next();
                    continue;
                }
            }
            if let Stmt::Let { var, .. }
            | Stmt::Var { var, .. }
            | Stmt::Assign { var, .. }
            | Stmt::Atomic {
                result: Some(var), ..
            } = stmt
            {
                self.index_offsets
                    .retain(|k, (base, _)| k != var && base != var);
            }
            self.stmt(stmt)?;
            match stmt {
                Stmt::Let { var, value } => {
                    self.facts.pin_let(*var, value);
                    self.record_index_offset(*var, value);
                }
                Stmt::Assign { var, value } => {
                    if self.word_induction {
                        self.facts.record_flow_assign(*var, value);
                    } else {
                        self.facts.invalidate_flow_var(*var);
                    }
                    self.record_index_offset(*var, value);
                }
                Stmt::Atomic {
                    result: Some(var), ..
                } => self.facts.invalidate_flow_var(*var),
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                } => {
                    let then_exits = radix_kir::range::block_exits_arm(then_block);
                    let else_exits = radix_kir::range::block_exits_arm(else_block);
                    if then_exits && !else_exits {
                        marks.push(self.facts.push_flow_guard(cond, false));
                        self.facts.invalidate_assigned_in(else_block);
                    } else if else_exits && !then_exits {
                        marks.push(self.facts.push_flow_guard(cond, true));
                        self.facts.invalidate_assigned_in(then_block);
                    } else {
                        self.facts.invalidate_assigned_in(then_block);
                        self.facts.invalidate_assigned_in(else_block);
                    }
                }
                Stmt::For { body, .. } | Stmt::Loop { body } => {
                    self.facts.invalidate_assigned_in(body)
                }
                _ => {}
            }
        }
        for mark in marks.into_iter().rev() {
            self.facts.pop_guards(mark);
        }
        self.index_offsets.clear();
        Ok(())
    }

    fn block(&mut self, block: &[Stmt]) -> Result<(), PrintError> {
        self.depth += 1;
        self.frag_scopes.push(BTreeSet::new());
        let printed = self.flow_block(block);
        self.frag_scopes.pop();
        self.depth -= 1;
        printed
    }

    fn var_ty(&self, var: VarId) -> Result<Ty, PrintError> {
        self.var_types
            .get(&var)
            .copied()
            .ok_or_else(|| internal(format!("variable v{} with no known type", var.0)))
    }
}

/// Whether `stmt` is a leading pure early-return guard (`if (cond) { return; }`)
/// that does not touch private or shared arrays, locals, or collectives, so it
/// can run before mutable private-array zero-initialization in MSL.
fn is_pure_entry_early_return(stmt: &Stmt) -> bool {
    let Stmt::If {
        cond,
        then_block,
        else_block,
    } = stmt
    else {
        return false;
    };
    if !else_block.is_empty() || !matches!(then_block.as_slice(), [Stmt::Return]) {
        return false;
    }
    fn pure(expr: &Expr) -> bool {
        let head = match expr {
            Expr::Var(_)
            | Expr::SubgroupBroadcast { .. }
            | Expr::SubgroupShuffle { .. }
            | Expr::WorkgroupBroadcast { .. } => false,
            Expr::Load { from, .. } | Expr::PackedLoad { from, .. } => !matches!(
                from,
                radix_kir::ir::Place::Private { .. } | radix_kir::ir::Place::Shared { .. }
            ),
            _ => true,
        };
        head && expr.children().iter().all(|child| pure(child))
    }
    pure(cond)
}
