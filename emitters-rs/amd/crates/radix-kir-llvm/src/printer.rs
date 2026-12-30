//! The KIR printer for LLVM: [`radix_kir::Program`] to LLVM IR text for
//! NVPTX (`nvptx64-nvidia-cuda`, `sm_80`) and AMDGCN (`gfx942`).
//!
//! It prints the subset the row-statistics recipes need (design unit 3) and
//! refuses everything else by name ([`PrintError::NotImplemented`]); nothing
//! is approximated and no existing recipe emitter is consulted. The target
//! lowering (module preamble, kernel entry convention, work-item registers,
//! barrier, private memory) is [`GpuTarget`]'s.
//!
//! # The subset
//!
//! * **Types.** `f32`, `f64`, `i32`, `i64`, `u32`, `u64` and `bool` values;
//!   buffer elements of those numbers, the narrow integers `i8`, `i16`, `u8`
//!   and `u16`, `bool` (a byte) and `bf16`, which is storage only (a load
//!   widens it to `float` exactly, a store of a float narrows or widens to
//!   the element's type); scalar parameters of the value numbers and bool. Integer
//!   arithmetic keeps a 32-bit or 64-bit type when both operands share it and
//!   otherwise widens both to `i64` (see `numbers`), so a user lane kernel's
//!   exact integers keep every bit.
//! * **Statements.** `Let`, `Var`, `Assign` (a value assigns to a variable of
//!   its own type or a wider integer), `Store` (one element, to a buffer,
//!   shared array or program scratch, under the destination's policy: plain,
//!   wrapping, saturating, or trapping, whose out-of-range value is a fatal
//!   arithmetic fault in the fault record), `If`, `For` (an `i32` or `u32`
//!   counter), `Loop` and `Break`, `Return`, `Barrier`, `Fence` (not
//!   relaxed), an `Atomic` add on a 32-bit integer cell (`atomicrmw add`, at
//!   the stated order, no sync scope: the widest), and subgroup and workgroup
//!   `Fold`s (below).
//! * **Fragments.** NVPTX `mma.sync` tf32 `16x8x8` and AMDGCN MFMA `f32`
//!   `16x16x4` (`xf32` `16x16x8`); see `tile`.
//! * **Parameters** also include a `Range` window (two `u32` words, the
//!   inline bytes the runtime rewrites per partition, read only through
//!   `Extract`). A stage's range, slab origins, number scalars and
//!   `Param::Constants` slots fold into one aligned constants block, bound as
//!   a global pointer at the first of them and loaded entry by entry in the
//!   entry block. Program scratch is bound as global pointers after a stage's
//!   parameters.
//! * **Expressions.** Constants, locals, scalar and extent parameters,
//!   `ThreadId`, `GroupId`, `GroupSize`, `Unary`, `Arith` (integer `Div` and
//!   `Rem` on `u32` and `u64`, and on `i32` and `i64` as the exact floor
//!   quotient and remainder (an `i32` quotient is exact at 64 bits), kept
//!   defined, as zero, for a zero divisor because a lane kernel's lowering
//!   writes the fault ahead of the division; shifts are
//!   refused), `Fma`, `Compare`, `Select`, `Convert` (integer to integer
//!   with the plain, wrapping or saturating policy, a float to an integer with
//!   the saturating policy as `llvm.fptosi.sat`, every other conversion plain
//!   and nearest-even), `Math`, and one-element `Load` from a buffer or
//!   shared array.
//! * **Shared arrays** of literal length, as module `addrspace(3)` globals.
//! * **`Fault`** in a one-dimensional launch: a stage whose body has one binds
//!   the device fault record last (`ptr addrspace(1) %kir_fault`,
//!   [`BindingSource::FaultRecord`]); the lowest faulting lane wins the
//!   record's lane word (`lane + 1`) with a `cmpxchg` loop, writes the code and
//!   detail words, and the thread returns.
//!
//! # The kernel ABI
//!
//! One entry `kir_<name>` per stage, parameters in declaration order, **slot
//! = the binding's position: a stage's range, slab origins, number scalars
//! and `Param::Constants` slots are one constants block at the first of
//! them**. Every parameter is a global pointer (`ptr addrspace(1)`): a buffer
//! is its elements, an extent (`u32`) is one element read at index 0 in the
//! entry block, and a number scalar or constants entry is loaded at its block
//! offset. A record-typed scalar is one pointer to its packed bytes, and each
//! field the body reads (`FieldOf`) is loaded in the entry block at its byte
//! offset. This is how the CUDA and AMD dispatchers already bind scalars (by
//! buffer). On NVPTX the entries are marked by `!nvvm.annotations`; on AMDGCN
//! they are `amdgpu_kernel` definitions sharing one attribute group.
//!
//! # Numeric policy
//!
//! * **FMA is explicit.** `Fma` prints as `llvm.fma.f32` or `llvm.fma.f64`.
//! * **Contraction follows determinism.** A [`Determinism::Bounded`]
//!   program's `fmul`, `fadd` and `fsub` carry the `contract` flag, so the
//!   backend may fuse (a permitted deviation at every tier). A
//!   [`Determinism::Deterministic`] program's carry no flags, so only an
//!   explicit `Fma` fuses.
//! * **Division and square root** are plain `fdiv` and `llvm.sqrt.f32`,
//!   correctly rounded on both backends at the default tier; `relaxed` and
//!   `unsafe` add `afn arcp`.
//! * **`Math`**: `abs`, `floor`, `ceil`, `trunc` and `sqrt` are LLVM
//!   intrinsics. Every transcendental `radix-kir-math` has an expansion for
//!   (`f32`: `exp`, `exp2`, `log`, `log2`, `sin`, `cos`, `tanh`, `erf`, `pow`,
//!   `rsqrt`, `atan2`; `f64`: `exp`, `exp2`, `log`, `log2`, `rsqrt`, `sin`,
//!   `cos`) prints as one module helper of exactly rounded operations (see
//!   `expansion`), so no device library is linked for it, and `fmod` is an
//!   exact helper (see `fmod`). The remaining `f64` functions call NVIDIA
//!   libdevice (`__nv_*`) or `ROCm` ocml (`__ocml_*_f64`), declared and linked
//!   by the materializer.
//!
//! # Packed buffers
//!
//! A `Packed` buffer parameter is a global pointer to bytes, read only by
//! `PackedLoad` (single-byte loads joined little-endian), `IntDot` (the
//! target's native four-lane dot where it takes the operands' signedness,
//! exact lane products otherwise) and `FloatFromBits`; see the [`packed`]
//! module.
//!
//! # Dot
//!
//! `Dot` of two `W2` or `W4` loads of `f32` elements is the first product
//! then one fused multiply-add per further lane, in lane order. A load whose
//! `AlignFact` proves the vector's natural alignment is one vector load; with
//! element alignment each lane is its own load, because a vector access on
//! NVPTX and AMDGCN needs natural alignment. This is the one body the CUDA
//! and AMD GEMV share, replacing the one-thread-per-row CUDA body. A wide
//! `f32` or `i32` load bound with `Let` follows the same rule (its lanes read
//! with `Extract` of the variable); a wide load anywhere else is refused.
//!
//! # Folds
//!
//! The order is the fold's, never the launch's. Folds run over `f32` or
//! `f64`; an argument fold (`ArgMax`, `ArgMin`) runs over `f32` elements and
//! returns the winning domain index (`u32::MAX` when no element was seen). A `Subgroup`-scope fold runs on one hardware subgroup of the
//! target's subgroup width `S` (an NVIDIA warp of 32 lanes, an AMD wave of
//! 64): lane `l` holds partials `l + j * S`, register steps run down to `S`,
//! steps `S / 2` to 1 use `shfl.sync.down` (NVPTX) or `ds_bpermute` over the
//! `mbcnt` lane id (AMDGCN), and the subgroup reads lane 0 (`shfl.sync.idx`,
//! `readfirstlane`); an `f64` moves as two 32-bit words. Under a literal
//! one-dimensional workgroup of `G` lanes (`G` a power of two from `S` to
//! the partial count `P`), lane `l` holds partials `l + j * G` and folds
//! their elements ascending; tree steps of at least `G` run per lane, and every
//! step below `G` goes through a shared array with a barrier after it, so an
//! NVIDIA warp and an AMD wave64 compute the same defined order. `Max` and
//! `Min` carry each partial's element coordinate and combine under the
//! ordered law (`kir.outranks.*`), never `fmax`/`fmin`. A `Target`-order fold
//! on a subgroup scope is the same fold with one partial per lane: the
//! shuffle tree is the hardware order here.

use crate::target::{AmdgcnArch, Axis as GpuAxis, GpuTarget, WorkItem, WorkgroupSize};
use radix_kir::fold::{Fold, FoldOp, FoldOrder, FoldScope};
use radix_kir::ir::{
    ArithOp, Axis, CompareOp, Constant, MathFn, Place, Rounding, StorePolicy, UnaryOp, VarId,
};
use radix_kir::param::AlignFact;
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
mod expansion;
#[cfg(test)]
mod expansion_test;
mod expressions;
mod fmod;
mod folds;
mod intrinsics;
mod numbers;
mod packed;
mod statements;
mod tile;

const PRINTER: &str = "llvm";

/// The LLVM KIR printer for one target kind.
#[derive(Debug, Clone, Copy)]
pub struct LlvmPrinter {
    kind: TargetKind,
}

impl LlvmPrinter {
    /// The NVPTX printer.
    pub const fn nvptx() -> Self {
        Self {
            kind: TargetKind::Nvptx,
        }
    }

    /// The AMDGCN printer for `arch`.
    pub const fn amdgcn(arch: AmdgcnArch) -> Self {
        Self {
            kind: TargetKind::Amdgcn(arch),
        }
    }

    /// The AMDGCN `gfx942` printer.
    pub const fn amdgcn_gfx942() -> Self {
        Self::amdgcn(AmdgcnArch::Gfx942)
    }

    fn gpu(self) -> GpuTarget {
        match self.kind {
            TargetKind::Amdgcn(arch) => GpuTarget::Amdgcn(arch),
            _ => GpuTarget::Nvptx,
        }
    }

    /// Print zero or more independent KIR programs as one LLVM IR module,
    /// sharing the module preamble, declarations, helpers, kernel attribute
    /// group, and a single unique entry namespace. Launch metadata remains per
    /// program and is omitted.
    ///
    /// # Errors
    ///
    /// Returns [`PrintError`] if any program is refused by admission or
    /// printing, or if unlowered private memory remains in the assembled
    /// module.
    pub fn print_programs(
        &self,
        programs: &[&Program],
        target: &Target,
    ) -> Result<String, PrintError> {
        self.print_module(programs, target).map(|(text, _)| text)
    }

    fn print_module(
        &self,
        programs: &[&Program],
        target: &Target,
    ) -> Result<(String, Vec<PrintedStage>), PrintError> {
        let gpu = self.gpu();
        let mut module = Module::default();
        let mut stages = Vec::new();
        let mut entries = BTreeSet::new();
        let mut bodies = Vec::new();
        for program in programs {
            admit(program, target, self.kind(), PRINTER)?;
            radix_kir::printer::kernel_stages_only(program, PRINTER)?;
            for stage in &program.stages {
                let Some(kernel) = stage.kernel() else {
                    return Err(PrintError::not_implemented("kernel stage body", PRINTER));
                };
                let entry = unique_entry(stage.name(), &mut entries);
                let mut printer = KernelPrinter::new(
                    &program.scratch,
                    gpu,
                    target.subgroup_width,
                    program.tier,
                    program.determinism,
                    kernel,
                    &stage.launch,
                    &entry,
                    &mut module,
                )?;
                printer.lane_window = stage.lane_window().map(str::to_owned);
                let body = printer.print()?;
                stages.push(PrintedStage {
                    entry: entry.clone(),
                    launch: stage.launch.clone(),
                    bindings: printer.bindings,
                });
                bodies.push(body);
            }
        }
        let mut text = String::from("; Generated from KIR by the LLVM printer. Do not edit.\n");
        match gpu {
            GpuTarget::Nvptx => text.push_str(
                "target datalayout = \"e-i64:64-i128:128-v16:16-v32:32-n16:32:64\"\ntarget triple = \"nvptx64-nvidia-cuda\"\n",
            ),
            GpuTarget::Amdgcn(_) => {
                if let Some(preamble) = gpu.module_preamble() {
                    text.push_str(&preamble);
                }
            }
        }
        text.push('\n');
        for line in gpu.register_declarations() {
            text.push_str(&line);
            text.push('\n');
        }
        for declaration in &module.declarations {
            text.push_str(declaration);
            text.push('\n');
        }
        for global in &module.globals {
            text.push_str(global);
            text.push('\n');
        }
        for helper in &module.helpers {
            text.push('\n');
            text.push_str(&helper.text(gpu)?);
        }
        for body in &bodies {
            text.push('\n');
            text.push_str(body);
        }
        let kernels = stages
            .iter()
            .map(|s| Ok((s.entry.clone(), literal_workgroup(&s.launch)?)))
            .collect::<Result<Vec<_>, PrintError>>()?;
        if let Some(marking) = gpu.kernel_marking(&kernels) {
            text.push('\n');
            text.push_str(&marking);
        }
        if let Some(line) = gpu.unlowered_private_memory(&text) {
            return Err(internal(format!("private memory left unlowered: {line}")));
        }
        Ok((text, stages))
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

/// An internal consistency error, not a feature refusal.
fn internal(feature: impl Into<String>) -> PrintError {
    PrintError::internal(feature, PRINTER)
}

#[cfg(test)]
#[path = "printer_refusal_test.rs"]
mod refusal_tests;

/// The launch's workgroup shape as literal sizes, which the kernel's
/// occupancy metadata (NVPTX `maxntid`, AMDGPU flat work-group size) needs.
/// A workgroup sized by an extent expression is refused by name.
fn literal_workgroup(launch: &Launch) -> Result<WorkgroupSize, PrintError> {
    let axis = |size: &Size| match size {
        Size::Literal(n) => {
            // target: GPU workgroup extents are 32-bit
            u32::try_from(*n).map_err(|_| impossible("a workgroup axis wider than 2^32 - 1"))
        }
        _ => Err(not_yet("a workgroup sized by an extent expression")),
    };
    Ok(WorkgroupSize {
        x: axis(&launch.workgroup[0])?,
        y: axis(&launch.workgroup[1])?,
        z: axis(&launch.workgroup[2])?,
    })
}

impl Printer for LlvmPrinter {
    fn kind(&self) -> TargetKind {
        self.kind
    }

    fn print(&self, program: &Program, target: &Target) -> Result<Printed, PrintError> {
        let (text, stages) = self.print_module(&[program], target)?;
        Ok(Printed {
            artifact: Artifact::Text(text),
            stages,
            extent_map: program.extent_map.clone(),
            scratch: program.scratch.clone(),
        })
    }
}

/// Module-level text shared by the kernels of one program.
#[derive(Default)]
struct Module {
    declarations: BTreeSet<String>,
    globals: Vec<String>,
    helpers: BTreeSet<Helper>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Helper {
    /// The ordered law's comparison for a maximum, over values of a float
    /// type.
    OutranksMax(Ty),
    /// The ordered law's comparison for a minimum.
    OutranksMin(Ty),
    /// The four-lane integer dot product, per operand signedness and
    /// lowering.
    IntDot(bool, bool, packed::DotLowering),
    /// The `d64` carrier and its arithmetic (`decimal.ll`).
    Decimal,
    /// A transcendental's expansion from `radix-kir-math` on a float type (`expansion`).
    Math(radix_kir_math::Function, Ty),
    /// The exact `f64` remainder of a truncated division (`fmod`).
    Fmod,
}

impl Helper {
    /// The helper's symbol.
    fn symbol(self) -> String {
        match self {
            Self::OutranksMax(ty) => format!("@kir.outranks.max.{}", ty.name()),
            Self::OutranksMin(ty) => format!("@kir.outranks.min.{}", ty.name()),
            Self::IntDot(a, b, _) => Self::int_dot_symbol(a, b),
            Self::Decimal => "@kir.dec".to_owned(),
            Self::Math(function, ty) => expansion::symbol(function, ty),
            Self::Fmod => fmod::SYMBOL.to_owned(),
        }
    }

    /// `kir.outranks.{max,min}.<ty>(av, ai, bv, bi)`: whether `b` strictly
    /// outranks `a` under the ordered combine law. An index of `-1` is
    /// unseen.
    fn text(self, gpu: GpuTarget) -> Result<String, PrintError> {
        // An AMDGCN helper carries the kernels' attribute group, so inlining it keeps the
        // kernel's denormal mode.
        let attributes = match gpu {
            GpuTarget::Amdgcn(_) => " #0",
            GpuTarget::Nvptx => "",
        };
        let (ty, better, worse) = match self {
            Self::OutranksMax(ty) => (ty, "ogt", "olt"),
            Self::OutranksMin(ty) => (ty, "olt", "ogt"),
            Self::IntDot(a, b, lowering) => return Ok(Self::int_dot_text(a, b, lowering)),
            Self::Decimal => return Ok(decimal::HELPERS.to_owned()),
            Self::Math(function, ty) => {
                let prog = expansion::program(function, ty)
                    .ok_or_else(|| not_yet(format!("{} of {}", function.name(), ty.name())))?;
                return expansion::function_text(
                    &prog,
                    &expansion::symbol(function, ty),
                    attributes,
                );
            }
            Self::Fmod => return Ok(fmod::text(attributes)),
        };
        let (symbol, t) = (self.symbol(), ty.llvm());
        Ok(format!(
            "define internal i1 {symbol}({t} %av, i32 %ai, {t} %bv, i32 %bi) alwaysinline {{\n\
             entry:\n  \
             %a_unseen = icmp eq i32 %ai, -1\n  \
             %b_unseen = icmp eq i32 %bi, -1\n  \
             %a_nan = fcmp uno {t} %av, %av\n  \
             %b_nan = fcmp uno {t} %bv, %bv\n  \
             %a_num = select i1 %a_nan, i32 1, i32 2\n  \
             %b_num = select i1 %b_nan, i32 1, i32 2\n  \
             %ca = select i1 %a_unseen, i32 0, i32 %a_num\n  \
             %cb = select i1 %b_unseen, i32 0, i32 %b_num\n  \
             %differ = icmp ne i32 %ca, %cb\n  \
             %class_wins = icmp ugt i32 %cb, %ca\n  \
             %first = icmp ult i32 %bi, %ai\n  \
             %better = fcmp {better} {t} %bv, %av\n  \
             %worse = fcmp {worse} {t} %bv, %av\n  \
             %not_worse = xor i1 %worse, true\n  \
             %tie_first = and i1 %not_worse, %first\n  \
             %number_wins = or i1 %better, %tie_first\n  \
             %is_nan = icmp eq i32 %ca, 1\n  \
             %same = select i1 %is_nan, i1 %first, i1 %number_wins\n  \
             %is_unseen = icmp eq i32 %ca, 0\n  \
             %same_class = select i1 %is_unseen, i1 false, i1 %same\n  \
             %result = select i1 %differ, i1 %class_wins, i1 %same_class\n  \
             ret i1 %result\n\
             }}\n"
        ))
    }
}

/// An LLVM identifier from a KIR name: letters, digits and underscores only.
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

/// The value and storage types the printer handles. `F16` and `Bf16` are
/// storage only: a load widens them to `f32` exactly, and a store narrows a
/// float to them, so no `f16` or `bf16` value is ever computed on. The narrow
/// integers are cell types: arithmetic on one widens it to `i64` first (see
/// `numbers`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Ty {
    F32,
    F64,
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
    /// A `d64` expression value (`%kir.d`): only ever a local.
    Decimal,
}

impl Ty {
    fn of_scalar(ty: ScalarType) -> Result<Self, PrintError> {
        match ty {
            ScalarType::F32 => Ok(Self::F32),
            ScalarType::F64 => Ok(Self::F64),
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

    const fn llvm(self) -> &'static str {
        match self {
            Self::F32 => "float",
            Self::F64 => "double",
            Self::F16 => "half",
            Self::Bf16 => "bfloat",
            Self::I8 | Self::U8 => "i8",
            Self::I16 | Self::U16 => "i16",
            Self::I32 | Self::U32 => "i32",
            Self::I64 | Self::U64 => "i64",
            Self::Bool => "i1",
            Self::Decimal => "%kir.d",
        }
    }

    /// The type a memory cell of this type is laid out as: a bool cell is a
    /// byte, and every load and store of one moves an `i8`.
    const fn storage_llvm(self) -> &'static str {
        match self {
            Self::Bool => "i8",
            other => other.llvm(),
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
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

    /// The width in bits.
    const fn bits(self) -> u32 {
        match self {
            Self::F64 | Self::I64 | Self::U64 => 64,
            Self::F32 | Self::I32 | Self::U32 => 32,
            Self::F16 | Self::Bf16 | Self::I16 | Self::U16 => 16,
            Self::I8 | Self::U8 => 8,
            Self::Bool => 1,
            Self::Decimal => 128,
        }
    }

    /// The natural alignment of one element, in bytes.
    const fn align(self) -> u32 {
        match self {
            Self::F64 | Self::I64 | Self::U64 => 8,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F16 | Self::Bf16 | Self::I16 | Self::U16 => 2,
            Self::I8 | Self::U8 | Self::Bool => 1,
            Self::Decimal => 16,
        }
    }

    const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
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

    /// A signed integer type.
    const fn is_signed(self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32 | Self::I64)
    }

    const fn is_number(self) -> bool {
        !matches!(self, Self::Bool | Self::Decimal)
    }
}

/// Where a KIR local lives.
#[derive(Debug, Clone)]
enum Local {
    /// An immutable SSA value.
    Value(String, Ty),
    /// A private slot (`Var`, loop counters).
    Slot(String, Ty),
}

/// A float literal in LLVM's exact hexadecimal form (the `f64` bits of the
/// `f32` value).
fn float_literal(value: f32) -> String {
    double_literal(f64::from(value))
}

/// A `double` literal in LLVM's exact hexadecimal form.
fn double_literal(value: f64) -> String {
    format!("0x{:016X}", value.to_bits())
}

/// A literal of float type `ty` holding `value` (exact in that type).
fn typed_float_literal(value: f64, ty: Ty) -> String {
    match ty {
        Ty::F64 => double_literal(value),
        // An f32 literal is printed through its f64 bits; `value` is exact.
        #[allow(
            clippy::cast_possible_truncation,
            reason = "the caller passes an f32 value"
        )]
        _ => float_literal(value as f32),
    }
}

struct KernelPrinter<'a> {
    scratch_decls: &'a [radix_kir::Scratch],
    /// Scratch bound to this stage: KIR name to (LLVM pointer, element).
    scratch: BTreeMap<String, (String, Ty)>,
    gpu: GpuTarget,
    /// The target's subgroup width: an NVIDIA warp or an AMD wave.
    subgroup: u32,
    tier: KernelTier,
    determinism: Determinism,
    kernel: &'a Kernel,
    launch: &'a Launch,
    entry: &'a str,
    /// The interval facts of the body, shared with the other printers.
    facts: Facts,
    module: &'a mut Module,
    /// Whether the stage binds the device fault record.
    fault_record: bool,
    /// KIR buffer name to (LLVM pointer, element type).
    buffers: BTreeMap<String, (String, Ty)>,
    /// Packed buffer parameters: KIR name to LLVM pointer.
    packed: BTreeMap<String, String>,
    extents: BTreeMap<(String, u8), String>,
    scalars: BTreeMap<String, (String, Ty)>,
    /// The entry-block loads of the record fields the body reads, by
    /// `(parameter, field)`.
    fields: BTreeMap<(String, String), (String, Ty)>,
    /// The entry-block lane loads of vector record fields the body reads,
    /// by `(parameter, field)`.
    vector_fields: BTreeMap<(String, String), Vec<(String, Ty)>>,
    /// `Range` parameters: KIR name to the loaded `<2 x i32>` value.
    ranges: BTreeMap<String, String>,
    slab_origins: BTreeMap<String, String>,
    /// The `Range` parameter of a stage that splits its lanes: a fault's lane
    /// is the window's `first` plus the grid position.
    lane_window: Option<String>,
    /// KIR shared array name to (LLVM global, element type, length).
    shared: BTreeMap<String, (String, Ty, u64)>,
    locals: BTreeMap<VarId, Local>,
    /// The lanes and element type of each variable bound to a wide load.
    wide_vars: BTreeMap<VarId, (Vec<String>, Ty)>,
    params: Vec<String>,
    bindings: Vec<Binding>,
    /// Entry-block loads of extents and scalars.
    prologue: Vec<String>,
    allocas: Vec<String>,
    body: String,
    next: u32,
    /// The shared arrays workgroup folds combine through, by value type:
    /// (values, indices, lanes).
    fold_arrays: BTreeMap<Ty, (String, String, u32)>,
    /// The fragments defined so far (see `tile`).
    frags: BTreeMap<radix_kir::FragId, tile::Fragment>,
    /// The exit label of each enclosing loop, innermost last: where a
    /// `Break` goes.
    loop_exits: Vec<String>,
    /// The addresses of the exact signed 64-bit `+`, `-` or `*` expressions
    /// typing flags as able to leave the word: the sites whose overflow check
    /// faults through the stage's fault record.
    signed_sites: BTreeSet<usize>,
}

impl<'a> KernelPrinter<'a> {
    #[allow(
        clippy::too_many_arguments,
        reason = "one kernel's printing context: target, subgroup, numerics, kernel, launch, entry, module, scratch"
    )]
    fn new(
        scratch_decls: &'a [radix_kir::Scratch],
        gpu: GpuTarget,
        subgroup: u32,
        tier: KernelTier,
        determinism: Determinism,
        kernel: &'a Kernel,
        launch: &'a Launch,
        entry: &'a str,
        module: &'a mut Module,
    ) -> Result<Self, PrintError> {
        let fault_record = kernel.faults_with_scratch(scratch_decls);
        let mut printer = Self {
            scratch_decls,
            fault_record,
            signed_sites: kernel
                .signed_word_sites(scratch_decls)
                .into_keys()
                .collect(),
            scratch: BTreeMap::new(),
            gpu,
            subgroup,
            tier,
            determinism,
            kernel,
            launch,
            entry,
            facts: Facts::analyze_kernel(kernel, Some(launch)),
            module,
            buffers: BTreeMap::new(),
            packed: BTreeMap::new(),
            extents: BTreeMap::new(),
            scalars: BTreeMap::new(),
            fields: BTreeMap::new(),
            vector_fields: BTreeMap::new(),
            ranges: BTreeMap::new(),
            slab_origins: BTreeMap::new(),
            lane_window: None,
            shared: BTreeMap::new(),
            locals: BTreeMap::new(),
            wide_vars: BTreeMap::new(),
            params: Vec::new(),
            bindings: Vec::new(),
            prologue: Vec::new(),
            allocas: Vec::new(),
            body: String::new(),
            next: 0,
            fold_arrays: BTreeMap::new(),
            frags: BTreeMap::new(),
            loop_exits: Vec::new(),
        };
        printer.parameters()?;
        Ok(printer)
    }

    fn fresh(&mut self, stem: &str) -> String {
        self.next += 1;
        format!("%{stem}.{}", self.next)
    }

    fn label(&mut self, stem: &str) -> String {
        self.next += 1;
        format!("{stem}.{}", self.next)
    }

    fn line(&mut self, text: &str) {
        for line in text.split('\n') {
            let line = line.trim_start();
            self.body.push_str("  ");
            self.body.push_str(line);
            self.body.push('\n');
        }
    }

    fn start_block(&mut self, label: &str) {
        self.body.push_str(label);
        self.body.push_str(":\n");
    }

    fn parameters(&mut self) -> Result<(), PrintError> {
        let mut names = BTreeSet::new();
        // Range, slab-origin, scalar, extent and `Param::Constants`
        // parameters fold into one aligned constants block, bound as a global
        // pointer at the first of them.
        let folded = |param: &Param| {
            matches!(
                param,
                Param::Range { .. }
                    | Param::SlabOrigin { .. }
                    | Param::Constants { .. }
                    | Param::Extent { .. }
                    | Param::Scalar {
                        ty: Type::Scalar(_),
                        ..
                    }
            )
        };
        let block_name = self
            .kernel
            .params
            .iter()
            .find_map(|param| match param {
                Param::Constants { name, .. } => Some(name.as_str()),
                _ => None,
            })
            .unwrap_or("stage");
        let block_params: Vec<Param> = self
            .kernel
            .params
            .iter()
            .filter(|param| folded(param))
            .cloned()
            .collect();
        let block = radix_kir::ConstantsBlock::layout(block_name, &block_params)
            .map_err(|error| not_yet(error.to_string()))?;
        let mut block_bound = false;
        for param in &self.kernel.params {
            let slot_index = u32::try_from(self.bindings.len())
                // target: parameter slots are 32-bit
                .map_err(|_| impossible("more than 2^32 parameters"))?;
            if folded(param) {
                if block_bound {
                    continue;
                }
                block_bound = true;
                let llvm = format!("%k_{}", identifier(&block.name));
                if !names.insert(llvm.clone()) {
                    return Err(not_yet(
                        "parameter names that collide once made LLVM identifiers",
                    ));
                }
                for (index, entry) in block.entries.iter().enumerate() {
                    let at = format!("{llvm}.{index}");
                    let value = format!("{at}.v");
                    self.prologue.push(format!(
                        "{at} = getelementptr inbounds i8, ptr addrspace(1) {llvm}, i64 {}",
                        entry.offset
                    ));
                    match &entry.value {
                        radix_kir::ConstantValue::Scalar { name, ty } => {
                            let ty = Ty::of_type(&Type::Scalar(*ty))?.value()?;
                            if ty == Ty::Bool {
                                self.prologue.push(format!(
                                    "{value}.byte = load i8, ptr addrspace(1) {at}, align 1"
                                ));
                                self.prologue
                                    .push(format!("{value} = icmp ne i8 {value}.byte, 0"));
                            } else {
                                self.prologue.push(format!(
                                    "{value} = load {}, ptr addrspace(1) {at}, align {}",
                                    ty.llvm(),
                                    ty.align()
                                ));
                            }
                            self.scalars.insert(name.clone(), (value, ty));
                        }
                        radix_kir::ConstantValue::Window(window) => {
                            self.prologue.push(format!(
                                "{value} = load <2 x i32>, ptr addrspace(1) {at}, align 8"
                            ));
                            self.ranges.insert(window.clone(), value);
                        }
                        radix_kir::ConstantValue::SlabOrigin { buffer } => {
                            self.prologue.push(format!(
                                "{value} = load <2 x i64>, ptr addrspace(1) {at}, align 8"
                            ));
                            self.slab_origins.insert(buffer.clone(), value);
                        }
                        radix_kir::ConstantValue::Extent { buffer, axis } => {
                            self.prologue.push(format!(
                                "{value} = load i32, ptr addrspace(1) {at}, align 4"
                            ));
                            self.extents.insert((buffer.clone(), *axis), value);
                        }
                    }
                }
                self.params.push(format!("ptr addrspace(1) noundef {llvm}"));
                self.bindings.push(Binding {
                    slot: slot_index,
                    source: BindingSource::Constants(block.clone()),
                });
                continue;
            }
            let name = match param {
                Param::Buffer {
                    name,
                    elem: ElemType::Packed(_),
                    access,
                    ..
                } => {
                    if *access != radix_kir::Access::Read {
                        return Err(not_yet("a packed buffer that is not read-only"));
                    }
                    let llvm = format!("%b_{}", identifier(name));
                    self.packed.insert(name.clone(), llvm.clone());
                    llvm
                }
                Param::Buffer {
                    name,
                    elem: ElemType::Value(ty),
                    ..
                } => {
                    let ty = Ty::of_type(ty)?;
                    let llvm = format!("%b_{}", identifier(name));
                    self.buffers.insert(name.clone(), (llvm.clone(), ty));
                    llvm
                }
                Param::Scalar {
                    name,
                    ty: Type::Record(record),
                } => {
                    let llvm = format!("%s_{}", identifier(name));
                    for (param, field) in self.kernel.record_fields_read() {
                        if &param != name {
                            continue;
                        }
                        let layout =
                            record
                                .fields
                                .iter()
                                .find(|f| f.name == field)
                                .ok_or_else(|| {
                                    internal(format!("record `{name}` has no field `{field}`"))
                                })?;
                        match &layout.ty {
                            Type::Vector { elem, width } => {
                                let ty = Ty::of_type(&Type::Scalar(*elem))?.value()?;
                                if !ty.is_number() {
                                    return Err(not_yet("bool vector record fields"));
                                }
                                let mut lanes = Vec::with_capacity(width.lanes() as usize);
                                for lane in 0..width.lanes() {
                                    let offset = layout.offset + lane * elem.size_bytes();
                                    let at = format!("{llvm}.{}.at.{lane}", identifier(&field));
                                    let value = format!("{llvm}.{}.v.{lane}", identifier(&field));
                                    self.prologue.push(format!(
                                        "{at} = getelementptr inbounds i8, ptr addrspace(1) {llvm}, i64 {offset}"
                                    ));
                                    self.prologue.push(format!(
                                        "{value} = load {}, ptr addrspace(1) {at}, align {}",
                                        ty.llvm(),
                                        ty.align()
                                    ));
                                    lanes.push((value, ty));
                                }
                                self.vector_fields.insert((param, field), lanes);
                            }
                            other => {
                                let ty = Ty::of_type(other)?.value()?;
                                if !ty.is_number() {
                                    return Err(not_yet("bool record fields"));
                                }
                                let at = format!("{llvm}.{}.at", identifier(&field));
                                let value = format!("{llvm}.{}.v", identifier(&field));
                                self.prologue.push(format!(
                                    "{at} = getelementptr inbounds i8, ptr addrspace(1) {llvm}, i64 {}",
                                    layout.offset
                                ));
                                self.prologue.push(format!(
                                    "{value} = load {}, ptr addrspace(1) {at}, align {}",
                                    ty.llvm(),
                                    ty.align()
                                ));
                                self.fields.insert((param, field), (value, ty));
                            }
                        }
                    }
                    llvm
                }
                Param::Scalar { name, ty } => {
                    let ty = Ty::of_type(ty)?.value()?;
                    if !ty.is_number() {
                        return Err(not_yet("bool scalar parameters"));
                    }
                    let llvm = format!("%s_{}", identifier(name));
                    let value = format!("{llvm}.v");
                    self.prologue.push(format!(
                        "{value} = load {}, ptr addrspace(1) {llvm}, align {}",
                        ty.llvm(),
                        ty.align()
                    ));
                    self.scalars.insert(name.clone(), (value, ty));
                    llvm
                }
                Param::Range { .. }
                | Param::SlabOrigin { .. }
                | Param::Constants { .. }
                | Param::Extent { .. } => {
                    return Err(internal(
                        "a folded parameter was not bound in the constants block",
                    ));
                }
            };
            if !names.insert(name.clone()) {
                return Err(not_yet(
                    "parameter names that collide once made LLVM identifiers",
                ));
            }
            self.params.push(format!("ptr addrspace(1) noundef {name}"));
            self.bindings.push(Binding {
                slot: slot_index,
                source: BindingSource::Param(BoundParam::of(param).ok_or_else(|| {
                    internal("a folded parameter was not bound in the constants block")
                })?),
            });
        }
        // The program scratch this stage touches, bound after its parameters.
        for name in self.kernel.scratch_names() {
            let declaration = self
                .scratch_decls
                .iter()
                .find(|s| s.name == name)
                .ok_or_else(|| internal(format!("scratch `{name}` is not declared")))?;
            let ty = Ty::of_type(&declaration.elem)?;
            // A bool element is a byte, as in a buffer or a shared array.
            if !ty.is_number() && ty != Ty::Bool {
                return Err(not_yet("a decimal scratch element"));
            }
            let slot_index = u32::try_from(self.bindings.len())
                // target: parameter slots are 32-bit
                .map_err(|_| impossible("more than 2^32 parameters"))?;
            let llvm = format!("%x_{}", identifier(&name));
            if !names.insert(llvm.clone()) {
                return Err(not_yet(
                    "scratch names that collide once made LLVM identifiers",
                ));
            }
            self.params.push(format!("ptr addrspace(1) noundef {llvm}"));
            self.bindings.push(Binding {
                slot: slot_index,
                source: BindingSource::Scratch(name.clone()),
            });
            self.scratch.insert(name, (llvm, ty));
        }
        if self.fault_record {
            let slot_index = u32::try_from(self.bindings.len())
                // target: parameter slots are 32-bit
                .map_err(|_| impossible("more than 2^32 parameters"))?;
            self.params
                .push("ptr addrspace(1) noundef %kir_fault".to_owned());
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
            let global = format!("@sh.{}.{}", self.entry, identifier(&array.name));
            self.module.globals.push(format!(
                // Aligned to the widest vector access (`AlignFact::Bytes` of a
                // wide load): a claim about an index is only true if the base is
                // aligned.
                "{global} = internal addrspace(3) global [{len} x {}] poison, align {}",
                ty.storage_llvm(),
                ty.align().max(16)
            ));
            self.shared.insert(array.name.clone(), (global, ty, len));
        }
        if !self.kernel.private.is_empty() {
            return Err(not_yet("private arrays"));
        }
        Ok(())
    }

    fn print(&mut self) -> Result<String, PrintError> {
        let kernel = self.kernel;
        for stmt in &kernel.body {
            self.stmt(stmt)?;
        }
        self.line("ret void");
        let mut text = self.gpu.kernel_define(
            self.entry,
            &self.params.join(", "),
            literal_workgroup(self.launch)?,
        );
        text.push('\n');
        text.push_str("entry:\n");
        for line in self.allocas.iter().chain(&self.prologue) {
            text.push_str("  ");
            text.push_str(line);
            text.push('\n');
        }
        text.push_str("  br label %body\nbody:\n");
        text.push_str(&self.body);
        text.push_str("}\n");
        Ok(self.gpu.lower_private_memory(&text))
    }

    fn slot(&mut self, ty: Ty) -> String {
        let slot = self.fresh("slot");
        self.allocas.push(format!(
            "{slot} = alloca {}, align {}",
            ty.llvm(),
            ty.align()
        ));
        slot
    }

    fn fp_flags(&self, contractible: bool) -> &'static str {
        match (self.tier, self.determinism, contractible) {
            (KernelTier::Relaxed | KernelTier::Unsafe, Determinism::Bounded, true) => {
                "contract afn arcp "
            }
            (KernelTier::Relaxed | KernelTier::Unsafe, _, _) => "afn arcp ",
            (KernelTier::Default, Determinism::Bounded, true) => "contract ",
            _ => "",
        }
    }
}
