//! The capability report: the named operations a program needs, and what a
//! target lacks.
//!
//! There is no `Intrinsic` or `TargetOp` node in KIR; builders emit only named
//! operations, and target specifics live in a printer as the lowering of a
//! name. A printer that cannot lower a name refuses the program by name. This
//! module computes that refusal list ahead of printing, so "CUDA lacks this
//! body" is a printed list and never a silent fallback.
//!
//! [`required`] walks a program and lists its [`Requirement`]s. [`report`]
//! checks them against a [`Target`]'s `features` data (and, for matrix
//! fragments, its fragment table at the program's tier). The report renders as
//! text, for example `needs: subgroup-fold (max)`.
//!
//! Entry test for a new named operation whose numerics are target-defined
//! (as for `Dot`): it has documented numeric semantics, an oracle reference or
//! stated tolerance, and validator support by name, meaning a [`Feature`]
//! here.

use crate::fold::FoldScope;
use crate::fragment::{FragShape, FragmentSpec};
use crate::ir::{
    ArithOp, Block, Constant, DecimalOp, Expr, MathFn, Place, Scope, Stmt, StorePolicyKind,
    UnaryOp, VarId,
};
use crate::param::Param;
use crate::program::{Kernel, Program, Scratch, Stage};
use crate::range::{Facts, Interval};
use crate::target::{Target, TargetId};
use crate::types::{AccessWidth, ElemType, ScalarType, Type, VectorWidth};
use crate::walk::{for_each_expr_in_block, for_each_stmt};
use radix_syntax::KernelTier;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

/// A named operation or type family a target's printer may or may not lower.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Feature {
    /// Workgroup memory.
    SharedMemory,
    WorkgroupBarrier,
    /// A fold realized across the lanes of a subgroup.
    SubgroupFold,
    SubgroupBroadcast,
    SubgroupShuffle,
    AtomicWorkgroup,
    AtomicDevice,
    /// Matrix fragments (`FragFill`, `FragLoad`, `FragStore`, `TileMma`); also needs a
    /// fragment-table entry for the element type and tier.
    TileMma,
    /// Whole-tile hardware matrix multiply (`Stmt::Matmul2d`, e.g. Metal 4
    /// `mpp::tensor_ops::matmul2d`).
    Matmul2d,
    Dot,
    /// The exact four-byte-lane integer dot product ([`crate::ir::Expr::IntDot`]).
    IntDot,
    /// A 16-bit float widened from a word's bits ([`crate::ir::Expr::FloatFromBits`]).
    FloatFromBits,
    /// An `f32` narrowed to a 16-bit float's bits in a word ([`crate::ir::Expr::FloatToBits`]).
    FloatToBits,
    MulHi,
    Decimal128,
    /// Packed sub-byte buffers and their reads ([`crate::ir::Expr::PackedLoad`]).
    Packed,
    Float64,
    /// 64-bit integer types (`i64`, `u64`, `b64`).
    Int64,
    /// The printer currently has only an `i64` intermediate carrier for
    /// unproven exact integer arithmetic.
    WideIntegerCarrier,
    /// The printer has an unsigned 64-bit intermediate carrier for an exact
    /// `u32` product, whose value can pass `i64::MAX`.
    WideUnsignedCarrier,
    Scan,
}

impl Feature {
    pub const fn name(self) -> &'static str {
        match self {
            Self::SharedMemory => "shared-memory",
            Self::WorkgroupBarrier => "workgroup-barrier",
            Self::SubgroupFold => "subgroup-fold",
            Self::SubgroupBroadcast => "subgroup-broadcast",
            Self::SubgroupShuffle => "subgroup-shuffle",
            Self::AtomicWorkgroup => "atomic-workgroup",
            Self::AtomicDevice => "atomic-device",
            Self::TileMma => "tile-mma",
            Self::Matmul2d => "matmul2d",
            Self::Dot => "dot",
            Self::IntDot => "int-dot",
            Self::FloatFromBits => "float-from-bits",
            Self::FloatToBits => "float-to-bits",
            Self::MulHi => "mul-hi",
            Self::Decimal128 => "decimal128",
            Self::Packed => "packed",
            Self::Float64 => "float64",
            Self::Int64 => "int64",
            Self::WideIntegerCarrier => "wide-integer-carrier",
            Self::WideUnsignedCarrier => "wide-unsigned-carrier",
            Self::Scan => "scan",
        }
    }
}

/// One needed feature, with the first context that needs it.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Requirement {
    pub feature: Feature,
    /// What asks for it (an operation name, an element type), for the report.
    pub detail: Option<String>,
    /// For `TileMma`: the element type and shape asked for.
    pub tile: Option<(ScalarType, FragShape)>,
}

impl Requirement {
    fn new(feature: Feature, detail: Option<&str>) -> Self {
        Self {
            feature,
            detail: detail.map(str::to_owned),
            tile: None,
        }
    }

    /// `name` or `name (detail)`.
    pub fn render(&self) -> String {
        match &self.detail {
            Some(detail) => format!("{} ({detail})", self.feature.name()),
            None => self.feature.name().to_owned(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapabilityReport {
    pub target: TargetId,
    /// Everything the program needs.
    pub needs: Vec<Requirement>,
    /// What the target lacks.
    pub missing: Vec<Requirement>,
}

impl CapabilityReport {
    pub fn is_supported(&self) -> bool {
        self.missing.is_empty()
    }

    /// A text rendering: one `needs:` line, then one `missing on <target>:` line
    /// when the target lacks any.
    pub fn render(&self) -> String {
        let join = |list: &[Requirement]| {
            list.iter()
                .map(Requirement::render)
                .collect::<Vec<_>>()
                .join(", ")
        };
        let mut out = format!(
            "needs: {}\n",
            if self.needs.is_empty() {
                "nothing named".to_owned()
            } else {
                join(&self.needs)
            }
        );
        if self.missing.is_empty() {
            let _ = writeln!(out, "supported on {}", self.target);
        } else {
            let _ = writeln!(out, "missing on {}: {}", self.target, join(&self.missing));
        }
        out
    }
}

fn note_type(ty: &Type, out: &mut BTreeSet<Requirement>) {
    match ty {
        Type::Decimal128 => {
            out.insert(Requirement::new(Feature::Decimal128, None));
        }
        Type::Scalar(ScalarType::F64)
        | Type::Vector {
            elem: ScalarType::F64,
            ..
        } => {
            out.insert(Requirement::new(Feature::Float64, None));
        }
        Type::Record(record) => {
            for field in &record.fields {
                note_type(&field.ty, out);
            }
        }
        Type::Scalar(_) | Type::Vector { .. } => {}
    }
}

fn note_scalar(ty: ScalarType, out: &mut BTreeSet<Requirement>) {
    note_type(&Type::Scalar(ty), out);
}

fn note_int64_scalar(ty: ScalarType, out: &mut BTreeSet<Requirement>) {
    if matches!(ty, ScalarType::I64 | ScalarType::U64 | ScalarType::B64) {
        out.insert(Requirement::new(Feature::Int64, None));
    }
}

fn note_int64_type(ty: &Type, out: &mut BTreeSet<Requirement>) {
    match ty {
        Type::Scalar(scalar) => note_int64_scalar(*scalar, out),
        Type::Vector { elem, .. } => note_int64_scalar(*elem, out),
        Type::Record(record) => {
            for field in &record.fields {
                note_int64_type(&field.ty, out);
            }
        }
        Type::Decimal128 => {}
    }
}

fn note_storage_type(ty: &Type, out: &mut BTreeSet<Requirement>) {
    note_type(ty, out);
    note_int64_type(ty, out);
}

/// The features a program needs, sorted and de-duplicated.
pub fn required(program: &Program) -> Vec<Requirement> {
    let mut out = BTreeSet::new();
    for scratch in &program.scratch {
        note_storage_type(&scratch.elem, &mut out);
    }
    for stage in &program.stages {
        let Some(kernel) = stage.kernel() else {
            // A routine stage needs no printer feature: the provider serves it.
            continue;
        };
        for param in &kernel.params {
            match param {
                Param::Buffer {
                    elem: ElemType::Packed(_),
                    ..
                } => {
                    out.insert(Requirement::new(Feature::Packed, None));
                }
                Param::Buffer {
                    elem: ElemType::Value(ty),
                    ..
                }
                | Param::Scalar { ty, .. } => note_storage_type(ty, &mut out),
                Param::Extent { .. }
                | Param::Range { .. }
                | Param::SlabOrigin { .. }
                | Param::Constants { .. } => {}
            }
        }
        if !kernel.shared.is_empty() {
            out.insert(Requirement::new(Feature::SharedMemory, None));
        }
        for array in &kernel.shared {
            note_storage_type(&array.elem, &mut out);
        }
        for array in &kernel.private {
            note_storage_type(&array.elem, &mut out);
        }
        for site in crate::carrier::wide_carrier_sites(stage, &program.scratch) {
            let feature = if site == "u32 mul" {
                Feature::WideUnsignedCarrier
            } else {
                Feature::WideIntegerCarrier
            };
            out.insert(Requirement::new(feature, Some(site)));
        }
        for_each_stmt(&kernel.body, &mut |stmt| {
            note_stmt(stmt, program.tier, &mut out);
        });
        for_each_expr_in_block(&kernel.body, &mut |expr| note_expr(expr, &mut out));
        if !out.contains(&Requirement::new(Feature::Int64, None))
            && stage_needs_int64(stage, &program.scratch)
        {
            out.insert(Requirement::new(Feature::Int64, None));
        }
    }
    out.into_iter().collect()
}

fn note_stmt(stmt: &Stmt, tier: KernelTier, out: &mut BTreeSet<Requirement>) {
    match stmt {
        Stmt::Var { ty, .. } => {
            note_type(ty, out);
            // Scalar `i64`/`u64` locals are checked with `Facts` and use
            // analysis in `stage_needs_int64`; flag raw 64-bit bits and
            // composite 64-bit integer locals unconditionally here.
            if !matches!(ty, Type::Scalar(ScalarType::I64 | ScalarType::U64)) {
                note_int64_type(ty, out);
            }
        }
        Stmt::Barrier => {
            out.insert(Requirement::new(Feature::WorkgroupBarrier, None));
        }
        Stmt::Atomic { op, scope, .. } => {
            let feature = match scope {
                Scope::Workgroup => Feature::AtomicWorkgroup,
                Scope::Device => Feature::AtomicDevice,
            };
            out.insert(Requirement::new(feature, Some(op.name())));
        }
        Stmt::Fence { scope, .. } => {
            let feature = match scope {
                Scope::Workgroup => Feature::AtomicWorkgroup,
                Scope::Device => Feature::AtomicDevice,
            };
            out.insert(Requirement::new(feature, Some("fence")));
        }
        Stmt::Fold(fold) => {
            note_scalar(fold.ty, out);
            note_int64_scalar(fold.ty, out);
            match fold.scope {
                FoldScope::Serial | FoldScope::Grid => {}
                FoldScope::Subgroup => {
                    out.insert(Requirement::new(
                        Feature::SubgroupFold,
                        Some(fold.op.name()),
                    ));
                }
                FoldScope::Workgroup => {
                    out.insert(Requirement::new(
                        Feature::WorkgroupBarrier,
                        Some("workgroup fold"),
                    ));
                    out.insert(Requirement::new(
                        Feature::SharedMemory,
                        Some("workgroup fold"),
                    ));
                }
            }
        }
        Stmt::Scan(_) => {
            out.insert(Requirement::new(Feature::Scan, None));
        }
        Stmt::FragFill { spec, .. } | Stmt::FragLoad { spec, .. } | Stmt::TileMma { spec, .. } => {
            out.insert(tile_requirement(*spec, tier));
        }
        Stmt::Matmul2d { .. } => {
            out.insert(Requirement::new(Feature::Matmul2d, None));
        }
        _ => {}
    }
}

fn tile_requirement(spec: FragmentSpec, tier: KernelTier) -> Requirement {
    Requirement {
        feature: Feature::TileMma,
        detail: Some(format!(
            "{} {}x{}x{} at {}",
            spec.elem,
            spec.shape.m,
            spec.shape.n,
            spec.shape.k,
            match tier {
                KernelTier::Default => "default",
                KernelTier::Relaxed => "relaxed",
                KernelTier::Unsafe => "unsafe",
            }
        )),
        tile: Some((spec.elem, spec.shape)),
    }
}

fn note_expr(expr: &Expr, out: &mut BTreeSet<Requirement>) {
    match expr {
        Expr::Dot { .. } => {
            out.insert(Requirement::new(Feature::Dot, None));
        }
        Expr::IntDot { .. } => {
            out.insert(Requirement::new(Feature::IntDot, None));
        }
        Expr::FloatFromBits { .. } => {
            out.insert(Requirement::new(Feature::FloatFromBits, None));
        }
        Expr::FloatToBits { .. } => {
            out.insert(Requirement::new(Feature::FloatToBits, None));
        }
        Expr::PackedLoad { .. } => {
            out.insert(Requirement::new(Feature::Packed, Some("packed load")));
        }
        Expr::MulHi(..) => {
            out.insert(Requirement::new(Feature::MulHi, None));
        }
        // A legal-only node names a carrier the target must hold.
        Expr::Word { carrier, .. } | Expr::Overflows { carrier, .. } => {
            note_scalar(*carrier, out);
            note_int64_scalar(*carrier, out);
        }
        Expr::Decimal { .. } => {
            out.insert(Requirement::new(Feature::Decimal128, None));
        }
        Expr::SubgroupBroadcast { .. } => {
            out.insert(Requirement::new(Feature::SubgroupBroadcast, None));
        }
        Expr::SubgroupShuffle { .. } => {
            out.insert(Requirement::new(Feature::SubgroupShuffle, None));
        }
        Expr::WorkgroupBroadcast { .. } => {}
        Expr::Convert { to, policy, .. } => {
            note_scalar(*to, out);
            // Explicit 64-bit trapping/saturating conversions and `b64` always
            // require native 64-bit integer support; plain/wrapping `i64`/`u64`
            // conversions are checked by `stage_needs_int64`.
            if *to == ScalarType::B64
                || matches!(
                    policy.kind(),
                    StorePolicyKind::Trapping | StorePolicyKind::Saturating
                )
            {
                note_int64_scalar(*to, out);
            }
        }
        Expr::Bitcast { to, .. } => {
            note_scalar(*to, out);
            note_int64_scalar(*to, out);
        }
        Expr::Const(crate::ir::Constant::Float { ty, .. }) => note_scalar(*ty, out),
        Expr::Const(crate::ir::Constant::Int { ty, value }) => {
            note_scalar(*ty, out);
            if *ty == ScalarType::B64
                || (*ty == ScalarType::U64 && *value < 0)
                || *value < i128::from(i32::MIN)
                || *value > i128::from(u32::MAX)
            {
                note_int64_scalar(*ty, out);
            }
        }
        _ => {}
    }
}

fn is_int64_scalar(ty: ScalarType) -> bool {
    matches!(ty, ScalarType::I64 | ScalarType::U64)
}

fn is_narrow_int_scalar(ty: ScalarType) -> bool {
    matches!(
        ty,
        ScalarType::I8
            | ScalarType::I16
            | ScalarType::I32
            | ScalarType::U8
            | ScalarType::U16
            | ScalarType::U32
    )
}

fn is_narrow_int_type(ty: &Type) -> bool {
    matches!(ty, Type::Scalar(s) if is_narrow_int_scalar(*s))
}

/// Whether `interval` is proven to stay within a 32-bit integer domain:
/// `i32::MIN..=i32::MAX` or `0..=u32::MAX` for `I64` (since KIR's `I64`
/// carrier holds both signed and unsigned `<= 32`-bit narrow integers), and
/// `0..=u32::MAX` for `U64`.
fn fits_32_bit(scalar: ScalarType, interval: Interval) -> bool {
    let (Some(lo), Some(hi)) = interval else {
        return false;
    };
    match scalar {
        ScalarType::I64 => {
            (lo >= i128::from(i32::MIN) && hi <= i128::from(i32::MAX))
                || (lo >= 0 && hi <= i128::from(u32::MAX))
        }
        ScalarType::U64 => lo >= 0 && hi <= i128::from(u32::MAX),
        _ => true,
    }
}

fn body_mentions_int64(block: &Block) -> bool {
    let mut found = false;
    for_each_stmt(block, &mut |stmt| {
        if let Stmt::Var {
            ty: Type::Scalar(s),
            ..
        } = stmt
            && is_int64_scalar(*s)
        {
            found = true;
        }
    });
    if found {
        return true;
    }
    for_each_expr_in_block(block, &mut |expr| match expr {
        Expr::Convert { to, .. } | Expr::Const(Constant::Int { ty: to, .. })
            if is_int64_scalar(*to) =>
        {
            found = true;
        }
        Expr::SlabOriginOf(_) => {
            found = true;
        }
        _ => {}
    });
    found
}

fn store_type_for(kernel: &Kernel, scratch: &[Scratch], place: &Place) -> Option<Type> {
    match place {
        Place::Buffer { param, .. } => kernel.params.iter().find_map(|p| match p {
            Param::Buffer {
                name,
                elem: ElemType::Value(ty),
                ..
            } if name == param => Some(ty.clone()),
            _ => None,
        }),
        Place::Shared { array, .. } => kernel
            .shared
            .iter()
            .find(|a| a.name == *array)
            .map(|a| a.elem.clone()),
        Place::Private { array, .. } => kernel
            .private
            .iter()
            .find(|a| a.name == *array)
            .map(|a| a.elem.clone()),
        Place::Scratch { name, .. } => scratch
            .iter()
            .find(|a| a.name == *name)
            .map(|a| a.elem.clone()),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Int64VarUse {
    /// Direct `Expr::Var` RHS of `Let { var: consumer, value: Expr::Var(self) }`.
    LetAlias(VarId),
    /// Immediate operand of a narrow `Convert` or narrow `Store`.
    NarrowLanding,
    /// Any other use.
    Other,
}

#[derive(Default)]
struct DefCounts {
    total: BTreeMap<VarId, usize>,
    lets: BTreeMap<VarId, usize>,
    assigns: BTreeMap<VarId, usize>,
}

fn count_var_defs(block: &Block, counts: &mut DefCounts) {
    for stmt in block {
        match stmt {
            Stmt::Let { var, .. } => {
                *counts.total.entry(*var).or_default() += 1;
                *counts.lets.entry(*var).or_default() += 1;
            }
            Stmt::Var { .. } => {}
            Stmt::Assign { var, .. } => {
                *counts.total.entry(*var).or_default() += 1;
                *counts.assigns.entry(*var).or_default() += 1;
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                count_var_defs(then_block, counts);
                count_var_defs(else_block, counts);
            }
            Stmt::For { var, body, .. } => {
                *counts.total.entry(*var).or_default() += 1;
                count_var_defs(body, counts);
            }
            Stmt::Loop { body } => count_var_defs(body, counts),
            Stmt::Fold(fold) => {
                *counts.total.entry(fold.result).or_default() += 1;
            }
            Stmt::Atomic {
                result: Some(var), ..
            } => {
                *counts.total.entry(*var).or_default() += 1;
            }
            _ => {}
        }
    }
}

fn record_var_uses_expr(
    expr: &Expr,
    ctx: Int64VarUse,
    uses: &mut BTreeMap<VarId, Vec<Int64VarUse>>,
) {
    match expr {
        Expr::Var(var) => uses.entry(*var).or_default().push(ctx),
        Expr::Convert {
            value, to, policy, ..
        } => {
            let child_ctx = if is_narrow_int_scalar(*to) {
                Int64VarUse::NarrowLanding
            } else if is_int64_scalar(*to) && policy.kind() == StorePolicyKind::Plain {
                ctx
            } else {
                Int64VarUse::Other
            };
            record_var_uses_expr(value, child_ctx, uses);
        }
        Expr::Load { from, .. } | Expr::PackedLoad { from, .. } => {
            record_var_uses_expr(from.index(), Int64VarUse::Other, uses);
        }
        Expr::Select {
            cond,
            then,
            otherwise,
        } => {
            let arm_ctx = if ctx == Int64VarUse::NarrowLanding {
                Int64VarUse::NarrowLanding
            } else {
                Int64VarUse::Other
            };
            record_var_uses_expr(cond, Int64VarUse::Other, uses);
            record_var_uses_expr(then, arm_ctx, uses);
            record_var_uses_expr(otherwise, arm_ctx, uses);
        }
        _ => {
            for child in expr.children() {
                record_var_uses_expr(child, Int64VarUse::Other, uses);
            }
        }
    }
}

fn collect_var_uses_block(
    block: &Block,
    kernel: &Kernel,
    scratch: &[Scratch],
    uses: &mut BTreeMap<VarId, Vec<Int64VarUse>>,
) {
    for stmt in block {
        match stmt {
            Stmt::Let { var, value } => {
                if let Expr::Var(source) = value {
                    uses.entry(*source)
                        .or_default()
                        .push(Int64VarUse::LetAlias(*var));
                } else if let Expr::Convert {
                    value: inner,
                    to,
                    policy,
                    ..
                } = value
                    && is_int64_scalar(*to)
                    && policy.kind() == StorePolicyKind::Plain
                    && let Expr::Var(source) = inner.as_ref()
                {
                    uses.entry(*source)
                        .or_default()
                        .push(Int64VarUse::LetAlias(*var));
                } else {
                    record_var_uses_expr(value, Int64VarUse::Other, uses);
                }
            }
            Stmt::Assign { value, .. } => {
                record_var_uses_expr(value, Int64VarUse::Other, uses);
            }
            Stmt::Store {
                target,
                value,
                width,
                ..
            } => {
                record_var_uses_expr(target.index(), Int64VarUse::Other, uses);
                let narrow = *width == AccessWidth::W1
                    && store_type_for(kernel, scratch, target)
                        .is_some_and(|ty| is_narrow_int_type(&ty));
                let val_ctx = if narrow {
                    Int64VarUse::NarrowLanding
                } else {
                    Int64VarUse::Other
                };
                record_var_uses_expr(value, val_ctx, uses);
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                record_var_uses_expr(cond, Int64VarUse::Other, uses);
                collect_var_uses_block(then_block, kernel, scratch, uses);
                collect_var_uses_block(else_block, kernel, scratch, uses);
            }
            Stmt::For { from, to, body, .. } => {
                record_var_uses_expr(from, Int64VarUse::Other, uses);
                record_var_uses_expr(to, Int64VarUse::Other, uses);
                collect_var_uses_block(body, kernel, scratch, uses);
            }
            Stmt::Loop { body } => {
                collect_var_uses_block(body, kernel, scratch, uses);
            }
            Stmt::Atomic {
                target,
                value,
                expected,
                ..
            } => {
                record_var_uses_expr(target.index(), Int64VarUse::Other, uses);
                let narrow = store_type_for(kernel, scratch, target)
                    .is_some_and(|ty| is_narrow_int_type(&ty));
                let val_ctx = if narrow {
                    Int64VarUse::NarrowLanding
                } else {
                    Int64VarUse::Other
                };
                record_var_uses_expr(value, val_ctx, uses);
                if let Some(expected) = expected {
                    record_var_uses_expr(expected, val_ctx, uses);
                }
            }
            Stmt::Fold(fold) => {
                let val_ctx = if is_narrow_int_scalar(fold.ty) {
                    Int64VarUse::NarrowLanding
                } else {
                    Int64VarUse::Other
                };
                record_var_uses_expr(&fold.domain.elem, val_ctx, uses);
            }
            Stmt::Scan(scan) => {
                record_var_uses_expr(scan.output.index(), Int64VarUse::Other, uses);
                let narrow = store_type_for(kernel, scratch, &scan.output)
                    .is_some_and(|ty| is_narrow_int_type(&ty));
                let val_ctx = if narrow {
                    Int64VarUse::NarrowLanding
                } else {
                    Int64VarUse::Other
                };
                record_var_uses_expr(&scan.domain.elem, val_ctx, uses);
            }
            Stmt::FragFill { value, .. } => {
                record_var_uses_expr(value, Int64VarUse::Other, uses);
            }
            Stmt::FragLoad { from, pitch, .. } => {
                record_var_uses_expr(from.index(), Int64VarUse::Other, uses);
                record_var_uses_expr(pitch, Int64VarUse::Other, uses);
            }
            Stmt::FragStore { to, pitch, .. } => {
                record_var_uses_expr(to.index(), Int64VarUse::Other, uses);
                record_var_uses_expr(pitch, Int64VarUse::Other, uses);
            }
            Stmt::Matmul2d {
                a,
                b,
                c,
                m,
                n,
                k,
                tile_row,
                tile_col,
                ..
            } => {
                for expr in [a.index(), b.index(), c.index(), m, n, k, tile_row, tile_col] {
                    record_var_uses_expr(expr, Int64VarUse::Other, uses);
                }
            }
            Stmt::Fault(record) => {
                if let Some(detail) = &record.detail {
                    record_var_uses_expr(detail, Int64VarUse::Other, uses);
                }
            }
            Stmt::Var { .. }
            | Stmt::Break
            | Stmt::Return
            | Stmt::Barrier
            | Stmt::Fence { .. }
            | Stmt::TileMma { .. } => {}
        }
    }
}

fn compute_narrow_landing_lets(
    uses: &BTreeMap<VarId, Vec<Int64VarUse>>,
    single_let_defs: &BTreeSet<VarId>,
    facts: &Facts,
) -> BTreeSet<VarId> {
    let mut narrow = BTreeSet::new();
    for &var in single_let_defs {
        if let Some((lo, hi)) = facts.checked_range(var)
            && fits_32_bit(ScalarType::I64, (Some(lo), Some(hi)))
        {
            narrow.insert(var);
        }
    }
    loop {
        let before = narrow.len();
        for &var in single_let_defs {
            if narrow.contains(&var) {
                continue;
            }
            if uses.get(&var).is_some_and(|var_uses| {
                !var_uses.is_empty()
                    && var_uses.iter().all(|u| match u {
                        Int64VarUse::NarrowLanding => true,
                        Int64VarUse::LetAlias(consumer) => narrow.contains(consumer),
                        _ => false,
                    })
            }) {
                narrow.insert(var);
            }
        }
        if narrow.len() == before {
            break;
        }
    }
    narrow
}

struct Int64Checker<'a> {
    kernel: &'a Kernel,
    scratch: &'a [Scratch],
    facts: Facts,
    scopes: Vec<BTreeMap<VarId, Type>>,
    narrow_landing_lets: BTreeSet<VarId>,
    single_assign_defs: BTreeSet<VarId>,
    needs_int64: bool,
}

impl<'a> Int64Checker<'a> {
    fn new(stage: &'a Stage, kernel: &'a Kernel, scratch: &'a [Scratch]) -> Self {
        let facts = Facts::analyze_kernel(kernel, Some(&stage.launch));
        let mut counts = DefCounts::default();
        count_var_defs(&kernel.body, &mut counts);
        let single_let_defs: BTreeSet<VarId> = counts
            .lets
            .iter()
            .filter_map(|(&var, &n)| {
                (n == 1 && counts.total.get(&var).copied() == Some(1)).then_some(var)
            })
            .collect();
        let single_assign_defs: BTreeSet<VarId> = counts
            .assigns
            .iter()
            .filter_map(|(&var, &n)| {
                (n == 1 && counts.total.get(&var).copied() == Some(1)).then_some(var)
            })
            .collect();
        let mut uses = BTreeMap::new();
        collect_var_uses_block(&kernel.body, kernel, scratch, &mut uses);
        let narrow_landing_lets = compute_narrow_landing_lets(&uses, &single_let_defs, &facts);
        Self {
            kernel,
            scratch,
            facts,
            scopes: vec![BTreeMap::new()],
            narrow_landing_lets,
            single_assign_defs,
            needs_int64: false,
        }
    }

    fn bind_var(&mut self, var: VarId, ty: Type) {
        if let Some(frame) = self.scopes.last_mut() {
            frame.insert(var, ty);
        }
    }

    fn lookup_var(&self, var: VarId) -> Option<&Type> {
        self.scopes.iter().rev().find_map(|frame| frame.get(&var))
    }

    fn in_scope(&mut self, f: impl FnOnce(&mut Self)) {
        self.scopes.push(BTreeMap::new());
        f(self);
        self.scopes.pop();
    }

    fn infer_type(&self, expr: &Expr) -> Option<Type> {
        match expr {
            Expr::Const(Constant::Bool(_)) => Some(Type::Scalar(ScalarType::Bool)),
            Expr::Const(Constant::Int { ty, .. }) | Expr::Const(Constant::Float { ty, .. }) => {
                Some(Type::Scalar(*ty))
            }
            Expr::Var(var) => self.lookup_var(*var).cloned(),
            Expr::ScalarOf(name) => self.kernel.params.iter().find_map(|p| match p {
                Param::Scalar { name: n, ty } if n == name => Some(ty.clone()),
                _ => None,
            }),
            Expr::FieldOf { param, field } => self.kernel.params.iter().find_map(|p| match p {
                Param::Scalar {
                    name: n,
                    ty: Type::Record(record),
                } if n == param => record
                    .fields
                    .iter()
                    .find(|f| f.name == *field)
                    .map(|f| f.ty.clone()),
                _ => None,
            }),
            Expr::ThreadId(_)
            | Expr::GroupId(_)
            | Expr::GroupSize(_)
            | Expr::SubgroupLane
            | Expr::SubgroupWidth
            | Expr::ExtentOf { .. }
            | Expr::PackedLoad { .. }
            | Expr::FloatToBits { .. } => Some(Type::Scalar(ScalarType::U32)),
            Expr::IntDot { .. } => Some(Type::Scalar(ScalarType::I32)),
            Expr::FloatFromBits { .. } => Some(Type::Scalar(ScalarType::F32)),
            Expr::RangeOf(_) => Some(Type::Vector {
                elem: ScalarType::U32,
                width: VectorWidth::W2,
            }),
            Expr::SlabOriginOf(_) => Some(Type::Vector {
                elem: ScalarType::U64,
                width: VectorWidth::W2,
            }),
            Expr::Unary(_, operand) => self.infer_type(operand),
            Expr::Arith(ArithOp::And | ArithOp::Or, _, _) | Expr::Compare(..) => {
                Some(Type::Scalar(ScalarType::Bool))
            }
            Expr::Arith(op, left, right) => {
                let a = self.infer_type(left);
                let b = self.infer_type(right);
                match (&a, &b) {
                    (Some(Type::Scalar(sa)), _) if is_int64_scalar(*sa) => a,
                    (_, Some(Type::Scalar(sb)))
                        if is_int64_scalar(*sb)
                            && !matches!(op, ArithOp::Shl | ArithOp::Shr | ArithOp::WrapShl) =>
                    {
                        b
                    }
                    (Some(_), _) => a,
                    (None, _) => b,
                }
            }
            Expr::Fma(a, b, _) => self.infer_type(b).or_else(|| self.infer_type(a)),
            Expr::Select {
                then, otherwise, ..
            } => self.infer_type(then).or_else(|| self.infer_type(otherwise)),
            Expr::Convert { to, .. } | Expr::Bitcast { to, .. } => Some(Type::Scalar(*to)),
            Expr::Math { func, args } => {
                let first = args.first().and_then(|arg| self.infer_type(arg))?;
                if *func == MathFn::SinCos
                    && let Type::Scalar(elem) = first
                {
                    return Some(Type::Vector {
                        elem,
                        width: VectorWidth::W2,
                    });
                }
                Some(first)
            }
            Expr::Load { from, width, .. } => {
                let base = store_type_for(self.kernel, self.scratch, from)?;
                let widened = match base {
                    Type::Scalar(ScalarType::Bf16 | ScalarType::F16) => {
                        Type::Scalar(ScalarType::F32)
                    }
                    Type::Vector {
                        elem: ScalarType::Bf16 | ScalarType::F16,
                        width,
                    } => Type::Vector {
                        elem: ScalarType::F32,
                        width,
                    },
                    other => other,
                };
                match (widened, width) {
                    (ty, AccessWidth::W1) => Some(ty),
                    (Type::Scalar(elem), AccessWidth::W2) => Some(Type::Vector {
                        elem,
                        width: VectorWidth::W2,
                    }),
                    (Type::Scalar(elem), AccessWidth::W4) => Some(Type::Vector {
                        elem,
                        width: VectorWidth::W4,
                    }),
                    _ => None,
                }
            }
            Expr::Extract { vector, .. } => match self.infer_type(vector)? {
                Type::Vector { elem, .. } => Some(Type::Scalar(elem)),
                _ => None,
            },
            Expr::Pack { lanes } => {
                let mut typed = Vec::with_capacity(lanes.len());
                for lane in lanes {
                    match self.infer_type(lane)? {
                        Type::Scalar(elem) => typed.push(elem),
                        _ => return None,
                    }
                }
                let width = match typed.len() {
                    2 => VectorWidth::W2,
                    4 => VectorWidth::W4,
                    _ => return None,
                };
                let elem = typed[0];
                (typed.iter().all(|lane| lane == &elem)).then_some(Type::Vector { elem, width })
            }
            Expr::Dot { a, .. } => match self.infer_type(a)? {
                Type::Vector { elem, .. } => Some(Type::Scalar(elem)),
                _ => None,
            },
            Expr::MulHi(a, _) => self.infer_type(a),
            Expr::Word { carrier, .. } => Some(Type::Scalar(*carrier)),
            Expr::Overflows { .. } => Some(Type::Scalar(ScalarType::Bool)),
            Expr::Decimal { op, .. } => match op {
                DecimalOp::Compare(_) | DecimalOp::IsBad => Some(Type::Scalar(ScalarType::Bool)),
                DecimalOp::Mantissa(to) => Some(Type::Scalar(*to)),
                _ => Some(Type::Decimal128),
            },
            Expr::SubgroupBroadcast { value, .. }
            | Expr::SubgroupShuffle { value, .. }
            | Expr::WorkgroupBroadcast { value } => self.infer_type(value),
        }
    }

    fn check_block(&mut self, block: &Block) {
        let mut marks = Vec::new();
        for stmt in block {
            if self.needs_int64 {
                break;
            }
            match stmt {
                Stmt::Var { var, ty } => {
                    self.bind_var(*var, ty.clone());
                    if let Type::Scalar(scalar) = *ty
                        && is_int64_scalar(scalar)
                        && !fits_32_bit(scalar, self.facts.range(&Expr::Var(*var)))
                    {
                        self.needs_int64 = true;
                        break;
                    }
                }
                Stmt::Let { var, value } => {
                    let val_ty = self.infer_type(value);
                    let narrow_landing = self.narrow_landing_lets.contains(var);
                    self.check_expr(value, narrow_landing);
                    if let Some(ty) = val_ty {
                        self.bind_var(*var, ty);
                    }
                    self.facts.pin_let(*var, value);
                }
                Stmt::Assign { var, value } => {
                    let target_ty = self.lookup_var(*var).cloned();
                    let range_checked_32 = self.single_assign_defs.contains(var)
                        && self.facts.checked_range(*var).is_some_and(|(lo, hi)| {
                            fits_32_bit(ScalarType::I64, (Some(lo), Some(hi)))
                        });
                    let narrow_landing =
                        target_ty.as_ref().is_some_and(is_narrow_int_type) || range_checked_32;
                    self.check_expr(value, narrow_landing);
                    self.facts.record_flow_assign(*var, value);
                }
                Stmt::Store {
                    target,
                    value,
                    width,
                    ..
                } => {
                    self.check_expr(target.index(), false);
                    let narrow = *width == AccessWidth::W1
                        && store_type_for(self.kernel, self.scratch, target)
                            .is_some_and(|ty| is_narrow_int_type(&ty));
                    self.check_expr(value, narrow);
                }
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                } => {
                    self.check_expr(cond, false);
                    let assigned = Facts::assigned_in_arms(then_block, else_block);
                    let pre_flow = self.facts.snapshot_flow();
                    let then_mark = self.facts.push_flow_guard(cond, true);
                    self.in_scope(|this| this.check_block(then_block));
                    let then_intervals = self.facts.assigned_intervals(&assigned);
                    self.facts.pop_guards(then_mark);
                    self.facts.restore_flow(pre_flow);

                    let pre_flow = self.facts.snapshot_flow();
                    let else_mark = self.facts.push_flow_guard(cond, false);
                    self.in_scope(|this| this.check_block(else_block));
                    let else_intervals = self.facts.assigned_intervals(&assigned);
                    self.facts.pop_guards(else_mark);
                    self.facts.restore_flow(pre_flow);

                    let then_exits = crate::range::block_exits_arm(then_block);
                    let else_exits = crate::range::block_exits_arm(else_block);
                    if then_exits && !else_exits {
                        marks.push(self.facts.push_flow_guard(cond, false));
                    } else if else_exits && !then_exits {
                        marks.push(self.facts.push_flow_guard(cond, true));
                    }
                    self.facts.join_assigned_intervals(
                        &assigned,
                        (!then_exits).then_some(then_intervals.as_slice()),
                        (!else_exits).then_some(else_intervals.as_slice()),
                    );
                }
                Stmt::For {
                    var,
                    from,
                    to,
                    body,
                    ..
                } => {
                    self.check_expr(from, false);
                    self.check_expr(to, false);
                    let counter_ty = self.infer_type(from);
                    if let Some(Type::Scalar(scalar)) = counter_ty
                        && is_int64_scalar(scalar)
                        && !fits_32_bit(scalar, (self.facts.range(from).0, self.facts.range(to).1))
                    {
                        self.needs_int64 = true;
                        break;
                    }
                    let pre_flow = self.facts.snapshot_flow();
                    self.facts.invalidate_assigned_in(body);
                    let loop_mark = self.facts.push_for_guard(*var, from, to);
                    self.in_scope(|this| {
                        if let Some(ty) = counter_ty {
                            this.bind_var(*var, ty);
                        }
                        this.check_block(body);
                    });
                    self.facts.pop_guards(loop_mark);
                    self.facts.restore_flow(pre_flow);
                    self.facts.invalidate_assigned_in(body);
                    self.facts.invalidate_flow_var(*var);
                }
                Stmt::Loop { body } => {
                    let pre_flow = self.facts.snapshot_flow();
                    self.facts.invalidate_assigned_in(body);
                    self.in_scope(|this| this.check_block(body));
                    self.facts.restore_flow(pre_flow);
                    self.facts.invalidate_assigned_in(body);
                }
                Stmt::Atomic {
                    target,
                    value,
                    expected,
                    result,
                    ..
                } => {
                    self.check_expr(target.index(), false);
                    let dest_ty = store_type_for(self.kernel, self.scratch, target);
                    let narrow = dest_ty.as_ref().is_some_and(is_narrow_int_type);
                    self.check_expr(value, narrow);
                    if let Some(expected) = expected {
                        self.check_expr(expected, narrow);
                    }
                    if let Some(var) = result {
                        if let Some(ty) = dest_ty {
                            self.bind_var(*var, ty);
                        }
                        self.facts.invalidate_flow_var(*var);
                    }
                }
                Stmt::Fold(fold) => {
                    let narrow = is_narrow_int_scalar(fold.ty);
                    self.in_scope(|this| {
                        this.bind_var(fold.domain.index, Type::Scalar(ScalarType::U32));
                        this.check_expr(&fold.domain.elem, narrow);
                    });
                    self.bind_var(fold.result, Type::Scalar(fold.ty));
                }
                Stmt::Scan(scan) => {
                    self.check_expr(scan.output.index(), false);
                    let narrow = store_type_for(self.kernel, self.scratch, &scan.output)
                        .is_some_and(|ty| is_narrow_int_type(&ty));
                    self.in_scope(|this| {
                        this.bind_var(scan.domain.index, Type::Scalar(ScalarType::U32));
                        this.check_expr(&scan.domain.elem, narrow);
                    });
                }
                Stmt::FragFill { value, .. } => {
                    self.check_expr(value, false);
                }
                Stmt::FragLoad { from, pitch, .. } => {
                    self.check_expr(from.index(), false);
                    self.check_expr(pitch, false);
                }
                Stmt::FragStore { to, pitch, .. } => {
                    self.check_expr(to.index(), false);
                    self.check_expr(pitch, false);
                }
                Stmt::Matmul2d {
                    a,
                    b,
                    c,
                    m,
                    n,
                    k,
                    tile_row,
                    tile_col,
                    ..
                } => {
                    for expr in [a.index(), b.index(), c.index(), m, n, k, tile_row, tile_col] {
                        self.check_expr(expr, false);
                    }
                }
                Stmt::Fault(record) => {
                    if let Some(detail) = &record.detail {
                        self.check_expr(detail, false);
                    }
                }
                Stmt::Break
                | Stmt::Return
                | Stmt::Barrier
                | Stmt::Fence { .. }
                | Stmt::TileMma { .. } => {}
            }
        }
        for mark in marks.into_iter().rev() {
            self.facts.pop_guards(mark);
        }
    }

    fn check_expr(&mut self, expr: &Expr, narrow_landing: bool) {
        if self.needs_int64 {
            return;
        }
        match expr {
            Expr::Arith(ArithOp::And | ArithOp::Or, a, b) => {
                self.check_expr(a, false);
                self.check_expr(b, false);
            }
            Expr::Arith(_, a, b) => {
                if let Some(Type::Scalar(scalar)) = self.infer_type(expr)
                    && is_int64_scalar(scalar)
                    && !narrow_landing
                    && !fits_32_bit(scalar, self.facts.range(expr))
                {
                    self.needs_int64 = true;
                    return;
                }
                self.check_expr(a, false);
                self.check_expr(b, false);
            }
            Expr::Unary(UnaryOp::Not, operand) => {
                self.check_expr(operand, false);
            }
            Expr::Unary(UnaryOp::Neg | UnaryOp::BitNot, operand) => {
                if let Some(Type::Scalar(scalar)) = self.infer_type(expr)
                    && is_int64_scalar(scalar)
                    && !narrow_landing
                    && !fits_32_bit(scalar, self.facts.range(expr))
                {
                    self.needs_int64 = true;
                    return;
                }
                self.check_expr(operand, false);
            }
            Expr::Select {
                cond,
                then,
                otherwise,
            } => {
                if let Some(Type::Scalar(scalar)) = self.infer_type(expr)
                    && is_int64_scalar(scalar)
                    && !narrow_landing
                    && !fits_32_bit(scalar, self.facts.range(expr))
                {
                    self.needs_int64 = true;
                    return;
                }
                self.check_expr(cond, false);
                let then_mark = self.facts.push_flow_guard(cond, true);
                self.check_expr(then, narrow_landing);
                self.facts.pop_guards(then_mark);
                let else_mark = self.facts.push_flow_guard(cond, false);
                self.check_expr(otherwise, narrow_landing);
                self.facts.pop_guards(else_mark);
            }
            Expr::Convert {
                value, to, policy, ..
            } => {
                if is_narrow_int_scalar(*to) {
                    self.check_expr(value, true);
                } else if is_int64_scalar(*to) {
                    let plain_identity = narrow_landing
                        && policy.kind() == StorePolicyKind::Plain
                        && self
                            .infer_type(value)
                            .is_some_and(|ty| matches!(ty, Type::Scalar(s) if is_int64_scalar(s)));
                    if !plain_identity && !fits_32_bit(*to, self.facts.range(expr)) {
                        self.needs_int64 = true;
                        return;
                    }
                    self.check_expr(value, plain_identity);
                } else {
                    self.check_expr(value, false);
                }
            }
            Expr::Extract { vector, .. } => {
                if let Some(Type::Scalar(scalar)) = self.infer_type(expr)
                    && is_int64_scalar(scalar)
                    && !fits_32_bit(scalar, self.facts.range(expr))
                {
                    self.needs_int64 = true;
                    return;
                }
                self.check_expr(vector, false);
            }
            Expr::SlabOriginOf(_) => {
                self.needs_int64 = true;
            }
            Expr::Load { from, .. } | Expr::PackedLoad { from, .. } => {
                self.check_expr(from.index(), false);
            }
            _ => {
                for child in expr.children() {
                    self.check_expr(child, false);
                }
            }
        }
    }
}

fn stage_needs_int64(stage: &Stage, scratch: &[Scratch]) -> bool {
    let Some(kernel) = stage.kernel() else {
        return false;
    };
    if !body_mentions_int64(&kernel.body) {
        return false;
    }
    let mut checker = Int64Checker::new(stage, kernel, scratch);
    checker.check_block(&kernel.body);
    checker.needs_int64
}

fn lacks(requirement: &Requirement, tier: KernelTier, target: &Target) -> bool {
    if !target.supports(requirement.feature) {
        return true;
    }
    match requirement.tile {
        Some((elem, shape)) => !target
            .fragments
            .iter()
            .any(|entry| entry.serves(FragmentSpec { elem, shape }, tier)),
        None => false,
    }
}

/// What `program` needs and what `target` lacks of it.
pub fn report(program: &Program, target: &Target) -> CapabilityReport {
    let needs = required(program);
    let missing = needs
        .iter()
        .filter(|need| lacks(need, program.tier, target))
        .cloned()
        .collect();
    CapabilityReport {
        target: target.id.clone(),
        needs,
        missing,
    }
}
