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
use crate::ir::{Expr, Scope, Stmt};
use crate::param::Param;
use crate::program::Program;
use crate::target::{Target, TargetId};
use crate::types::{ElemType, ScalarType, Type};
use crate::walk::{for_each_expr_in_block, for_each_stmt};
use radix_syntax::KernelTier;
use std::collections::BTreeSet;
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
            Self::Dot => "dot",
            Self::IntDot => "int-dot",
            Self::FloatFromBits => "float-from-bits",
            Self::FloatToBits => "float-to-bits",
            Self::MulHi => "mul-hi",
            Self::Decimal128 => "decimal128",
            Self::Packed => "packed",
            Self::Float64 => "float64",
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

/// The features a program needs, sorted and de-duplicated.
pub fn required(program: &Program) -> Vec<Requirement> {
    let mut out = BTreeSet::new();
    for scratch in &program.scratch {
        note_type(&scratch.elem, &mut out);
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
                | Param::Scalar { ty, .. } => note_type(ty, &mut out),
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
            note_type(&array.elem, &mut out);
        }
        for array in &kernel.private {
            note_type(&array.elem, &mut out);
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
    }
    out.into_iter().collect()
}

fn note_stmt(stmt: &Stmt, tier: KernelTier, out: &mut BTreeSet<Requirement>) {
    match stmt {
        Stmt::Var { ty, .. } => note_type(ty, out),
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
            tier.label()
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
        Expr::Word { carrier, .. } | Expr::Overflows { carrier, .. } => note_scalar(*carrier, out),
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
        Expr::Convert { to, .. } | Expr::Bitcast { to, .. } => note_scalar(*to, out),
        Expr::Const(
            crate::ir::Constant::Float { ty, .. } | crate::ir::Constant::Int { ty, .. },
        ) => note_scalar(*ty, out),
        _ => {}
    }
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
