//! Checked leading precondition prefix for grouped partial-sum grid reductions.
//!
//! Accepts only side-effect-free `assert` statements (and the pure comparison,
//! boolean, extent, constant, and read-only scalar-parameter temporaries feeding
//! them) strictly before the `ThreadReduce` call, emitting a single-lane
//! `name.precondition` stage ahead of `.init`/`.chunks`/`.combine` so failing
//! preconditions fault in exact source order before any scratch or output write.

use crate::grid_recipe::{binding_slot, refuse, shape};
use crate::lane::{CapturedKind, captured_kind};
use crate::product_recipe::{Slot, slot_of_operand};
use crate::recipes::buffer_name;
use crate::{KernelEmission, LowerError};
use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
use radix_kir::ir::CompareOp;
use radix_kir::param::{Access, Param};
use radix_kir::program::{ScratchInit, StageWork};
use radix_kir::{
    Expr, FAULT_FATAL_BOUNDS, Launch, Program, ScalarType, Size, SpanReason, StageSpan, Stmt,
    Target, TargetKind,
};
use radix_mir::visit::{MirVisitor, walk_operand, walk_place};
use radix_mir::{
    MirBinOp, MirBlock, MirConstant, MirKernelResourceAccess, MirKernelResourceKind, MirLocalId,
    MirOperand, MirPlace, MirPlaceBase, MirRuntimeCall, MirTempId, MirUnOp, MirValidationContext,
    MirValue, MirValueId, MirValueKind,
};
use std::collections::{BTreeMap, BTreeSet};

/// A single checked precondition executed in source order before reduction writes.
#[derive(Debug, Clone, PartialEq)]
pub struct GridPrecondition {
    /// Boolean expression that must hold; when false, the stage faults.
    pub cond: GridPrecondExpr,
}

/// Boolean binary connective supported in a grid precondition expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrecondLogicOp {
    And,
    Or,
}

/// A pure, trap-free expression accepted in a grouped partial-sum precondition prefix.
#[derive(Debug, Clone, PartialEq)]
pub enum GridPrecondExpr {
    /// Literal boolean value.
    Bool(bool),
    /// Exact integer literal (`non_neg_signed` allows lossless widening to `u64`).
    Int {
        ty: ScalarType,
        value: i128,
        non_neg_signed: bool,
        uint_fits_i64: bool,
    },
    /// Logical extent of a read-only storage buffer resource.
    Extent { buffer: u32, axis: u8 },
    /// Read-only scalar kernel parameter resource.
    Scalar { binding: u32, ty: ScalarType },
    /// Boolean negation.
    Not(Box<GridPrecondExpr>),
    /// Lossless comparison evaluated in `compare_ty` (`Bool`, `I64`, or `U64`).
    Compare {
        op: CompareOp,
        compare_ty: ScalarType,
        lhs: Box<GridPrecondExpr>,
        rhs: Box<GridPrecondExpr>,
    },
    /// Boolean conjunction or disjunction.
    Logic {
        op: PrecondLogicOp,
        lhs: Box<GridPrecondExpr>,
        rhs: Box<GridPrecondExpr>,
    },
}

/// Intermediate value tracked while scanning leading precondition statements.
#[derive(Debug, Clone)]
enum RawExpr {
    Bool(bool),
    Int {
        ty: ScalarType,
        value: i128,
        non_neg_signed: bool,
        uint_fits_i64: bool,
    },
    Extent {
        local: MirLocalId,
        axis: u8,
    },
    Scalar {
        binding: u32,
        ty: ScalarType,
    },
    Not(Box<RawExpr>),
    Compare {
        op: CompareOp,
        compare_ty: ScalarType,
        lhs: Box<RawExpr>,
        rhs: Box<RawExpr>,
    },
    Logic {
        op: PrecondLogicOp,
        lhs: Box<RawExpr>,
        rhs: Box<RawExpr>,
    },
}

/// Scalar family for lossless precondition comparisons.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExprKind {
    Bool,
    Int {
        ty: ScalarType,
        non_neg_signed: bool,
        uint_fits_i64: bool,
    },
}

impl RawExpr {
    fn kind(&self) -> ExprKind {
        match self {
            Self::Bool(_) | Self::Not(_) | Self::Compare { .. } | Self::Logic { .. } => {
                ExprKind::Bool
            }
            Self::Int {
                ty,
                non_neg_signed,
                uint_fits_i64,
                ..
            } => ExprKind::Int {
                ty: *ty,
                non_neg_signed: *non_neg_signed,
                uint_fits_i64: *uint_fits_i64,
            },
            Self::Extent { .. } => ExprKind::Int {
                ty: ScalarType::U32,
                non_neg_signed: false,
                uint_fits_i64: false,
            },
            Self::Scalar { ty, .. } => ExprKind::Int {
                ty: *ty,
                non_neg_signed: false,
                uint_fits_i64: false,
            },
        }
    }

    fn resolve(
        self,
        emission: &KernelEmission,
        fused: &impl Fn() -> LowerError,
    ) -> Result<GridPrecondExpr, LowerError> {
        Ok(match self {
            Self::Bool(b) => GridPrecondExpr::Bool(b),
            Self::Int {
                ty,
                value,
                non_neg_signed,
                uint_fits_i64,
            } => GridPrecondExpr::Int {
                ty,
                value,
                non_neg_signed,
                uint_fits_i64,
            },
            Self::Extent { local, axis } => {
                let resource = std::iter::once(&emission.signature.input)
                    .chain(&emission.signature.extra_inputs)
                    .find(|resource| {
                        resource.kind == MirKernelResourceKind::StorageBuffer
                            && resource.access == MirKernelResourceAccess::Read
                            && resource.source_local == Some(local)
                            && resource.class_origin.is_none()
                    })
                    .ok_or_else(fused)?;
                GridPrecondExpr::Extent {
                    buffer: resource.binding,
                    axis,
                }
            }
            Self::Scalar { binding, ty } => GridPrecondExpr::Scalar { binding, ty },
            Self::Not(inner) => GridPrecondExpr::Not(Box::new(inner.resolve(emission, fused)?)),
            Self::Compare {
                op,
                compare_ty,
                lhs,
                rhs,
            } => GridPrecondExpr::Compare {
                op,
                compare_ty,
                lhs: Box::new(lhs.resolve(emission, fused)?),
                rhs: Box::new(rhs.resolve(emission, fused)?),
            },
            Self::Logic { op, lhs, rhs } => GridPrecondExpr::Logic {
                op,
                lhs: Box::new(lhs.resolve(emission, fused)?),
                rhs: Box::new(rhs.resolve(emission, fused)?),
            },
        })
    }
}

/// Tracks precondition expressions, precondition-only temps, and asserts while scanning.
#[derive(Debug, Default)]
pub(crate) struct PrecondTracker {
    /// Snapshot of pure values currently held in each whole slot.
    values: BTreeMap<Slot, RawExpr>,
    /// Precondition-only temp definitions: `(temp -> (value_id, stmt_index, deps))`.
    precond_temps: BTreeMap<MirTempId, (MirValueId, usize, BTreeSet<MirTempId>)>,
    /// Boolean constant temp definitions: `(temp -> Vec<(value_id, stmt_index)>)`.
    bool_const_temps: BTreeMap<MirTempId, Vec<(MirValueId, usize)>>,
    /// Indices of statements that belong exclusively to precondition computation/checks.
    precond_stmts: BTreeSet<usize>,
    /// Temps consumed (transitively) by at least one `assert`.
    consumed_temps: BTreeSet<MirTempId>,
    /// Asserted boolean conditions in exact source order.
    asserts: Vec<RawExpr>,
}

impl PrecondTracker {
    pub(crate) fn is_empty(&self) -> bool {
        self.asserts.is_empty() && self.precond_temps.is_empty()
    }

    pub(crate) fn record_extent(
        &mut self,
        place: &MirPlace,
        output_local: Option<MirLocalId>,
        tensor: &MirOperand,
        axis: u32,
    ) {
        if let (Some(slot), Some(local), Ok(axis)) = (
            binding_slot(place, output_local),
            operand_local(tensor),
            u8::try_from(axis),
        ) {
            self.values.insert(slot, RawExpr::Extent { local, axis });
        }
    }

    pub(crate) fn record_constant(
        &mut self,
        stmt_index: usize,
        place: &MirPlace,
        value: &MirValue,
        output_local: Option<MirLocalId>,
        constant: &MirConstant,
    ) {
        let Some(slot) = binding_slot(place, output_local) else {
            return;
        };
        let raw = match constant {
            MirConstant::Bool(b) => {
                if let MirPlaceBase::Temp(temp) = place.base
                    && place.projections.is_empty()
                {
                    self.bool_const_temps
                        .entry(temp)
                        .or_default()
                        .push((value.id, stmt_index));
                }
                RawExpr::Bool(*b)
            }
            MirConstant::Int(v) => RawExpr::Int {
                ty: ScalarType::I64,
                value: i128::from(*v),
                non_neg_signed: *v >= 0,
                uint_fits_i64: false,
            },
            MirConstant::UInt(v) => RawExpr::Int {
                ty: ScalarType::U64,
                value: i128::from(*v),
                non_neg_signed: false,
                uint_fits_i64: *v <= i64::MAX as u64,
            },
            _ => {
                self.values.remove(&slot);
                return;
            }
        };
        self.values.insert(slot, raw);
    }

    /// Clear any cached value for a rewritten slot; refuse rewriting a precondition-only temp.
    pub(crate) fn on_write(
        &mut self,
        place: Option<&MirPlace>,
        output_local: Option<MirLocalId>,
        fused: &impl Fn() -> LowerError,
    ) -> Result<(), LowerError> {
        let Some(place) = place else {
            return Ok(());
        };
        if let MirPlaceBase::Temp(temp) = place.base
            && (self.precond_temps.contains_key(&temp) || self.consumed_temps.contains(&temp))
        {
            return Err(fused());
        }
        if let Some(slot) = binding_slot(place, output_local) {
            self.values.remove(&slot);
        }
        Ok(())
    }

    /// Try to consume a precondition-only temp assignment (`Binary`, `UnaryNot`, or scalar/temp copy).
    pub(crate) fn try_record_assign(
        &mut self,
        stmt_index: usize,
        place: &MirPlace,
        value: &MirValue,
        emission: &KernelEmission,
        context: &MirValidationContext<'_>,
        fused: &impl Fn() -> LowerError,
    ) -> Result<bool, LowerError> {
        let MirPlaceBase::Temp(temp) = place.base else {
            return Ok(false);
        };
        if !place.projections.is_empty() {
            return Ok(false);
        }
        let mut deps = BTreeSet::new();
        let raw = match &value.kind {
            MirValueKind::Binary { op, lhs, rhs } if is_precond_binary_op(*op) => {
                let lhs = self.operand_expr(lhs, emission, context, &mut deps, fused)?;
                let rhs = self.operand_expr(rhs, emission, context, &mut deps, fused)?;
                combine_binary(*op, lhs, rhs, fused)?
            }
            MirValueKind::Unary {
                op: MirUnOp::Not,
                operand,
            } => {
                let inner = self.operand_expr(operand, emission, context, &mut deps, fused)?;
                if inner.kind() != ExprKind::Bool {
                    return Err(fused());
                }
                RawExpr::Not(Box::new(inner))
            }
            MirValueKind::Operand(operand) => {
                // Keep fold-data copies (extents and numeric constants) on the
                // existing `carries_fold_data` path; intercept only copies of
                // precondition-only temps, boolean constant temps, or direct
                // reads of read-only scalar kernel parameters.
                let is_precond_copy = match operand {
                    MirOperand::Temp(src) => {
                        self.precond_temps.contains_key(src)
                            || (self.bool_const_temps.contains_key(src)
                                && matches!(
                                    self.values.get(&Slot::Temp(*src)),
                                    Some(RawExpr::Bool(_))
                                ))
                    }
                    _ => false,
                };
                if is_precond_copy {
                    let Some(inner) =
                        self.try_scalar_or_tracked_operand(operand, emission, context, &mut deps)
                    else {
                        return Ok(false);
                    };
                    inner
                } else {
                    let Some(inner) = self.try_scalar_param_operand(operand, emission, context)
                    else {
                        return Ok(false);
                    };
                    inner
                }
            }
            _ => return Ok(false),
        };
        if self.precond_temps.contains_key(&temp) {
            return Err(fused());
        }
        self.values.insert(Slot::Temp(temp), raw);
        self.precond_temps
            .insert(temp, (value.id, stmt_index, deps));
        self.precond_stmts.insert(stmt_index);
        Ok(true)
    }

    /// Record a leading destination-less `assert` statement.
    pub(crate) fn record_assert(
        &mut self,
        stmt_index: usize,
        call: &MirRuntimeCall,
        emission: &KernelEmission,
        context: &MirValidationContext<'_>,
        fused: &impl Fn() -> LowerError,
    ) -> Result<(), LowerError> {
        let [condition, rest @ ..] = call.args.as_slice() else {
            return Err(fused());
        };
        if rest.len() > 1
            || rest
                .first()
                .is_some_and(|msg| !matches!(msg, MirOperand::Constant(MirConstant::String(_))))
        {
            return Err(fused());
        }
        let mut deps = BTreeSet::new();
        let cond = self.operand_expr(condition, emission, context, &mut deps, fused)?;
        if cond.kind() != ExprKind::Bool {
            return Err(fused());
        }
        self.mark_consumed(deps);
        self.asserts.push(cond);
        self.precond_stmts.insert(stmt_index);
        Ok(())
    }

    /// Verify all precondition-only temps are consumed and none escape into the remaining body.
    pub(crate) fn finalize(
        self,
        block: &MirBlock,
        emission: &KernelEmission,
        fused: &impl Fn() -> LowerError,
    ) -> Result<Vec<GridPrecondition>, LowerError> {
        if self.is_empty() {
            return Ok(Vec::new());
        }
        // Reject dead/unrelated comparisons or boolean ops never feeding an assert.
        if self
            .precond_temps
            .keys()
            .any(|temp| !self.consumed_temps.contains(temp))
        {
            return Err(fused());
        }
        let mut forbidden_temps: BTreeSet<MirTempId> = self.precond_temps.keys().copied().collect();
        let mut forbidden_values: BTreeSet<MirValueId> =
            self.precond_temps.values().map(|(id, _, _)| *id).collect();
        let mut skip_stmts = self.precond_stmts.clone();
        for temp in &self.consumed_temps {
            if let Some(defs) = self.bool_const_temps.get(temp) {
                forbidden_temps.insert(*temp);
                for (value_id, def_index) in defs {
                    forbidden_values.insert(*value_id);
                    skip_stmts.insert(*def_index);
                }
            }
        }
        if !forbidden_temps.is_empty() || !forbidden_values.is_empty() {
            let mut visitor = UsesPrecondTemp {
                temps: &forbidden_temps,
                values: &forbidden_values,
                found: false,
            };
            for (index, statement) in block.statements.iter().enumerate() {
                if skip_stmts.contains(&index) {
                    continue;
                }
                visitor.visit_stmt(statement);
            }
            visitor.visit_terminator(&block.terminator);
            if visitor.found {
                return Err(fused());
            }
        }
        self.asserts
            .into_iter()
            .map(|cond| {
                Ok(GridPrecondition {
                    cond: cond.resolve(emission, fused)?,
                })
            })
            .collect()
    }

    fn mark_consumed(&mut self, initial: BTreeSet<MirTempId>) {
        let mut stack: Vec<MirTempId> = initial.into_iter().collect();
        while let Some(temp) = stack.pop() {
            if !self.consumed_temps.insert(temp) {
                continue;
            }
            if let Some((_, _, deps)) = self.precond_temps.get(&temp) {
                stack.extend(deps.iter().copied());
            }
        }
    }

    fn operand_expr(
        &self,
        operand: &MirOperand,
        emission: &KernelEmission,
        context: &MirValidationContext<'_>,
        deps: &mut BTreeSet<MirTempId>,
        fused: &impl Fn() -> LowerError,
    ) -> Result<RawExpr, LowerError> {
        match operand {
            MirOperand::Constant(MirConstant::Bool(b)) => Ok(RawExpr::Bool(*b)),
            MirOperand::Constant(MirConstant::Int(v)) => Ok(RawExpr::Int {
                ty: ScalarType::I64,
                value: i128::from(*v),
                non_neg_signed: *v >= 0,
                uint_fits_i64: false,
            }),
            MirOperand::Constant(MirConstant::UInt(v)) => Ok(RawExpr::Int {
                ty: ScalarType::U64,
                value: i128::from(*v),
                non_neg_signed: false,
                uint_fits_i64: *v <= i64::MAX as u64,
            }),
            other => self
                .try_scalar_or_tracked_operand(other, emission, context, deps)
                .ok_or_else(fused),
        }
    }

    fn try_scalar_or_tracked_operand(
        &self,
        operand: &MirOperand,
        emission: &KernelEmission,
        context: &MirValidationContext<'_>,
        deps: &mut BTreeSet<MirTempId>,
    ) -> Option<RawExpr> {
        if let Some(slot) = slot_of_operand(operand)
            && let Some(expr) = self.values.get(&slot)
        {
            if let Slot::Temp(temp) = slot {
                deps.insert(temp);
            }
            return Some(expr.clone());
        }
        let local = operand_local(operand)?;
        self.try_scalar_param_local(local, emission, context)
    }

    fn try_scalar_param_operand(
        &self,
        operand: &MirOperand,
        emission: &KernelEmission,
        context: &MirValidationContext<'_>,
    ) -> Option<RawExpr> {
        self.try_scalar_param_local(operand_local(operand)?, emission, context)
    }

    fn try_scalar_param_local(
        &self,
        local: MirLocalId,
        emission: &KernelEmission,
        context: &MirValidationContext<'_>,
    ) -> Option<RawExpr> {
        let resource = std::iter::once(&emission.signature.input)
            .chain(&emission.signature.extra_inputs)
            .find(|resource| {
                resource.kind == MirKernelResourceKind::StorageBuffer
                    && resource.access == MirKernelResourceAccess::Read
                    && resource.source_local == Some(local)
                    && resource.class_origin.is_none()
            })?;
        let param = emission
            .function
            .params
            .iter()
            .find(|param| param.local == local)?;
        match captured_kind(context, param.ty).ok()? {
            CapturedKind::Scalar(ty) if ty == ScalarType::Bool || is_integer_scalar(ty) => {
                Some(RawExpr::Scalar {
                    binding: resource.binding,
                    ty,
                })
            }
            _ => None,
        }
    }
}

struct UsesPrecondTemp<'a> {
    temps: &'a BTreeSet<MirTempId>,
    values: &'a BTreeSet<MirValueId>,
    found: bool,
}

impl MirVisitor for UsesPrecondTemp<'_> {
    fn visit_operand(&mut self, operand: &MirOperand) {
        self.found |= matches!(operand, MirOperand::Temp(id) if self.temps.contains(id))
            || matches!(operand, MirOperand::Value(id) if self.values.contains(id));
        walk_operand(self, operand);
    }

    fn visit_place(&mut self, place: &MirPlace) {
        self.found |= matches!(place.base, MirPlaceBase::Temp(id) if self.temps.contains(&id));
        walk_place(self, place);
    }
}

fn operand_local(operand: &MirOperand) -> Option<MirLocalId> {
    match operand {
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(local),
            projections,
        }) if projections.is_empty() => Some(*local),
        _ => None,
    }
}

fn is_precond_binary_op(op: MirBinOp) -> bool {
    matches!(
        op,
        MirBinOp::Eq
            | MirBinOp::NotEq
            | MirBinOp::Lt
            | MirBinOp::Gt
            | MirBinOp::LtEq
            | MirBinOp::GtEq
            | MirBinOp::And
            | MirBinOp::Or
    )
}

fn is_integer_scalar(ty: ScalarType) -> bool {
    matches!(
        ty,
        ScalarType::I8
            | ScalarType::I16
            | ScalarType::I32
            | ScalarType::I64
            | ScalarType::U8
            | ScalarType::U16
            | ScalarType::U32
            | ScalarType::U64
    )
}

fn combine_binary(
    op: MirBinOp,
    lhs: RawExpr,
    rhs: RawExpr,
    fused: &impl Fn() -> LowerError,
) -> Result<RawExpr, LowerError> {
    match op {
        MirBinOp::And | MirBinOp::Or => {
            if lhs.kind() != ExprKind::Bool || rhs.kind() != ExprKind::Bool {
                return Err(fused());
            }
            let op = if matches!(op, MirBinOp::And) {
                PrecondLogicOp::And
            } else {
                PrecondLogicOp::Or
            };
            Ok(RawExpr::Logic {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            })
        }
        MirBinOp::Eq => {
            let compare_ty =
                common_compare_ty(lhs.kind(), rhs.kind(), CompareOp::Eq).ok_or_else(fused)?;
            Ok(RawExpr::Compare {
                op: CompareOp::Eq,
                compare_ty,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            })
        }
        MirBinOp::NotEq => {
            let compare_ty =
                common_compare_ty(lhs.kind(), rhs.kind(), CompareOp::Ne).ok_or_else(fused)?;
            Ok(RawExpr::Compare {
                op: CompareOp::Ne,
                compare_ty,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            })
        }
        MirBinOp::Lt => {
            let compare_ty =
                common_compare_ty(lhs.kind(), rhs.kind(), CompareOp::Lt).ok_or_else(fused)?;
            Ok(RawExpr::Compare {
                op: CompareOp::Lt,
                compare_ty,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            })
        }
        MirBinOp::Gt => {
            let compare_ty =
                common_compare_ty(lhs.kind(), rhs.kind(), CompareOp::Gt).ok_or_else(fused)?;
            Ok(RawExpr::Compare {
                op: CompareOp::Gt,
                compare_ty,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            })
        }
        MirBinOp::LtEq => {
            let compare_ty =
                common_compare_ty(lhs.kind(), rhs.kind(), CompareOp::Le).ok_or_else(fused)?;
            Ok(RawExpr::Compare {
                op: CompareOp::Le,
                compare_ty,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            })
        }
        MirBinOp::GtEq => {
            let compare_ty =
                common_compare_ty(lhs.kind(), rhs.kind(), CompareOp::Ge).ok_or_else(fused)?;
            Ok(RawExpr::Compare {
                op: CompareOp::Ge,
                compare_ty,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            })
        }
        _ => Err(fused()),
    }
}

/// Lossless common comparison type; never silently casts between signed and unsigned 64-bit values.
fn common_compare_ty(lhs: ExprKind, rhs: ExprKind, op: CompareOp) -> Option<ScalarType> {
    match (lhs, rhs) {
        (ExprKind::Bool, ExprKind::Bool) if matches!(op, CompareOp::Eq | CompareOp::Ne) => {
            Some(ScalarType::Bool)
        }
        (
            ExprKind::Int {
                ty: lt,
                non_neg_signed: l_non_neg,
                uint_fits_i64: l_fits,
            },
            ExprKind::Int {
                ty: rt,
                non_neg_signed: r_non_neg,
                uint_fits_i64: r_fits,
            },
        ) => {
            if !is_integer_scalar(lt) || !is_integer_scalar(rt) {
                return None;
            }
            let fits_u64 = |ty, non_neg| {
                matches!(
                    ty,
                    ScalarType::U8 | ScalarType::U16 | ScalarType::U32 | ScalarType::U64
                ) || non_neg
            };
            let fits_i64 = |ty, uint_fits| {
                matches!(
                    ty,
                    ScalarType::I8
                        | ScalarType::I16
                        | ScalarType::I32
                        | ScalarType::I64
                        | ScalarType::U8
                        | ScalarType::U16
                        | ScalarType::U32
                ) || uint_fits
            };
            if fits_i64(lt, l_fits) && fits_i64(rt, r_fits) {
                Some(ScalarType::I64)
            } else if fits_u64(lt, l_non_neg) && fits_u64(rt, r_non_neg) {
                Some(ScalarType::U64)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Prepend a validated single-lane precondition stage before all reduction stages.
///
/// Failing checks fault with [`FAULT_FATAL_BOUNDS`] and the 0-based assertion index
/// as detail, preserving exact source order before `.init`/`.chunks`/`.combine` run.
pub(crate) fn prepend_preconditions(
    mut program: Program,
    preconditions: &[GridPrecondition],
    elems: &BTreeMap<u32, ScalarType>,
    target: &Target,
) -> Result<Program, LowerError> {
    if preconditions.is_empty() {
        return Ok(program);
    }
    if target.kind == TargetKind::Wgsl {
        return Err(refuse("a grouped grid reduction precondition on WGSL"));
    }
    let mut builder = ProgramBuilder::new(&program.name, target, program.tier);
    builder.determinism(program.determinism);
    if let Some(selection) = program.selection.clone() {
        builder.select(selection);
    }
    for entry in &program.extent_map.entries {
        builder.extent_remapped(
            (&entry.logical.0, entry.logical.1),
            (&entry.physical.0, entry.physical.1),
        );
    }
    for scratch in &program.scratch {
        builder.scratch(
            &scratch.name,
            scratch.elem.clone(),
            scratch.len.clone(),
            scratch.init,
        );
    }

    let mut ok_name = "precond_ok".to_owned();
    let mut suffix = 0u32;
    while program
        .scratch
        .iter()
        .any(|scratch| scratch.name == ok_name)
    {
        suffix += 1;
        ok_name = format!("precond_ok_{suffix}");
    }
    let ok_scratch = builder.scratch(&ok_name, ScalarType::U32, Size::lit(1), ScratchInit::Zero);

    let mut stage = KernelBuilder::new(&format!("{}.precondition", program.name));
    let mut buffers = BTreeSet::new();
    let mut extents = BTreeSet::new();
    let mut scalars = BTreeSet::new();
    for precondition in preconditions {
        declare_params(
            &mut stage,
            &precondition.cond,
            elems,
            &mut buffers,
            &mut extents,
            &mut scalars,
        )?;
    }
    stage.store(ok_scratch.at(expr::lit_u32(0)), expr::lit_u32(0));
    for (index, precondition) in preconditions.iter().enumerate() {
        let cond = emit_expr(&precondition.cond, None);
        stage.if_then(expr::not(cond), |kernel| {
            kernel.fault(FAULT_FATAL_BOUNDS, Some(expr::lit_u64(index as u64)));
        });
    }
    stage.store(ok_scratch.at(expr::lit_u32(0)), expr::lit_u32(1));
    builder.stage(stage.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    builder.span(StageSpan::First {
        reason: SpanReason::Staged,
    });
    for buffer_id in &buffers {
        let name = buffer_name(*buffer_id);
        let mut saw_decl = false;
        let all_wide = program.stages.iter().all(|existing| {
            let declares = existing
                .params()
                .iter()
                .any(|param| matches!(param, Param::Buffer { name: b, .. } if b == &name));
            if declares {
                saw_decl = true;
                existing.wide_buffers.contains(&name)
            } else {
                true
            }
        });
        if saw_decl && all_wide {
            builder.wide_buffer(&name);
        }
    }

    // Gate every subsequent stage on `precond_ok[0]`: KIR stages continue to
    // launch after a fault record is written, so each downstream stage returns
    // uniformly without touching scratch, buffers, or output when a check failed.
    let gate = Stmt::If {
        cond: expr::eq(ok_scratch.load(expr::lit_u32(0)), expr::lit_u32(0)),
        then_block: vec![Stmt::Return],
        else_block: Vec::new(),
    };
    for existing in program.stages.drain(..) {
        let StageWork::Kernel(mut kernel) = existing.work else {
            return Err(refuse(
                "a grouped grid reduction precondition before a routine stage",
            ));
        };
        kernel.body.insert(0, gate.clone());
        builder.stage(kernel, existing.launch);
        builder.span(existing.span);
        for buffer in existing.wide_buffers {
            builder.wide_buffer(&buffer);
        }
    }
    let program = builder.build();
    radix_kir::validate(&program, target).map_err(|_| {
        refuse("a grouped grid reduction precondition program rejected by KIR validation")
    })?;
    Ok(program)
}

fn declare_params(
    kernel: &mut KernelBuilder,
    expr_node: &GridPrecondExpr,
    elems: &BTreeMap<u32, ScalarType>,
    buffers: &mut BTreeSet<u32>,
    extents: &mut BTreeSet<(u32, u8)>,
    scalars: &mut BTreeSet<u32>,
) -> Result<(), LowerError> {
    match expr_node {
        GridPrecondExpr::Bool(_) | GridPrecondExpr::Int { .. } => Ok(()),
        GridPrecondExpr::Extent { buffer, axis } => {
            let name = buffer_name(*buffer);
            if buffers.insert(*buffer) {
                let elem = elems.get(buffer).copied().ok_or(shape(
                    "a precondition buffer whose element type is not known",
                ))?;
                kernel.buffer(&name, elem, Access::Read);
            }
            if extents.insert((*buffer, *axis)) {
                kernel.extent(&name, *axis);
            }
            Ok(())
        }
        GridPrecondExpr::Scalar { binding, ty } => {
            if scalars.insert(*binding) {
                kernel.scalar(&buffer_name(*binding), *ty);
            }
            Ok(())
        }
        GridPrecondExpr::Not(inner) => {
            declare_params(kernel, inner, elems, buffers, extents, scalars)
        }
        GridPrecondExpr::Compare { lhs, rhs, .. } | GridPrecondExpr::Logic { lhs, rhs, .. } => {
            declare_params(kernel, lhs, elems, buffers, extents, scalars)?;
            declare_params(kernel, rhs, elems, buffers, extents, scalars)
        }
    }
}

fn emit_expr(node: &GridPrecondExpr, target_ty: Option<ScalarType>) -> Expr {
    match node {
        GridPrecondExpr::Bool(b) => expr::lit_bool(*b),
        GridPrecondExpr::Int { value, ty, .. } => expr::lit_int(target_ty.unwrap_or(*ty), *value),
        GridPrecondExpr::Extent { buffer, axis } => {
            let raw = expr::extent_of(&buffer_name(*buffer), *axis);
            match target_ty {
                Some(ty) if ty != ScalarType::U32 => expr::convert(raw, ty),
                _ => raw,
            }
        }
        GridPrecondExpr::Scalar { binding, ty } => {
            let raw = expr::scalar_of(&buffer_name(*binding));
            match target_ty {
                Some(dst) if dst != *ty => expr::convert(raw, dst),
                _ => raw,
            }
        }
        GridPrecondExpr::Not(inner) => expr::not(emit_expr(inner, None)),
        GridPrecondExpr::Compare {
            op,
            compare_ty,
            lhs,
            rhs,
        } => {
            let cast = (*compare_ty != ScalarType::Bool).then_some(*compare_ty);
            let a = emit_expr(lhs, cast);
            let b = emit_expr(rhs, cast);
            match op {
                CompareOp::Eq => expr::eq(a, b),
                CompareOp::Ne => expr::ne(a, b),
                CompareOp::Lt => expr::lt(a, b),
                CompareOp::Le => expr::le(a, b),
                CompareOp::Gt => expr::gt(a, b),
                CompareOp::Ge => expr::ge(a, b),
            }
        }
        GridPrecondExpr::Logic { op, lhs, rhs } => {
            let a = emit_expr(lhs, None);
            let b = emit_expr(rhs, None);
            match op {
                PrecondLogicOp::And => expr::and(a, b),
                PrecondLogicOp::Or => expr::or(a, b),
            }
        }
    }
}
