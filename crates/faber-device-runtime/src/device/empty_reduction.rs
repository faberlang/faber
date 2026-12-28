//! Conservative MIR recognition of a host-writable empty reduction result.
//!
//! `image` passes a kernel function and its resource-to-local table. This
//! module recognizes one straight-line ungrouped grid reduction and its output epilogue.
//! Ordered max/min reductions use their scalar `coalesce` fallback; sum/count, product,
//! all and any use their defined identities (0, 1, true and false), and optional extrema
//! return `none`.
//! The resulting `EmptyReduction` is carried beside the
//! artifact to `session_dispatch::store_empty_reduction`, which checks the output binding,
//! byte bounds and encoding before writing the fallback without launching.
//!
//! The function and resource table must belong to the same analyzed/lowered
//! program; this reader does not validate MIR types or resource access modes.
//! Prelude assignments may only compute extents, constant temporaries or the
//! negation of a constant. The epilogue must be one constant-index store or a
//! direct return of the reduction result. Grouped folds, computed fallbacks and
//! control flow are not recognized. `None` means no usable fact,
//! not a zero fallback: the dispatcher refuses an empty launch without it.
//! This module only reads MIR and constructs metadata; it performs no I/O,
//! executes no kernel and emits no diagnostics.

use radix_mir::{
    MirConstant, MirFilumForm, MirFilumReduceOp, MirFunction, MirIntrinsic, MirLocalId, MirOperand,
    MirPlaceBase, MirProjection, MirReduceOp, MirRuntimeCall, MirStatementKind, MirTempId,
    MirTerminatorKind, MirUnOp, MirValueKind,
};

/// The `coalesce` fallback as the constant the kernel wrote, in the shape
/// the dispatcher stores into the output cell. Only scalar constants are
/// recognized; any other constant leaves the kernel unrecognized.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EmptyFallback {
    /// Boolean fallback, encoded using the output element kind at dispatch.
    Bool(bool),
    /// Signed integer fallback; the dispatcher may convert it to a float output.
    Int(i64),
    /// Unsigned integer fallback; narrowing is checked when encoding the output.
    UInt(u64),
    /// No result for an optional reduction with an empty source.
    None,
    /// Runner-width floating fallback; an `f32` output rounds during encoding.
    Float(f64),
}

/// The store an empty reduction reduces to: `fallback` into element `element`
/// of the kernel's `output_resource`-th resource.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmptyReduction {
    /// Index (in resource order) of the written tensor resource.
    pub output_resource: usize,
    /// Flat element of that tensor the reduction result is stored to.
    pub element: u64,
    /// The value stored: the reduction's `coalesce` fallback.
    pub fallback: EmptyFallback,
}

/// The empty-source store of `function`, if its whole body is one ungrouped
/// ordered reduction with a constant fallback stored to a constant element of
/// a tensor resource. `resource_locals` is the source local of each
/// storage-buffer resource, in resource order; `None` entries have no local
/// that this recognizer can match. Validated MIR and writable-resource
/// admission are caller obligations, not established by this function.
///
/// Success identifies a resource index, nonnegative flat element index and
/// scalar fallback; it does not prove the index fits the runtime output.
/// Unsupported body/operand shapes return `None` without diagnostics. Prelude
/// constant lookup uses the last assignment to a temp before the reduction.
pub fn empty_reduction(
    function: &MirFunction,
    resource_locals: &[Option<MirLocalId>],
    optional_result: bool,
) -> Option<EmptyReduction> {
    // The whole kernel must be one straight-line block returning nothing:
    // control flow around the reduction has no single store to describe.
    let [block] = function.blocks.as_slice() else {
        return None;
    };
    let returned = match &block.terminator.kind {
        MirTerminatorKind::Return(None) => None,
        MirTerminatorKind::Return(Some(operand)) => Some(operand),
        _ => return None,
    };
    let node = block.statements.iter().position(|statement| {
        matches!(
            &statement.kind,
            MirStatementKind::RuntimeCall { call, .. } if is_grid_reduce(call)
        )
    })?;
    let MirStatementKind::RuntimeCall {
        destination: Some(result),
        call,
    } = &block.statements[node].kind
    else {
        return None;
    };
    let MirIntrinsic::ThreadReduce(filum) = &call.intrinsic else {
        return None;
    };
    // Ordered operators carry an explicit coalesce operand; sum/count, product, all and any
    // have defined identities and use no fallback argument.
    if filum.group.is_some()
        || !matches!(
            filum.op,
            MirReduceOp::Sum
                | MirReduceOp::Product
                | MirReduceOp::Count
                | MirReduceOp::Max
                | MirReduceOp::Min
                | MirReduceOp::ArgMax
                | MirReduceOp::ArgMin
                | MirReduceOp::All
                | MirReduceOp::Any
        )
    {
        return None;
    }
    let (MirPlaceBase::Temp(result), true) = (&result.base, result.projections.is_empty()) else {
        return None;
    };
    let result = *result;

    // Before the node: only extents and constant temps, so skipping the kernel
    // loses no store.
    let mut constants: Vec<(MirTempId, MirConstant)> = Vec::new();
    for statement in &block.statements[..node] {
        let MirStatementKind::Assign { place, value } = &statement.kind else {
            return None;
        };
        let MirPlaceBase::Temp(temp) = &place.base else {
            return None;
        };
        let temp = *temp;
        if !place.projections.is_empty() {
            return None;
        }
        // A later extent assignment kills an earlier constant definition too.
        constants.retain(|(candidate, _)| *candidate != temp);
        match &value.kind {
            MirValueKind::TensorExtent { .. } => {}
            MirValueKind::Operand(MirOperand::Constant(constant)) => {
                constants.push((temp, constant.clone()));
            }
            // A negative literal fallback (`coalesce -1.0`) lowers as `neg` of a constant.
            MirValueKind::Unary {
                op: MirUnOp::Neg,
                operand,
            } => {
                let negated = match operand {
                    MirOperand::Constant(constant) => negate(constant),
                    MirOperand::Temp(source) => constants
                        .iter()
                        .rev()
                        .find(|(t, _)| t == source)
                        .and_then(|(_, constant)| negate(constant)),
                    _ => None,
                }?;
                constants.push((temp, negated));
            }
            _ => return None,
        }
    }
    let fallback = match filum.op {
        MirReduceOp::Sum | MirReduceOp::Count => EmptyFallback::Int(0),
        MirReduceOp::Product => EmptyFallback::Int(1),
        // The quantifier identities: `all` over nothing is true, `any` is false.
        MirReduceOp::All => EmptyFallback::Bool(true),
        MirReduceOp::Any => EmptyFallback::Bool(false),
        MirReduceOp::ArgMax | MirReduceOp::ArgMin if optional_result => EmptyFallback::None,
        MirReduceOp::Max | MirReduceOp::Min if optional_result => EmptyFallback::None,
        MirReduceOp::Max | MirReduceOp::Min | MirReduceOp::ArgMax | MirReduceOp::ArgMin => {
            let identity = identity_operand(call, filum)?;
            let constant = match identity {
                MirOperand::Constant(constant) => Some(constant),
                MirOperand::Temp(temp) => constants
                    .iter()
                    .rev()
                    .find(|(candidate, _)| candidate == temp)
                    .map(|(_, constant)| constant),
                MirOperand::Place(place) => match &place.base {
                    MirPlaceBase::Temp(temp) if place.projections.is_empty() => constants
                        .iter()
                        .rev()
                        .find(|(candidate, _)| candidate == temp)
                        .map(|(_, constant)| constant),
                    _ => None,
                },
                MirOperand::Value(_) => None,
            }?;
            fallback_of(constant)?
        }
    };

    let (output_resource, element) = if let Some(returned) = returned {
        if block.statements.len() != node + 1 || !is_temp(returned, result) {
            return None;
        }
        (resource_locals.len().checked_sub(1)?, 0)
    } else {
        let [store] = &block.statements[node + 1..] else {
            return None;
        };
        let MirStatementKind::Assign { place, value } = &store.kind else {
            return None;
        };
        let MirValueKind::Operand(stored) = &value.kind else {
            return None;
        };
        if !is_temp(stored, result) {
            return None;
        }
        let MirPlaceBase::Local(output) = &place.base else {
            return None;
        };
        let [
            MirProjection::Index(MirOperand::Constant(MirConstant::Int(element)))
            | MirProjection::ProvenIndex(MirOperand::Constant(MirConstant::Int(element))),
        ] = place.projections.as_slice()
        else {
            return None;
        };
        let output_resource = resource_locals
            .iter()
            .position(|local| *local == Some(*output))?;
        (output_resource, u64::try_from(*element).ok()?)
    };
    Some(EmptyReduction {
        output_resource,
        element,
        fallback,
    })
}

/// Whether the call is a whole-grid `FilumReduce` node: the only form this
/// module describes (the declared in-kernel `sum` form is not a whole-kernel
/// fold).
fn is_grid_reduce(call: &MirRuntimeCall) -> bool {
    matches!(
        &call.intrinsic,
        MirIntrinsic::ThreadReduce(filum) if filum.form == MirFilumForm::Grid
    )
}

/// Require one fallback in addition to the source, extents and optional term
/// capture/function suffix, then select the operand immediately after the
/// extents. The term suffix affects arity but follows the fallback in the
/// runtime-call argument layout. Group segments are excluded by the caller.
fn identity_operand<'a>(
    call: &'a MirRuntimeCall,
    filum: &MirFilumReduceOp,
) -> Option<&'a MirOperand> {
    if let Some(domain) = &filum.virtual_domain {
        if !domain.has_fallback {
            return None;
        }
        let term_captures = usize::try_from(filum.term_captures?).ok()?;
        let predicate_captures = usize::try_from(domain.predicate_captures).ok()?;
        let term = 1_usize.checked_add(term_captures)?;
        let predicate = term.checked_add(1)?.checked_add(predicate_captures)?;
        if call.args.len() != predicate.checked_add(1)?
            || !matches!(
                call.args.get(term),
                Some(MirOperand::Constant(MirConstant::Function(_)))
            )
            || !matches!(
                call.args.get(predicate),
                Some(MirOperand::Constant(MirConstant::Function(_)))
            )
        {
            return None;
        }
        return call.args.first();
    }
    let rank = filum.coordinates.len();
    let term = filum
        .term_captures
        .map_or(0, |captures| captures as usize + 1);
    let fixed = 1 + rank + term;
    if call.args.len() != fixed + 1 {
        return None;
    }
    call.args.get(1 + rank)
}

/// Whether `operand` names `temp` directly: the temp itself, or an
/// unprojected place onto it.
fn is_temp(operand: &MirOperand, temp: MirTempId) -> bool {
    match operand {
        MirOperand::Temp(candidate) => *candidate == temp,
        MirOperand::Place(place) => {
            place.projections.is_empty() && place.base == MirPlaceBase::Temp(temp)
        }
        _ => false,
    }
}

/// Fold `neg` of a numeric constant; `None` for overflow or a non-numeric constant.
fn negate(constant: &MirConstant) -> Option<MirConstant> {
    Some(match constant {
        MirConstant::Int(value) => MirConstant::Int(value.checked_neg()?),
        MirConstant::Float(value) => MirConstant::Float(-value),
        _ => return None,
    })
}

/// The scalar constant kinds a fallback may take; any other constant (a
/// string, a struct, a function) is not a storable fallback.
fn fallback_of(constant: &MirConstant) -> Option<EmptyFallback> {
    Some(match constant {
        MirConstant::Bool(value) => EmptyFallback::Bool(*value),
        MirConstant::Int(value) => EmptyFallback::Int(*value),
        MirConstant::UInt(value) => EmptyFallback::UInt(*value),
        MirConstant::Float(value) => EmptyFallback::Float(*value),
        _ => return None,
    })
}
