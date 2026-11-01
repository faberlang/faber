//! Unread scalar slots considered for the shared gate's constant-copy exception.
//!
//! Reads a MIR function and its matching layout table, producing function-local slot sets. These
//! sets only exempt declarations: `safe::DeviceSafeClassifier` separately requires a pure constant
//! RHS, an unprojected destination, and no result-aggregation slot before bypassing an assignment's
//! value check. This permits unused lowering constants, such as an axis already embedded in a
//! tensor recipe, without admitting general unsupported scalar computation.
//!
//! Parameters and known statement or terminator readers remain live. Temporary forwarding uses the
//! limited tracing in `read_analysis`. Missing layouts do not qualify; there are no emitted
//! diagnostics, MIR mutations, file accesses, or process effects.

use crate::{
    MirFunction, MirLayoutKind, MirLayoutTable, MirLocalId, MirPlaceBase, MirScalarLayout,
    MirTempId, MirType,
};
use handroll::FxHashSet;

/// Candidate unread scalar slots outside the baseline `f32`, `bool`, `i32`, and `u32` set.
///
/// The name describes the consumer's exception, not what this scan proves: assignments are not
/// inspected for constants here. Lane-form scalar allowances are also not consulted. The empty
/// default contains no candidates, and `safe` must still apply its statement-level restrictions.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(super) struct DeadConstCopySlots {
    /// Non-parameter locals with an eligible scalar layout and no recorded read.
    pub(super) locals: FxHashSet<MirLocalId>,
    /// Eligible scalar temporaries with no direct reader or known live forward target.
    pub(super) temps: FxHashSet<MirTempId>,
}

impl DeadConstCopySlots {
    /// Whether the base belongs to either candidate set, without inspecting projections or RHS.
    pub(super) fn contains(&self, base: &MirPlaceBase) -> bool {
        match base {
            MirPlaceBase::Local(local) => self.locals.contains(local),
            MirPlaceBase::Temp(temp) => self.temps.contains(temp),
        }
    }
}

/// Collect eligible scalar slots unread by statements and terminators.
///
/// Local parameters are excluded even if the body never reads them. A temporary's sole pure
/// `Local <- Temp` forward is followed to an unread, non-parameter local; other direct consumers
/// keep it live. Layout lookup failure leaves a slot out of the result. The local read set follows
/// `read_analysis`'s policy, including its exclusion of `TensorFill`'s shape-only receiver.
///
/// The assumption of at most one pure forward is not verified here. The `temp_forward_local`
/// helper in `read_analysis` conflates absent and multiple forwards. No reaching-definition or
/// producer-purity analysis is performed. Membership is only one input to the stricter
/// constant-assignment test in `safe`.
pub(super) fn dead_non_kernel_scalar_const_slots(
    function: &MirFunction,
    layouts: &MirLayoutTable,
) -> DeadConstCopySlots {
    let read_locals = crate::read_analysis::function_read_locals(function);
    let mut dead = DeadConstCopySlots::default();
    for local in &function.locals {
        if is_non_kernel_scalar_layout(layouts, local.ty)
            && !function.params.iter().any(|param| param.local == local.id)
            && !read_locals.contains(&local.id)
        {
            dead.locals.insert(local.id);
        }
    }
    for temp in &function.temps {
        if !is_non_kernel_scalar_layout(layouts, temp.ty)
            || crate::read_analysis::temp_directly_read(function, temp.id)
        {
            continue;
        }
        match crate::read_analysis::temp_forward_local(function, temp.id) {
            None => {
                dead.temps.insert(temp.id);
            }
            Some(local)
                if !function.params.iter().any(|param| param.local == local)
                    && !read_locals.contains(&local) =>
            {
                dead.temps.insert(temp.id);
            }
            Some(_) => {}
        }
    }
    dead
}

/// Whether layout resolution succeeds with a scalar other than `f32`, `bool`, `i32`, or `u32`.
///
/// Non-scalars and lookup failures return false. This fixed baseline is not a complete test of
/// device support: for example, lane-form functions can separately admit wider scalars.
pub(super) fn is_non_kernel_scalar_layout(layouts: &MirLayoutTable, ty: MirType) -> bool {
    matches!(
        layouts.layout_for_type(ty),
        Ok(layout)
            if matches!(
                layout.kind,
                MirLayoutKind::Scalar(scalar)
                    if !matches!(
                        scalar,
                        MirScalarLayout::F32
                            | MirScalarLayout::Bool
                            | MirScalarLayout::I32
                            | MirScalarLayout::U32
                    )
            )
    )
}
