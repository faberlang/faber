//! Unread scalar slots considered for the shared gate's constant-copy exception.
//!
//! Reads a MIR function and its matching layout table, producing function-local slot sets. These
//! sets only exempt declarations: `safe::DeviceSafeClassifier` separately requires a pure constant
//! RHS, an unprojected destination, and no result-aggregation slot before bypassing an assignment's
//! value check. This permits unused lowering constants, such as an axis already embedded in a
//! tensor recipe, without admitting general unsupported scalar computation.
//!
//! Parameters and recorded statement or terminator readers remain live. Read detection and one-hop
//! temporary forwarding come from `read_analysis`; the lowered single-forward shape is assumed,
//! not verified here. Missing layouts do not qualify. No diagnostics, MIR mutations, file accesses,
//! or process effects occur here; `safe` owns the final declaration and assignment decisions.

use crate::{
    MirFunction, MirLayoutKind, MirLayoutTable, MirLocalId, MirPlaceBase, MirScalarLayout,
    MirTempId, MirType,
};
use handroll::FxHashSet;

/// Candidate unread scalar slots outside the fixed `f32`, `bool`, `i32`, and `u32` set.
///
/// The four-type exclusion is narrower than ordinary scalar admission in `safe`: for example,
/// `bf16` and `f64` also pass its layout gate but remain eligible candidates here. The name
/// describes the consumer's exception, not what this scan proves: assignments are not inspected
/// for constants here. Lane-form scalar allowances are also not consulted. The empty default
/// contains no candidates, and `safe` must still apply its statement-level restrictions.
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
/// `read_analysis`'s policy, including its exclusion of `TensorFill`'s shape-only receiver; the
/// temporary scanner counts that operand. Unlike temporary reads, local reads in indirect callees
/// and optional-chain links are not collected. Unreachable stored blocks still contribute readers,
/// and writes do not kill reads. This is not a per-definition or CFG liveness analysis.
///
/// The assumption of at most one pure forward is not verified here. The `temp_forward_local`
/// helper in `read_analysis` conflates absent and multiple forwards; both cases currently insert
/// the temporary, even if one of multiple targets is live. Producer purity is not checked here.
/// Membership is only one input to the stricter constant-assignment test in `safe`.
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
        // Mirror the fold-artifact scan's one-hop policy. Do not infer purity from this set:
        // the assignment visitor must still distinguish constant copies from computations.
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
/// Non-scalars and lookup failures return false. This fixed exclusion set is not a complete test
/// of device support: some matching scalars pass ordinary layout admission, while lane-form
/// functions can separately admit `i64`, `u64`, and `d64`. No semantic-type family is checked here.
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
