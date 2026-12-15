//! Target admission for ranged integer stores and ranged list lengths.
//!
//! These gates read the complete analyzed `TypeTable`, including unused entries, and return the
//! first rejection as `CodegenError`. They do not inspect HIR uses or prove range bounds. Type
//! construction and semantic analysis own valid arena references and range well-formedness;
//! `Target::lowers_ranged_int`, `Target::lowers_ranged_float` and `Target::lowers_ranged_list` own the admission policy.
//!
//! Admission prevents a source emitter from silently treating a refinement as its bare integer
//! width or plain list. `radix-module` codegen dispatch calls the gates before selecting a leaf;
//! the combined value-type gate also covers bits and ledgers. No types are changed, diagnostics
//! are returned rather than emitted, and no files or processes are touched.

use crate::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_target::Target;
use radix_types::{Type, TypeTable};

const ISSUE: &str = "ranged_policy_target_unsupported";
const WITNESS_ISSUE: &str = "ranged_witness_store_not_built";

/// Format canonical backticked target labels as an English list.
fn format_backticked_list(labels: &[&str]) -> String {
    match labels {
        [] => String::new(),
        [only] => format!("`{only}`"),
        [first, second] => format!("`{first}` and `{second}`"),
        [init @ .., last] => {
            let prefix = init
                .iter()
                .map(|label| format!("`{label}`"))
                .collect::<Vec<_>>()
                .join(", ");
            format!("{prefix}, and `{last}`")
        }
    }
}

/// Format the canonical labels of user-facing targets admitted by `predicate`.
///
/// Excludes `Target::MirStepper` (the unshipped MIR interpreter omitted from release binaries)
/// and places `clif` first when admitted, followed by any remaining admitted targets in
/// `Target::ALL` order.
fn supported_target_list(predicate: fn(Target) -> bool) -> String {
    let mut labels = Vec::new();
    if predicate(Target::MirClif) {
        labels.push(Target::MirClif.as_str());
    }
    for &candidate in Target::ALL {
        if matches!(candidate, Target::MirStepper | Target::MirClif) {
            continue;
        }
        if predicate(candidate) {
            labels.push(candidate.as_str());
        }
    }
    format_backticked_list(&labels)
}

/// Find the lowest arena-indexed `RangedInt`, returning only its diagnostic policy and width.
///
/// `None` means no such entry exists; concrete lower and upper bounds are not rendered.
fn first_ranged_int(types: &TypeTable) -> Option<(&'static str, std::borrow::Cow<'static, str>)> {
    (0..types.type_count()).find_map(|index| {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "TypeId is u32 by design; type_count is bounded by u32::MAX"
        )]
        let ty = radix_types::TypeId(index as u32);
        match types.get(ty) {
            Type::RangedInt { policy, width, .. } => Some((policy.word(), width.faber_marker())),
            _ => None,
        }
    })
}

/// Reject a ranged integer entry unless the target admits ranged stores.
///
/// Scans the whole table, not just reachable definitions. `Ok(())` means the target is admitted
/// or no `RangedInt` entry exists; it does not certify that a particular store can be emitted.
///
/// # Errors
///
/// Returns a [`CodegenError`] (`ranged_policy_target_unsupported`) when the
/// module's type table names a ranged integer and `target` has no store
/// lowering for it.
pub fn reject_ranged_int_type(types: &TypeTable, target: Target) -> Result<(), CodegenError> {
    // A witness-ended range needs a run-time store check. Refuse it by its own name unless the
    // target carries that check; a target without ranged stores has no such store path.
    if !target.lowers_witness_ranged_int() && names_witness_ranged_int(types) {
        return Err(witness_not_built(target));
    }
    if target.lowers_ranged_int() {
        return Ok(());
    }
    let Some((policy, width)) = first_ranged_int(types) else {
        return Ok(());
    };
    let supported = supported_target_list(Target::lowers_ranged_int);
    Err(CodegenError::not_yet(
        format!(
            "the ranged store policy `{policy}<{width}, lo ‥ hi>` is not supported on the \
             {target} target yet: supported targets are {supported}"
        ),
        vec![
            DiagnosticArg::new("issue", ISSUE),
            DiagnosticArg::new("type", format!("{policy}<{width}, lo ‥ hi>")),
            DiagnosticArg::new("target", target.as_str()),
        ],
    ))
}

/// Reject a ranged float policy cell unless the target admits ranged float stores.
pub fn reject_ranged_float_type(types: &TypeTable, target: Target) -> Result<(), CodegenError> {
    if target.lowers_ranged_float() {
        return Ok(());
    }
    let first = (0..types.type_count()).find_map(|index| {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "TypeId is u32 by design; type_count is bounded by u32::MAX"
        )]
        let ty = radix_types::TypeId(index as u32);
        match types.get(ty) {
            Type::RangedFloat {
                policy,
                width,
                lo,
                hi,
                hi_inclusive,
            } => Some((*policy, *width, *lo, *hi, *hi_inclusive)),
            _ => None,
        }
    });
    let Some((policy, width, lo, hi, hi_inclusive)) = first else {
        return Ok(());
    };
    let display = radix_types::ranged_float_display(policy, width, lo, hi, hi_inclusive);
    let supported = supported_target_list(Target::lowers_ranged_float);
    Err(CodegenError::not_yet(
        format!(
            "the ranged float policy `{display}` is not supported on the {target} target yet: \
             supported targets are {supported}"
        ),
        vec![
            DiagnosticArg::new("issue", ISSUE),
            DiagnosticArg::new("type", display),
            DiagnosticArg::new("target", target.as_str()),
        ],
    ))
}

/// Detect a `WitnessRangedInt` anywhere in the arena, without following HIR reachability.
fn names_witness_ranged_int(types: &TypeTable) -> bool {
    (0..types.type_count()).any(|index| {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "TypeId is u32 by design; type_count is bounded by u32::MAX"
        )]
        let ty = radix_types::TypeId(index as u32);
        matches!(types.get(ty), Type::WitnessRangedInt { .. })
    })
}

/// The named refusal for a witness-ended ranged integer store on `target`.
fn witness_not_built(target: Target) -> CodegenError {
    let supported = supported_target_list(Target::lowers_witness_ranged_int);
    CodegenError::not_yet(
        format!(
            "a range ended by a size witness has no store lowering on the {target} target \
             yet: supported targets are {supported}"
        ),
        vec![
            DiagnosticArg::new("issue", WITNESS_ISSUE),
            DiagnosticArg::new("type", "policy<W, lo ‥ witness>"),
            DiagnosticArg::new("target", target.as_str()),
        ],
    )
}

const LIST_ISSUE: &str = "ranged_list_target_unsupported";

/// Detect a `RangedArray` anywhere in the arena, without following HIR reachability.
///
/// A wrapper need not be traversed: its underlying ranged type is itself an arena entry.
fn names_ranged_list(types: &TypeTable) -> bool {
    (0..types.type_count()).any(|index| {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "TypeId is u32 by design; type_count is bounded by u32::MAX"
        )]
        let ty = radix_types::TypeId(index as u32);
        matches!(types.get(ty), Type::RangedArray { .. })
    })
}

/// Reject a ranged list entry unless the target admits list-length refinements.
///
/// `Ok(())` means `Target::lowers_ranged_list` admits the target or the complete arena has no
/// `RangedArray`. It does not validate lengths or inspect operations that build or resize lists.
///
/// # Errors
///
/// Returns a [`CodegenError`] (`ranged_list_target_unsupported`) when the
/// module's type table names a list length range and `target` has no lowering
/// for it.
pub fn reject_ranged_list_type(types: &TypeTable, target: Target) -> Result<(), CodegenError> {
    if target.lowers_ranged_list() || !names_ranged_list(types) {
        return Ok(());
    }
    let supported = supported_target_list(Target::lowers_ranged_list);
    Err(CodegenError::not_yet(
        format!(
            "the list length range `list<T, size lo ‥ hi>` is not supported on the {target} target \
             yet: supported targets are {supported}"
        ),
        vec![
            DiagnosticArg::new("issue", LIST_ISSUE),
            DiagnosticArg::new("type", "list<T, size lo ‥ hi>"),
            DiagnosticArg::new("target", target.as_str()),
        ],
    ))
}

#[cfg(test)]
#[path = "ranged_list_gate_test.rs"]
mod tests;

/// Run the shared bits, ledger, ranged integer, ranged float and ranged list admission checks in that order.
///
/// CLI emission adapters use this sequence to report a named unsupported value type before a
/// leaf's generic type rejection. It stops at the first error; success covers only these four
/// checks, not all target capabilities. Each check reads the same unmodified type arena.
///
/// # Errors
///
/// Returns the first [`CodegenError`] of [`crate::reject_bits_type`],
/// [`crate::reject_pages_type`], [`crate::reject_ledger_type`],
/// [`reject_ranged_int_type`], [`reject_ranged_float_type`] and
/// [`reject_ranged_list_type`].
pub fn reject_unlowered_value_types(types: &TypeTable, target: Target) -> Result<(), CodegenError> {
    crate::reject_rational_type(types, target)?;
    reject_unlowered_non_rational_types(types, target)
}

/// Apply the non-rational value gates after a HIR-rooted rational check.
///
/// # Errors
/// Returns the first unsupported value type.
pub fn reject_unlowered_non_rational_types(
    types: &TypeTable,
    target: Target,
) -> Result<(), CodegenError> {
    crate::reject_bits_type(types, target)?;
    crate::reject_pages_type(types, target)?;
    crate::reject_non_native_int_type(types, target)?;
    crate::reject_complex_type(types, target)?;
    crate::reject_param_float_type(types, target)?;
    crate::reject_param_decimal_type(types, target)?;
    crate::reject_ledger_type(types, target)?;
    reject_ranged_int_type(types, target)?;
    reject_ranged_float_type(types, target)?;
    reject_ranged_list_type(types, target)
}

/// Check non-rational value types after HIR-aware rational admission.
///
/// # Errors
/// Returns the first unsupported non-rational value type.
pub fn reject_unlowered_non_rational_value_types(
    types: &TypeTable,
    target: Target,
) -> Result<(), CodegenError> {
    reject_unlowered_non_rational_types(types, target)
}
