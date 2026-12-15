//! Read-only enforcement of device composition's no-survivor boundary.
//!
//! Given a MIR program and its matching [`MirDeviceContext`], report every standalone function with
//! the `Fragment` composition role and every direct device-to-device `Call` or `TryCall` from a
//! function with a `Kernel` or `Fragment` role. The caller must supply roles for helpers as well as
//! entries, including explicit facts for source-less functions. Supply composition roles rather
//! than only launch-entry roles: filtering out private kernels hides their calls from this scan.
//! Missing roles disable detection for affected functions; an entirely empty context deliberately
//! produces no survivors.
//!
//! Composition and pruning happen in MIR lowering, not here. Role-aware validation in
//! `crate::validate` turns this scan into validation errors; bare structural validation alone does
//! not establish the invariant. A surviving `Kernel` symbol is not rejected just for having a role:
//! public entries remain launch symbols, and launch visibility is a separate fact. `Fragment` here
//! means a compute-composition fragment, not a graphics shader stage.
//!
//! Host functions are not scanned because their calls are the launch boundary. Function-ID and
//! definition callees are resolved against the program/context; closure and value callees are not
//! inspected, nor are runtime intrinsics. This is not a complete call resolver or replacement for
//! structural validation. Results retain traversal order and source spans, with no MIR mutation,
//! emitted diagnostics, file access, or process execution. Call-only consumers may use
//! [`first_surviving_fragment_call`] when leftover-symbol handling belongs to their own output
//! path.

use crate::validate::MirValidationError;
use crate::{
    MirCallee, MirDeviceContext, MirDeviceRole, MirFunction, MirFunctionId, MirProgram,
    MirStatementKind, MirTerminatorKind,
};
use radix_lexer::Span;

/// Stable diagnostic identifier shared by uncomposed device calls and leftover fragment symbols.
///
/// Despite its name, this also identifies kernel-to-kernel calls that survive composition; callers
/// distinguish the cases with the record's kind, not with a different issue string.
pub const NUCLEUM_FRAGMENT_SURVIVED: &str = "nucleum_fragment_survived";

/// The form of a device-composition violation, independent of target launch visibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FragmentSurvivorKind {
    /// A direct call from a device-role function to another device-role function. Includes
    /// kernel-to-kernel calls; it need not target a `Fragment` role specifically.
    Call,
    /// A stored function with the never-launchable `Fragment` composition role.
    Symbol,
}

/// One composition survivor in the supplied MIR program, not an emitted diagnostic.
///
/// A function can yield a symbol record and multiple call records; the scan does not deduplicate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FragmentSurvivor {
    /// Whether this record identifies an uncomposed call or a leftover fragment body.
    pub kind: FragmentSurvivorKind,
    /// Call statement/terminator span, or function span for a symbol; no file ID is included.
    pub span: Span,
    /// Containing caller for a call record, or leftover function for a symbol record.
    pub function: MirFunctionId,
}

impl FragmentSurvivor {
    /// Format a short diagnostic description using the program-local function ID.
    ///
    /// Call descriptions identify the caller, not the callee; no interner or source map is needed.
    #[must_use]
    pub fn describe(&self) -> String {
        match self.kind {
            FragmentSurvivorKind::Call => {
                format!("fragment call in f{}", self.function.0)
            }
            FragmentSurvivorKind::Symbol => {
                format!("standalone fragment symbol f{}", self.function.0)
            }
        }
    }
}

/// Collect leftover fragment symbols and direct device-to-device calls in program order.
///
/// Within each function, a symbol record comes first, then calls in block/statement order, with a
/// block's `TryCall` last. All stored blocks are scanned, even unreachable ones. Function and role
/// identities must belong to the same program; this function does not attach or validate them. An
/// empty context or a program with no detected survivors returns an empty vector. Absence of
/// records is only a proof for the roles and direct callee forms covered by this scan.
#[must_use]
pub fn surviving_nucleum_fragments(
    program: &MirProgram,
    device: &MirDeviceContext,
) -> Vec<FragmentSurvivor> {
    if !device.has_roles() {
        return Vec::new();
    }
    let mut survivors = Vec::new();
    for function in &program.functions {
        // A fragment body must disappear even if nothing calls it; reachability alone would miss
        // unused symbols that an emitter could still encounter in the stored function vector.
        if device.role_for_function(function) == Some(MirDeviceRole::Fragment) {
            survivors.push(FragmentSurvivor {
                kind: FragmentSurvivorKind::Symbol,
                span: function.span,
                function: function.id,
            });
        }
        collect_device_calls(function, program, device, &mut survivors);
    }
    survivors
}

/// Convert every result of [`surviving_nucleum_fragments`] into a validation error.
///
/// Preserves scan order and survivor spans, using [`NUCLEUM_FRAGMENT_SURVIVED`] as the issue for
/// both kinds. An empty vector means this role-aware scan found no violation; errors are returned
/// as data rather than printed, and unrelated MIR validity is not checked.
#[must_use]
pub fn reject_nucleum_fragment_survivors(
    program: &MirProgram,
    device: &MirDeviceContext,
) -> Vec<MirValidationError> {
    surviving_nucleum_fragments(program, device)
        .into_iter()
        .map(|survivor| {
            let message = match survivor.kind {
                FragmentSurvivorKind::Call => "nucleum fragment call survived composition",
                FragmentSurvivorKind::Symbol => "nucleum fragment symbol survived composition",
            };
            MirValidationError::with_issue(survivor.span, NUCLEUM_FRAGMENT_SURVIVED, message)
        })
        .collect()
}

/// Return the first direct device-to-device call reported by the shared scan, ignoring symbols.
///
/// `None` means no covered call remains, not that leftover fragment symbols are absent. Uses the
/// same roles and traversal order as [`surviving_nucleum_fragments`] and currently allocates its
/// complete result before selecting a call. Consumers wanting symbol rejection must use the full
/// scan or [`reject_nucleum_fragment_survivors`] instead.
#[must_use]
pub fn first_surviving_fragment_call(
    program: &MirProgram,
    device: &MirDeviceContext,
) -> Option<FragmentSurvivor> {
    surviving_nucleum_fragments(program, device)
        .into_iter()
        .find(|survivor| survivor.kind == FragmentSurvivorKind::Call)
}

/// Device calls inside one device function: `Call`/`TryCall` sites whose callee resolves to a
/// device function. Host functions are not scanned — their device calls are the launch boundary,
/// not survivors.
fn collect_device_calls(
    function: &MirFunction,
    program: &MirProgram,
    device: &MirDeviceContext,
    survivors: &mut Vec<FragmentSurvivor>,
) {
    // A host-to-device call is a legitimate launch. Only a device caller owes inlined composition.
    if !matches!(
        device.role_for_function(function),
        Some(MirDeviceRole::Kernel | MirDeviceRole::Fragment)
    ) {
        return;
    }
    for block in &function.blocks {
        for statement in &block.statements {
            if let MirStatementKind::Call { callee, .. } = &statement.kind
                && is_device_callee(callee, program, device)
            {
                survivors.push(FragmentSurvivor {
                    kind: FragmentSurvivorKind::Call,
                    span: statement.span,
                    function: function.id,
                });
            }
        }
        if let MirTerminatorKind::TryCall { callee, .. } = &block.terminator.kind
            && is_device_callee(callee, program, device)
        {
            survivors.push(FragmentSurvivor {
                kind: FragmentSurvivorKind::Call,
                span: block.terminator.span,
                function: function.id,
            });
        }
    }
}

/// Resolve the direct callee forms this invariant understands, without inspecting names.
///
/// A function ID requires a body in `program`. A definition can match a role directly, including an
/// external definition with no local body, or match any local function with that source and a
/// device role. Unresolved IDs, closures, and value callees return `false`; other validation owns
/// them.
fn is_device_callee(callee: &MirCallee, program: &MirProgram, device: &MirDeviceContext) -> bool {
    let role_of = |function: &MirFunction| device.role_for_function(function);
    match callee {
        MirCallee::Function(id) => program
            .functions
            .iter()
            .find(|function| function.id == *id)
            .is_some_and(|function| {
                matches!(
                    role_of(function),
                    Some(MirDeviceRole::Kernel | MirDeviceRole::Fragment)
                )
            }),
        MirCallee::Definition { source, .. } => {
            // A carried definition role is meaningful even without a local body, as with imports.
            // The body scan additionally covers explicit roles on concrete instances of a source.
            if matches!(
                device.role_for_def(*source),
                Some(MirDeviceRole::Kernel | MirDeviceRole::Fragment)
            ) {
                return true;
            }
            program.functions.iter().any(|function| {
                function.source == Some(*source)
                    && matches!(
                        role_of(function),
                        Some(MirDeviceRole::Kernel | MirDeviceRole::Fragment)
                    )
            })
        }
        MirCallee::Closure(_) | MirCallee::Value(_) => false,
    }
}

#[cfg(test)]
#[path = "fragments_test.rs"]
mod tests;
