//! Check device-call contexts and specialized signatures before MIR composition.
//!
//! Inputs are shape-finalized concrete functions with their monomorphization records, semantic
//! type arena, rebuilt layout table, source device roles, and explicit device-function metadata for synthetic closures and inferred kernel variants.
//! These tables must share the functions' identity namespaces. This pass reads them without
//! mutation and returns structured diagnostics whose primary spans are call sites and whose
//! optional secondary spans identify callee definitions. It does not instantiate templates,
//! alter the type arena, or splice function bodies; those operations live in `lower` and
//! `fragment_composition`.
//!
//! Kernel-to-kernel and supported device-helper calls receive signature, shape, layout, mode,
//! target-type, return, and effect checks. The current context matrix still rejects a fragment
//! calling a kernel-role function, device code calling host or manifest-bound stage functions,
//! and host or stage-bound code calling a device fragment. Host calls to kernels remain launch boundaries.
//! A compute stage or absent source definition alone does not establish device identity.
//!
//! This is an additional pre-composition check, not a replacement for general MIR validation.
//! Unresolved direct callees receive no signature checks, though explicit unmatched generic
//! calls can still be refused by source-role checks. Constants and projected places have no
//! inferred type here, and absent effect summaries do not imply an error. An empty diagnostic
//! vector therefore proves only the checks implemented here passed.
//! `lower::apply_device_form_lowering` rejects errors before `fragment_composition` rewrites
//! bodies and the caller validates the resulting MIR. This module does not emit diagnostics,
//! perform I/O, launch tools, or execute device code.

use handroll::{FxHashMap, FxHashSet};
use radix_diagnostics::DiagnosticArg;
use radix_hir::DefId;
use radix_lexer::Span;
use radix_mir::device::MirDeviceFunctionMetadataMap;
use radix_mir::{
    MirCallee, MirDeviceRole, MirFunction, MirFunctionId, MirFunctionIndex, MirFunctionOrigin,
    MirKernelShaderStage, MirLayoutTable, MirMonomorphization, MirOperand, MirParamMode, MirPlace,
    MirPlaceBase, MirStatementKind, MirTerminatorKind, MirType, MirValueId, type_contains_param,
};
use radix_semantic_core::{Primitive, Type, TypeId, TypeTable, arg_value};

/// Diagnostic issue for a call forbidden by the caller/callee role matrix.
/// Indirect calls from device code also use this issue when no direct callee can be checked.
/// An unmatched explicit specialization can carry it based on its source's role alone.
pub const ISSUE_CONTEXT: &str = "nucleum_fragment_context";
/// Diagnostic issue for specialized binding, shape, layout, argument, mode, target, return,
/// or effect failures; the diagnostic's `reason` selects the failed check.
pub const ISSUE_TYPE: &str = "nucleum_fragment_type";
/// Diagnostic issue when a `TryCall` to a text-error device callee has no matching caller channel.
/// Composition can retain a callee's error return inside the caller, so the caller must also
/// declare the direct primitive text error type recognized by this checker.
pub const ISSUE_THROW_CALLER: &str = "nucleum_fragment_throw_caller";

/// A call-context or specialization failure, without diagnostic rendering side effects.
///
/// Match the issue and named facts for diagnostic identity rather than [`Self::message`] prose.
/// The checker usually reports the first failed obligation per call and continues to other calls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FragmentInstantiationError {
    /// Catalog issue identifying a context, specialization, or caller error-channel failure.
    pub issue: &'static str,
    /// Failed obligation, such as `bindings`, `shape`, `argument`, or `caller_not_failable`.
    pub reason: &'static str,
    /// Primary span of the ordinary call statement or `TryCall` terminator.
    pub span: Span,
    /// Callee definition span, including a same-source body used only for role classification.
    /// `None` means no body supplied a location, not that the source's role was unknown.
    pub definition_span: Option<Span>,
    /// Named rendering facts: `caller` plus `expected`/`actual` when that check provides them.
    /// Missing facts and an empty vector are allowed by the diagnostic carrier.
    pub args: Vec<DiagnosticArg>,
}

impl FragmentInstantiationError {
    /// Render developer-facing English prose without emitting it or rendering source locations.
    /// Unknown issues or unrecognized type-check reasons fall back to `issue: reason`.
    #[must_use]
    pub fn message(&self) -> String {
        let rendered = match self.issue {
            ISSUE_CONTEXT => Some(nucleum_fragment_context_message(self.reason, &self.args)),
            ISSUE_TYPE => nucleum_fragment_type_message(self.reason, &self.args),
            ISSUE_THROW_CALLER => {
                Some("@ nucleum caller of a throwing kernel must declare the same `⇥ text` error channel".to_owned())
            }
            _ => None,
        };
        rendered.unwrap_or_else(|| format!("{}: {}", self.issue, self.reason))
    }
}

/// Message prose for this module's issues lives here; the semantic catalog
/// carries only the code and help text for them.
fn nucleum_fragment_context_message(reason: &str, args: &[DiagnosticArg]) -> String {
    let caller = arg_value(args, "caller");
    match (caller, reason) {
        (_, "entry_callee") => "@ nucleum fragment cannot call an @ nucleum entry",
        (_, "nested_dispatch") => "@ nucleum cannot call another @ nucleum entry",
        (Some("entry"), "graphics_stage") => {
            "@ nucleum cannot call a manifest-bound vertex or fragment stage"
        }
        (_, "graphics_stage") => {
            "@ nucleum fragment cannot call a manifest-bound vertex or fragment stage"
        }
        (Some("host"), "host_callable") => "host code cannot call an @ nucleum fragment",
        (Some("entry"), "host_callable") => {
            "@ nucleum cannot call a host function or other non-device-safe callable"
        }
        (_, "host_callable") => {
            "@ nucleum fragment cannot call a host function or other non-device-safe callable"
        }
        _ => "@ nucleum fragment call is not legal in this context",
    }
    .to_owned()
}

/// Format the first failing specialization check using optional expected/actual labels.
fn nucleum_fragment_type_message(reason: &str, args: &[DiagnosticArg]) -> Option<String> {
    let expected = arg_value(args, "expected");
    let actual = arg_value(args, "actual");
    Some(match (reason, expected, actual) {
        ("bindings", _, _) => {
            "@ nucleum fragment call has unsolved generic or magnitudo bindings".to_owned()
        }
        ("shape", Some(expected), Some(actual)) => {
            format!(
                "@ nucleum fragment call shape {actual} does not match specialized shape {expected}"
            )
        }
        ("shape", _, _) => {
            "@ nucleum fragment call does not satisfy the specialized shape constraints".to_owned()
        }
        ("layout", Some(expected), Some(actual)) => {
            format!(
                "@ nucleum fragment call layout {actual} does not match specialized layout {expected}"
            )
        }
        ("layout", _, _) => {
            "@ nucleum fragment call does not satisfy the specialized layout constraints".to_owned()
        }
        ("argument", Some(expected), Some(actual)) => {
            format!("@ nucleum fragment argument has type {actual}, expected {expected}")
        }
        ("argument", _, _) => {
            "@ nucleum fragment argument does not match the specialized signature".to_owned()
        }
        ("mode", Some(expected), Some(actual)) => {
            format!("@ nucleum fragment argument mode {actual} is not valid for {expected}")
        }
        ("mode", _, _) => {
            "@ nucleum fragment argument mode does not match the specialized signature".to_owned()
        }
        ("target", _, _) => {
            "@ nucleum fragment specialized types are not legal for the current device target"
                .to_owned()
        }
        ("return", Some(expected), Some(actual)) => {
            format!(
                "@ nucleum fragment returns {actual}, which does not fit caller type {expected}"
            )
        }
        ("return", _, _) => "@ nucleum fragment return does not fit the caller".to_owned(),
        ("effect", _, _) => {
            "@ nucleum fragment specialized effect summary does not fit the caller".to_owned()
        }
        _ => return None,
    })
}

/// Roles for call legality, not entry visibility or a guarantee of executable backend support.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RoleKind {
    /// A source kernel or inferred kernel entry/helper, including private compute helpers.
    Entry,
    /// A source fragment or inferred fragment-role helper, not a stage-bound graphics entry.
    Fragment,
    /// A source-less synthetic kernel closure: device-side for call checking
    /// (kernel callers and fragments compose it; host callers launch it),
    /// never a launch entry. Classified only through the explicit metadata
    /// carrier — never from `source: None`, a name, or the compute stage.
    SyntheticKernel,
    /// A manifest-bound vertex or fragment stage without a stronger source/metadata role.
    Graphics,
    /// No proven device identity; a compute stage alone still lands here.
    Ordinary,
}

impl RoleKind {
    /// Stable diagnostic label; stage-bound functions share the host-side label for call checking.
    fn caller_arg(self) -> &'static str {
        match self {
            Self::Entry => "entry",
            Self::Fragment => "fragment",
            Self::SyntheticKernel => "synthetic",
            Self::Graphics | Self::Ordinary => "host",
        }
    }
}

/// Check direct ordinary/failable calls involving device functions without changing the MIR.
///
/// Supply functions after specialization and shape finalization, with unique function IDs and
/// coherent function-local identities. All semantic `TypeId`s must address `types`; `layouts`
/// must have been built from that finalized arena. Monomorphization/source-role records and
/// device-origin `metadata` must use this program's IDs. Empty metadata is appropriate only
/// when source roles suffice: synthetic closures and inferred variants cannot be recognized
/// from a compute stage or an absent source definition. This function checks existing instances;
/// it never creates a missing specialization.
///
/// Kernel and synthetic-kernel callers may call any device role. Fragment callers may call
/// fragments or synthetic closures, but not kernel-role functions. Host/stage callers may
/// launch kernels or synthetic closures without signature checks here, but cannot call
/// fragments. Device callers cannot call host/stage functions or indirect targets.
///
/// `summaries` optionally adds the semantic device-effect allowlist check. `None`, an absent
/// source definition, or a missing summary row skips that additional check, but signature flags
/// still reject async/generator or incompatible error channels for checked device pairs. Lane
/// parameters are implicit iteration bindings and consume no call arguments. A `None`
/// destination discards the normal result and skips its destination-type comparison; it does
/// not skip parameter, target-type, or effect checks.
///
/// # Errors
/// Returns diagnostics in function/block traversal order, with statement calls before each
/// block's `TryCall` terminator. Usually only the first failing obligation per call is reported.
/// No diagnostics means the implemented context/signature checks passed, not that MIR is valid:
/// unresolved direct targets have no signature checks, though explicit unmatched specializations
/// can receive role-only diagnostics. Indirect device calls are rejected; projected places and
/// constants defer type checking to general validation, while still receiving mode checks.
/// The target-type allowlist is shallow for aggregate types and independent of any selected
/// backend. Run MIR validation on the result of subsequent composition before constructing a
/// validated-program token. A nonempty result rejects this pre-composition boundary; no input
/// has been modified.
///
/// # Panics
/// Invalid semantic type IDs can panic through arena indexing. Alias chains must be acyclic;
/// the local alias resolver recurses without a cycle guard.
#[must_use]
pub fn check_with_metadata(
    functions: &[MirFunction],
    monomorphizations: &[MirMonomorphization],
    layouts: &MirLayoutTable,
    types: &TypeTable,
    roles: &FxHashMap<DefId, MirDeviceRole>,
    metadata: &MirDeviceFunctionMetadataMap,
) -> Vec<FragmentInstantiationError> {
    check_with_inline_helpers(
        functions,
        monomorphizations,
        layouts,
        types,
        roles,
        metadata,
        &FxHashSet::default(),
    )
}

/// As `check_with_metadata`, with independently proved local callees reserved for KIR inlining.
/// This does not give these callees a fragment/launch role or change the host call graph.
pub fn check_with_inline_helpers(
    functions: &[MirFunction],
    monomorphizations: &[MirMonomorphization],
    layouts: &MirLayoutTable,
    types: &TypeTable,
    roles: &FxHashMap<DefId, MirDeviceRole>,
    metadata: &MirDeviceFunctionMetadataMap,
    inline_helpers: &FxHashSet<DefId>,
) -> Vec<FragmentInstantiationError> {
    let mut functions_by_source = FxHashMap::default();
    let mut value_types = FxHashMap::default();
    for function in functions {
        if let Some(source) = function.source {
            functions_by_source.entry(source).or_insert(function);
        }
        // Value IDs are function-local, so the same numeric ID in two callers can carry
        // unrelated types. Collect types without using block order as a dominance proof;
        // general MIR validation still checks whether each use is available in its block.
        for block in &function.blocks {
            for statement in &block.statements {
                if let MirStatementKind::Assign { value, .. } = &statement.kind {
                    value_types
                        .entry((function.id, value.id))
                        .or_insert(value.ty);
                }
            }
        }
    }
    let mut checker = InstantiationChecker {
        functions,
        function_index: MirFunctionIndex::for_functions(functions),
        functions_by_source,
        value_types,
        monomorphizations,
        layouts,
        types,
        roles,
        metadata,
        inline_helpers,
        errors: Vec::new(),
    };
    checker.check_program();
    checker.errors
}

/// Read-only call environment and accumulated diagnostics for one check invocation.
/// Source lookup retains the first function for a definition; value lookup is function-scoped
/// and retains the first assignment type for each value ID. Neither lookup proves dominance.
struct InstantiationChecker<'a> {
    functions: &'a [MirFunction],
    function_index: MirFunctionIndex,
    functions_by_source: FxHashMap<DefId, &'a MirFunction>,
    value_types: FxHashMap<(MirFunctionId, MirValueId), MirType>,
    monomorphizations: &'a [MirMonomorphization],
    layouts: &'a MirLayoutTable,
    types: &'a TypeTable,
    roles: &'a FxHashMap<DefId, MirDeviceRole>,
    metadata: &'a MirDeviceFunctionMetadataMap,
    inline_helpers: &'a FxHashSet<DefId>,
    errors: Vec<FragmentInstantiationError>,
}

impl<'a> InstantiationChecker<'a> {
    /// Visit only ordinary Call statements and `TryCall` terminators, not runtime intrinsics,
    /// optional-chain calls, or captured intrinsic statement bodies. General validation owns
    /// those representations; this pass does not descend into them.
    fn check_program(&mut self) {
        for function in self.functions {
            let caller = self.role_of_function(function);
            for block in &function.blocks {
                for stmt in &block.statements {
                    if let MirStatementKind::Call {
                        callee,
                        args,
                        destination,
                    } = &stmt.kind
                    {
                        self.check_call(
                            caller,
                            function,
                            callee,
                            args,
                            destination.as_ref(),
                            false,
                            stmt.span,
                        );
                    }
                }
                if let MirTerminatorKind::TryCall {
                    callee,
                    args,
                    destination,
                    ..
                } = &block.terminator.kind
                {
                    self.check_call(
                        caller,
                        function,
                        callee,
                        args,
                        destination.as_ref(),
                        true,
                        block.terminator.span,
                    );
                }
            }
        }
    }

    /// Resolve and classify first: host launch boundaries deliberately bypass specialization
    /// checks here, while a device-side indirect call has no checkable concrete signature.
    fn check_call(
        &mut self,
        caller: RoleKind,
        caller_fn: &'a MirFunction,
        target: &MirCallee,
        args: &[MirOperand],
        destination: Option<&MirPlace>,
        failable: bool,
        span: Span,
    ) {
        let Some((callee_id, callee_role, definition_span)) = self.resolve_callee(target) else {
            // Missing specialization is not permission to check a different instance's
            // signature. Source-role facts remain usable for context refusals, however.
            if let Some((callee_role, definition_span)) =
                self.uninstantiated_definition_role(target)
            {
                self.check_uninstantiated_role(caller, callee_role, span, definition_span);
            } else if matches!(
                caller,
                RoleKind::Entry | RoleKind::Fragment | RoleKind::SyntheticKernel
            ) && matches!(target, MirCallee::Closure(_) | MirCallee::Value(_))
            {
                self.context(caller, "host_callable", span, None);
            }
            return;
        };
        match (caller, callee_role) {
            // Supported device pairs need typed instantiation, not a launch: composition
            // removes the call. The separate fragment-to-entry row below remains forbidden.
            // Synthetic kernels use explicit origin metadata and can participate on either
            // side; a host call to one falls through as a launch boundary.
            (RoleKind::Entry, RoleKind::Entry)
            | (
                RoleKind::Entry | RoleKind::Fragment | RoleKind::SyntheticKernel,
                RoleKind::Fragment,
            )
            | (RoleKind::Entry | RoleKind::Fragment, RoleKind::SyntheticKernel)
            | (RoleKind::SyntheticKernel, RoleKind::Entry | RoleKind::SyntheticKernel) => {
                self.check_instantiation(
                    caller,
                    caller_fn,
                    target,
                    callee_id,
                    args,
                    destination,
                    failable,
                    span,
                );
            }
            (RoleKind::Fragment, RoleKind::Entry) => {
                self.context(caller, "entry_callee", span, Some(definition_span));
            }
            (
                RoleKind::Entry | RoleKind::Fragment | RoleKind::SyntheticKernel,
                RoleKind::Graphics,
            ) => {
                self.context(caller, "graphics_stage", span, Some(definition_span));
            }
            (
                RoleKind::Entry | RoleKind::Fragment | RoleKind::SyntheticKernel,
                RoleKind::Ordinary,
            ) if self.function_by_id(callee_id).is_some_and(|callee| {
                callee
                    .source
                    .is_some_and(|source| self.inline_helpers.contains(&source))
                    && !callee.is_async
                    && !callee.is_generator
                    && callee.error_ty.is_none()
                    && callee
                        .params
                        .iter()
                        .all(|param| param.mode == MirParamMode::Owned)
            }) =>
            {
                self.check_instantiation(
                    caller,
                    caller_fn,
                    target,
                    callee_id,
                    args,
                    destination,
                    failable,
                    span,
                );
            }
            (RoleKind::Ordinary | RoleKind::Graphics, RoleKind::Fragment)
            | (
                RoleKind::Entry | RoleKind::Fragment | RoleKind::SyntheticKernel,
                RoleKind::Ordinary,
            ) => {
                self.context(caller, "host_callable", span, Some(definition_span));
            }
            _ => {}
        }
    }

    /// Check in diagnostic-priority order, stopping at the first failed obligation for this call.
    /// Solved bindings must precede layout/type inspection because those checks need concrete
    /// signatures. More specific shape/layout failures precede generic argument mismatches.
    fn check_instantiation(
        &mut self,
        caller: RoleKind,
        caller_fn: &'a MirFunction,
        target: &MirCallee,
        callee_id: MirFunctionId,
        args: &[MirOperand],
        destination: Option<&MirPlace>,
        failable: bool,
        span: Span,
    ) {
        let Some(sig) = self.function_by_id(callee_id) else {
            return;
        };
        let definition_span = Some(sig.span);
        if !self.bindings_solved(target, sig) {
            self.ty(caller, "bindings", span, definition_span, None, None);
            return;
        }
        if let Some((expected, actual)) = self.shape_mismatch(caller_fn, sig, args) {
            self.ty(
                caller,
                "shape",
                span,
                definition_span,
                Some(&expected),
                Some(&actual),
            );
            return;
        }
        if let Some((expected, actual)) = self.layout_mismatch(caller_fn, sig, args) {
            self.ty(
                caller,
                "layout",
                span,
                definition_span,
                Some(&expected),
                Some(&actual),
            );
            return;
        }
        // Shape/layout checks intentionally precede arity diagnostics, but must use the
        // identical lane-filtered parameter list or a lane would shift every argument pair.
        let callable_params = sig
            .params
            .iter()
            .filter(|param| is_callable_param(param))
            .collect::<Vec<_>>();
        if args.len() != callable_params.len() {
            self.ty(
                caller,
                "argument",
                span,
                definition_span,
                Some(&callable_params.len().to_string()),
                Some(&args.len().to_string()),
            );
            return;
        }
        for (param, arg) in callable_params.iter().zip(args.iter()) {
            if let Some(actual) = self.operand_ty(caller_fn, arg)
                && !self.types_fit(param.ty, actual)
            {
                let expected = self.type_label(param.ty);
                let actual = self.type_label(actual);
                self.ty(
                    caller,
                    "argument",
                    span,
                    definition_span,
                    Some(&expected),
                    Some(&actual),
                );
                return;
            }
            if !Self::mode_legal(param.mode, arg) {
                self.ty(
                    caller,
                    "mode",
                    span,
                    definition_span,
                    Some(mode_label(param.mode)),
                    Some(operand_mode_label(arg)),
                );
                return;
            }
        }
        if let Some(illegal) = self.target_illegal_type(sig) {
            self.ty(
                caller,
                "target",
                span,
                definition_span,
                None,
                Some(&illegal),
            );
            return;
        }
        if let Some(dest) = destination
            && let Some(expected_ty) = Self::place_ty(caller_fn, dest)
            && !self.types_fit(expected_ty, sig.return_ty)
        {
            let expected = self.type_label(expected_ty);
            let actual = self.type_label(sig.return_ty);
            self.ty(
                caller,
                "return",
                span,
                definition_span,
                Some(&expected),
                Some(&actual),
            );
            return;
        }
        if failable && throws_text(self.types, sig) {
            // A composed error return can become the caller's own throw site, so even a
            // locally handled TryCall requires the caller's text error channel here.
            if !throws_text(self.types, caller_fn) {
                self.errors.push(FragmentInstantiationError {
                    issue: ISSUE_THROW_CALLER,
                    reason: "caller_not_failable",
                    span,
                    definition_span,
                    args: vec![DiagnosticArg::new("caller", caller.caller_arg())],
                });
            } else if !self.signature_fits(sig, true) {
                self.ty(caller, "effect", span, definition_span, None, None);
            }
            return;
        }
        if failable || !self.signature_fits(sig, false) {
            self.ty(caller, "effect", span, definition_span, None, None);
        }
    }

    /// Require no generic occurrences in the signature within `type_contains_param`'s coverage
    /// and, for generic definitions, a matching monomorphization record. Nominal fields and
    /// inference holes are not independently proved concrete by that helper. Callee resolution
    /// already selected the candidate instance; this check does not independently compare a
    /// complete type/shape argument key.
    fn bindings_solved(&self, callee: &MirCallee, sig: &MirFunction) -> bool {
        if signature_has_unsolved_params(self.types, sig) {
            return false;
        }
        match callee {
            MirCallee::Definition { source, type_args } => {
                if !type_args.is_empty() {
                    return self
                        .monomorphizations
                        .iter()
                        .any(|mono| mono.key.source == *source && mono.function == sig.id);
                }
                !self
                    .monomorphizations
                    .iter()
                    .any(|mono| mono.key.source == *source)
                    || self
                        .monomorphizations
                        .iter()
                        .any(|mono| mono.function == sig.id)
            }
            MirCallee::Function(_) => true,
            MirCallee::Closure(_) | MirCallee::Value(_) => false,
        }
    }

    /// Compare same-kind tensor/vector/matrix/sparse shapes by semantic index equality,
    /// not numerical `IndexId` equality. Unknown operand types are deferred, not defaulted.
    fn shape_mismatch(
        &self,
        caller_fn: &MirFunction,
        sig: &MirFunction,
        args: &[MirOperand],
    ) -> Option<(String, String)> {
        for (param, arg) in sig
            .params
            .iter()
            .filter(|param| is_callable_param(param))
            .zip(args.iter())
        {
            let Some(actual) = self.operand_ty(caller_fn, arg) else {
                continue;
            };
            if let Some((expected, got)) = self.tensor_shape_pair(param.ty, actual)
                && !self.types.index_equals(expected, got)
            {
                return Some((format!("{expected:?}"), format!("{got:?}")));
            }
        }
        None
    }

    /// Compare physical layout kinds only for recognized device-array parameter types.
    /// Only `MirLayoutKind` equality is tested, not equality of layout-row identities or every
    /// layout property. A missing expected layout ends this search with no mismatch and is
    /// rejected by target checking; a missing actual layout is a mismatch once the expected
    /// layout is known.
    fn layout_mismatch(
        &self,
        caller_fn: &MirFunction,
        sig: &MirFunction,
        args: &[MirOperand],
    ) -> Option<(String, String)> {
        for (param, arg) in sig
            .params
            .iter()
            .filter(|param| is_callable_param(param))
            .zip(args.iter())
        {
            if !self.needs_device_layout(param.ty) {
                continue;
            }
            let Some(actual) = self.operand_ty(caller_fn, arg) else {
                continue;
            };
            let expected_layout = self.layouts.layout_for_type(param.ty).ok()?;
            let Ok(actual_layout) = self.layouts.layout_for_type(actual) else {
                return Some((format!("{:?}", expected_layout.kind), "missing".to_owned()));
            };
            if expected_layout.kind != actual_layout.kind {
                return Some((
                    format!("{:?}", expected_layout.kind),
                    format!("{:?}", actual_layout.kind),
                ));
            }
        }
        None
    }

    /// Return the first unsafe parameter/return label, also requiring parameter array layouts.
    /// Includes lane parameters, unlike argument pairing. Return layouts, the error type, and
    /// recursive aggregate field/element safety are not checked here; error-channel legality
    /// is handled by the effect checks. No target selector is supplied to this allowlist.
    fn target_illegal_type(&self, sig: &MirFunction) -> Option<String> {
        for param in &sig.params {
            if !self.is_device_safe_type(param.ty) {
                return Some(self.type_label(param.ty));
            }
            if self.needs_device_layout(param.ty) && self.layouts.layout_for_type(param.ty).is_err()
            {
                return Some(self.type_label(param.ty));
            }
        }
        if !self.is_device_safe_type(sig.return_ty) {
            return Some(self.type_label(sig.return_ty));
        }
        None
    }

    /// Enforce async/generator and error-channel restrictions retained by the call signature.
    fn signature_fits(&self, sig: &MirFunction, allow_text_throw: bool) -> bool {
        (sig.error_ty.is_none() || (allow_text_throw && throws_text(self.types, sig)))
            && !sig.is_async
            && !sig.is_generator
    }

    /// Classify an explicit definition even when its requested specialization was
    /// not instantiated. The source body is consulted only for its role and
    /// definition location, never as a substitute signature.
    fn uninstantiated_definition_role(
        &self,
        callee: &MirCallee,
    ) -> Option<(RoleKind, Option<Span>)> {
        let MirCallee::Definition { source, type_args } = callee else {
            return None;
        };
        if type_args.is_empty() {
            return None;
        }
        if let Some(function) = self.functions_by_source.get(source) {
            return Some((self.role_of_function(function), Some(function.span)));
        }
        let role = match self.roles.get(source)? {
            MirDeviceRole::Kernel => RoleKind::Entry,
            MirDeviceRole::Fragment => RoleKind::Fragment,
        };
        Some((role, None))
    }

    /// Apply role-only prohibitions when an explicit specialization is absent.
    /// Signature obligations require the exact requested instance and are not
    /// inferred from a different same-source body.
    fn check_uninstantiated_role(
        &mut self,
        caller: RoleKind,
        target_role: RoleKind,
        span: Span,
        definition_span: Option<Span>,
    ) {
        let reason = match (caller, target_role) {
            (RoleKind::Fragment, RoleKind::Entry) => Some("entry_callee"),
            (
                RoleKind::Entry | RoleKind::Fragment | RoleKind::SyntheticKernel,
                RoleKind::Graphics,
            ) => Some("graphics_stage"),
            (RoleKind::Ordinary | RoleKind::Graphics, RoleKind::Fragment)
            | (
                RoleKind::Entry | RoleKind::Fragment | RoleKind::SyntheticKernel,
                RoleKind::Ordinary,
            ) => Some("host_callable"),
            _ => None,
        };
        if let Some(reason) = reason {
            self.context(caller, reason, span, definition_span);
        }
    }

    /// Prefer the first source/type-argument monomorphization, then the first same-source body.
    /// As in composition's resolver, the same-source fallback applies only to a callee without
    /// explicit type arguments: explicit arguments that match no monomorphization are unresolved,
    /// never a different same-source specialization. Shape arguments are not compared.
    /// `None` means unresolved or indirect, not a host role.
    fn resolve_callee(&self, callee: &MirCallee) -> Option<(MirFunctionId, RoleKind, Span)> {
        let function = match callee {
            MirCallee::Function(id) => self.function_by_id(*id)?,
            MirCallee::Definition { source, type_args } => self
                .monomorphizations
                .iter()
                .find(|mono| {
                    mono.key.source == *source
                        && (type_args.is_empty() || &mono.key.type_args == type_args)
                })
                .and_then(|mono| self.function_by_id(mono.function))
                .or_else(|| {
                    // Only a callee without explicit type args names its source
                    // plainly; explicit args that match no monomorphization are
                    // unresolved, never an arbitrary same-source body.
                    if !type_args.is_empty() {
                        return None;
                    }
                    self.functions_by_source.get(source).copied()
                })?,
            MirCallee::Closure(_) | MirCallee::Value(_) => return None,
        };
        Some((function.id, self.role_of_function(function), function.span))
    }

    /// Recognize inferred entries before source roles, then synthetic closures and inferred
    /// helpers. Source roles override the latter two origins; inferred helpers use the row's
    /// role. Keep this device classification aligned with `fragment_composition::role_of`.
    /// Only when no device identity was established do vertex/fragment shader stages select
    /// Graphics; a compute stage alone remains Ordinary.
    fn role_of_function(&self, function: &MirFunction) -> RoleKind {
        if self
            .metadata
            .get(&function.id)
            .is_some_and(|row| row.origin == MirFunctionOrigin::InferredKernelEntry)
        {
            return RoleKind::Entry;
        }
        if let Some(source) = function.source {
            match self.roles.get(&source) {
                Some(MirDeviceRole::Kernel) => return RoleKind::Entry,
                Some(MirDeviceRole::Fragment) => return RoleKind::Fragment,
                None => {}
            }
        }
        if self
            .metadata
            .get(&function.id)
            .is_some_and(|metadata| metadata.origin == MirFunctionOrigin::KernelCallBody)
        {
            return RoleKind::Fragment;
        }
        // Require explicit origin evidence for a synthetic closure. An absent source or compute
        // stage is not evidence, and inferred helpers below have their own role-bearing origin.
        if self
            .metadata
            .get(&function.id)
            .is_some_and(|metadata| metadata.origin == MirFunctionOrigin::SyntheticKernelClosure)
        {
            return RoleKind::SyntheticKernel;
        }
        if self
            .metadata
            .get(&function.id)
            .is_some_and(|metadata| metadata.origin == MirFunctionOrigin::InferredKernelHelper)
        {
            return if self
                .metadata
                .get(&function.id)
                .is_some_and(|row| row.role == MirDeviceRole::Kernel)
            {
                RoleKind::Entry
            } else {
                RoleKind::Fragment
            };
        }
        match function.shader_stage {
            Some(MirKernelShaderStage::Fragment | MirKernelShaderStage::Vertex) => {
                RoleKind::Graphics
            }
            Some(MirKernelShaderStage::Compute) | None => RoleKind::Ordinary,
        }
    }

    /// Resolve a program-scoped function ID using the index built for this immutable slice;
    /// an unknown ID returns `None` rather than becoming a host-function classification.
    fn function_by_id(&self, id: MirFunctionId) -> Option<&'a MirFunction> {
        self.function_index.function(self.functions, id)
    }

    /// Recover types only where this checker has semantic evidence. Constants and projected
    /// places return `None` and skip specialized type comparisons, not mode checks.
    fn operand_ty(&self, function: &MirFunction, operand: &MirOperand) -> Option<MirType> {
        match operand {
            MirOperand::Place(place) => Self::place_ty(function, place),
            MirOperand::Temp(id) => function.temp_ty(*id),
            MirOperand::Value(id) => self.value_types.get(&(function.id, *id)).copied(),
            MirOperand::Constant(_) => None,
        }
    }

    /// Type of a projection-free place. A projected place (`v[0]`, `p.axis`,
    /// `t[i]`) has the type of its projection result, not of its base; this
    /// checker carries no field-type or element-type table, so it answers
    /// `None` (skip the check) and leaves projected places to MIR validation,
    /// which types every projection (`validate_place`) and checks call
    /// arguments against the callee signature.
    fn place_ty(function: &MirFunction, place: &MirPlace) -> Option<MirType> {
        if !place.projections.is_empty() {
            return None;
        }
        match place.base {
            MirPlaceBase::Local(id) => function
                .params
                .iter()
                .find(|param| param.local == id)
                .map(|param| param.ty)
                .or_else(|| {
                    function
                        .locals
                        .iter()
                        .find(|local| local.id == id)
                        .map(|local| local.ty)
                }),
            MirPlaceBase::Temp(id) => function.temp_ty(id),
        }
    }

    /// Compare semantic identities after alias expansion; layout equality is a separate check.
    fn types_fit(&self, expected: MirType, actual: MirType) -> bool {
        self.types.equals(
            resolve_ty(self.types, expected.semantic_id()),
            resolve_ty(self.types, actual.semantic_id()),
        )
    }

    /// Expose shape indices only for matching outer array kinds; kind/type mismatches belong
    /// to the later argument comparison rather than being mislabeled as shape errors.
    fn tensor_shape_pair(
        &self,
        expected: MirType,
        actual: MirType,
    ) -> Option<(radix_semantic_core::IndexId, radix_semantic_core::IndexId)> {
        match (
            self.types
                .get(resolve_ty(self.types, expected.semantic_id())),
            self.types.get(resolve_ty(self.types, actual.semantic_id())),
        ) {
            (Type::Tensor(_, expected_shape), Type::Tensor(_, actual_shape))
            | (Type::Vector(_, expected_shape), Type::Vector(_, actual_shape))
            | (Type::Matrix(_, expected_shape), Type::Matrix(_, actual_shape))
            | (Type::Sparse(_, expected_shape), Type::Sparse(_, actual_shape)) => {
                Some((*expected_shape, *actual_shape))
            }
            _ => None,
        }
    }

    /// Select outer array kinds that require layout evidence after alias expansion.
    /// Applied wrappers are not peeled here, unlike the outer-type safety allowlist.
    fn needs_device_layout(&self, ty: MirType) -> bool {
        matches!(
            self.types.get(resolve_ty(self.types, ty.semantic_id())),
            Type::Tensor(_, _) | Type::Vector(_, _) | Type::Matrix(_, _) | Type::Sparse(_, _)
        )
    }

    fn is_device_safe_type(&self, ty: MirType) -> bool {
        is_device_safe_type(self.types, ty.semantic_id())
    }

    fn type_label(&self, ty: MirType) -> String {
        type_label(self.types, ty.semantic_id())
    }

    /// Enforce only addressability: borrow/move modes require a Place operand.
    /// Mutability, ownership, and projection validity are not established by this predicate.
    fn mode_legal(expected: MirParamMode, arg: &MirOperand) -> bool {
        match expected {
            MirParamMode::Owned | MirParamMode::Lane | MirParamMode::LaneInherited => true,
            MirParamMode::Ref | MirParamMode::MutRef | MirParamMode::Move => {
                matches!(arg, MirOperand::Place(_))
            }
        }
    }

    /// Keep context refusals structured even when no callee definition span can be recovered.
    fn context(
        &mut self,
        caller: RoleKind,
        reason: &'static str,
        span: Span,
        definition_span: Option<Span>,
    ) {
        self.errors.push(FragmentInstantiationError {
            issue: ISSUE_CONTEXT,
            reason,
            span,
            definition_span,
            args: vec![DiagnosticArg::new("caller", caller.caller_arg())],
        });
    }

    /// Attach only facts established by the failing check; absent labels are not invented types.
    fn ty(
        &mut self,
        caller: RoleKind,
        reason: &'static str,
        span: Span,
        definition_span: Option<Span>,
        expected: Option<&str>,
        actual: Option<&str>,
    ) {
        let mut args = vec![DiagnosticArg::new("caller", caller.caller_arg())];
        if let Some(expected) = expected {
            args.push(DiagnosticArg::new("expected", expected));
        }
        if let Some(actual) = actual {
            args.push(DiagnosticArg::new("actual", actual));
        }
        self.errors.push(FragmentInstantiationError {
            issue: ISSUE_TYPE,
            reason,
            span,
            definition_span,
            args,
        });
    }
}

/// Whether the call argument list covers `param`. Lane bindings are filled by
/// the enclosing iteration, not by call arguments, so shape, layout, and
/// argument-count checks must all skip them identically.
fn is_callable_param(param: &radix_mir::MirParam) -> bool {
    !matches!(param.mode, MirParamMode::Lane | MirParamMode::LaneInherited)
}

/// Whether the declared error type is directly primitive text, without alias expansion.
/// This is the only error channel admitted by this checker's throwing-call path.
fn throws_text(types: &TypeTable, function: &MirFunction) -> bool {
    function.error_ty.is_some_and(|ty| {
        matches!(
            types.get(ty.semantic_id()),
            Type::Primitive(Primitive::String)
        )
    })
}

/// Inspect parameter, normal-return, and optional error types for remaining generic occurrences.
/// The shared `type_contains_param` helper also examines shape expressions, but does not expand
/// nominal fields or treat inference holes as generic parameters. False is not a new typecheck.
fn signature_has_unsolved_params(types: &TypeTable, sig: &MirFunction) -> bool {
    sig.params
        .iter()
        .any(|param| type_contains_param(types, param.ty.semantic_id()))
        || type_contains_param(types, sig.return_ty.semantic_id())
        || sig
            .error_ty
            .is_some_and(|ty| type_contains_param(types, ty.semantic_id()))
}

/// Follow aliases for semantic comparisons; the supplied analyzed arena must have valid IDs
/// and acyclic alias chains because this recursive helper has no independent cycle detection.
fn resolve_ty(types: &TypeTable, ty: TypeId) -> TypeId {
    match types.get(ty) {
        Type::Alias(_, inner) => resolve_ty(types, *inner),
        _ => ty,
    }
}

/// A shallow outer-type allowlist, not a recursive proof of aggregate payload safety.
/// Applied types delegate to their base, but struct fields and array/atomic elements are not
/// visited here. Other semantic and backend checks must establish their suitability.
fn is_device_safe_type(types: &TypeTable, ty: TypeId) -> bool {
    match types.get(resolve_ty(types, ty)) {
        // Exclude the listed host-oriented carriers. Other primitive variants pass this
        // outer-type check without a separate width or representation test.
        Type::Primitive(
            Primitive::String | Primitive::Ascii | Primitive::Bytes | Primitive::Unknown,
        ) => false,
        Type::Primitive(_)
        | Type::SizedNumeric(_, _)
        | Type::Bits(_)
        | Type::ModularWord(_)
        | Type::SizedInstant(_)
        | Type::Tensor(_, _)
        | Type::Vector(_, _)
        | Type::Matrix(_, _)
        | Type::Sparse(_, _)
        | Type::Atomic(_)
        | Type::Struct(_) => true,
        Type::Applied(inner, _) => is_device_safe_type(types, *inner),
        // Reject unenumerated outer kinds rather than guessing a device representation for
        // parameters, inference holes, references, cursors, or promises.
        _ => false,
    }
}

/// Produce explanatory diagnostic/debug labels, not canonical source spellings or lookup keys.
fn type_label(types: &TypeTable, ty: TypeId) -> String {
    match types.get(resolve_ty(types, ty)) {
        Type::Primitive(prim) => format!("{prim:?}"),
        Type::SizedNumeric(prim, width) => format!("{prim:?}<{width:?}>"),
        Type::Tensor(elem, shape) => format!("tensor<{}, {shape:?}>", type_label(types, *elem)),
        Type::Vector(elem, shape) => format!("vector<{}, {shape:?}>", type_label(types, *elem)),
        Type::Matrix(elem, shape) => format!("matrix<{}, {shape:?}>", type_label(types, *elem)),
        Type::Param(name) => format!("param#{name:?}"),
        Type::Infer(var) => format!("infer#{var:?}"),
        other => format!("{other:?}"),
    }
}

/// Use stable parameter-mode labels in diagnostic arguments; lane variants share one label.
fn mode_label(mode: MirParamMode) -> &'static str {
    match mode {
        MirParamMode::Owned => "owned",
        MirParamMode::Ref => "de",
        MirParamMode::MutRef => "in",
        MirParamMode::Move => "ex",
        MirParamMode::Lane | MirParamMode::LaneInherited => "lane",
    }
}

/// Explain the addressability distinction used by `mode_legal`, not the operand's value type.
fn operand_mode_label(arg: &MirOperand) -> &'static str {
    match arg {
        MirOperand::Place(_) => "place",
        MirOperand::Temp(_) | MirOperand::Value(_) | MirOperand::Constant(_) => "value",
    }
}
