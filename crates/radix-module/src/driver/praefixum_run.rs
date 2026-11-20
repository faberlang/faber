//! Bounded MIR execution for one analyzed `praefixum` initializer.
//!
//! `praefixum` supplies a semantically admitted site in dependency order. This adapter builds a
//! synthetic zero-argument function, filters unrelated functions and pending initializers from
//! a temporary HIR view, and lowers through the analyzed application view to validated MIR.
//! The local path restores the original items and entry after success or a returned error;
//! panics outside the guarded runner call are not covered by that restoration. The package
//! path instead supplies already-linked validated MIR to `run_linked_function`. Its returned
//! value still uses the linked program's identity namespaces; translating it for installation
//! is the package caller's responsibility.
//!
//! Execution uses a buffered host and a fixed basic-block visit budget, not a wall-clock limit
//! or a purity sandbox. The adapter itself launches no toolchain; unchecked code can still
//! reach native host effects through the runner. The adapter temporarily replaces
//! the process-wide panic hook to suppress abort output and catches unwinding from execution;
//! callers must coordinate hook changes if other threads use the process concurrently.
//! Lowering, missing results, traps, raised values, and budget exhaustion become site-local
//! semantic errors. Structural MIR validation is not proof that an arbitrary supplied root is
//! a pure, host-evaluable initializer. Value-to-HIR conversion and initializer replacement live
//! in `praefixum_literal` and `praefixum`, not in this execution layer.

use super::evaluation::{PRAEFIXUM_STEP_BUDGET, invalid, with_initializer_mut};
use crate::driver::AnalyzedModule;
use crate::mir::{MirFunctionId, MirLoweringOptions, ValidatedMir, lower_analyzed_unit};
use crate::semantic::{self, SemanticError};
use handroll::FxHashSet;
use radix_hir::visit::{HirVisitor, walk_local};
use radix_hir::{DefId, HirExpressionKind, HirFunction, HirItem, HirItemKind, HirLocal};
use radix_lexer::Span;
use radix_mir_interpreter::{BufferHost, EvaluationFailure, RunnerError, Value, evaluate_function};
use radix_syntax::CallablePosture;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Temporary definition identity reserved for the synthetic evaluation function.
///
/// The scratch HIR must not contain another definition with this ID. MIR lookup uses the
/// function's `source` identity rather than assuming its position or MIR function ID.
pub(super) const EVALUATION_DEF_ID: DefId = DefId(0x3FFF_FF00);

/// Evaluate one module-local site without replacing its initializer.
///
/// Restores the original item vector and entry on both success and returned error; interning
/// the synthetic name persists. This is not an unwind guard for panics outside execution.
///
/// # Errors
///
/// Returns a site-local error for a missing/non-block initializer or a lowering/runner failure.
/// A successful result has not yet been checked for literal reconstruction at the site's type.
///
/// # Panics
///
/// Invalid arena references, exhaustion of synthetic HIR ID space with overflow checks enabled,
/// or a panic in scratch construction/lowering can propagate. Only runner execution is caught.
pub(super) fn run_site(unit: &mut AnalyzedModule, def_id: DefId, span: Span) -> Result<Value, SemanticError> {
    let items = evaluation_items(unit, def_id, span)?;
    let saved_items = std::mem::replace(&mut unit.hir.items, items);
    let saved_entry = unit.hir.entry.take();
    let result = lower_and_run(unit, span);
    unit.hir.items = saved_items;
    unit.hir.entry = saved_entry;
    result
}

/// The items a module holds while the body of `def_id` is evaluated: the
/// synthetic function (`EVALUATION_DEF_ID`), the functions it reaches, and
/// every declaration. The caller installs them in place of `unit.hir.items`
/// and drops the entry; `unit` itself is not changed except for interning the
/// synthetic function's name. Reachability and all IDs are module-local. This is a lowering
/// projection, not a newly analyzed module: semantic tables are reused without rebuilding them.
/// Dependencies must already be evaluated; the filtered view is unsuitable for ordinary
/// whole-module emission. Structs retain methods unless they hold a pending local site and
/// are unreachable; other declarations are kept, except pending module constants.
///
/// # Errors
///
/// Returns `praefixum_unsupported` if the site is absent or is not a block-form initializer.
pub(super) fn evaluation_items(
    unit: &mut AnalyzedModule,
    def_id: DefId,
    span: Span,
) -> Result<Vec<HirItem>, SemanticError> {
    let (function, id) = evaluation_function(unit, def_id, span)?;
    let reached = semantic::passes::praefixum::reached_functions(&unit.hir, &unit.types, def_id);
    // Lower only what the body needs: the synthetic function, the functions
    // it reaches, and every declaration. Statics still awaiting evaluation
    // are unread by this body (dependency order) and would not lower.
    Ok(unit
        .hir
        .items
        .iter()
        .filter(|item| match &item.kind {
            HirItemKind::Function(_) => reached.contains(&item.def_id),
            HirItemKind::Constant(konst) => !matches!(konst.value.kind, HirExpressionKind::Praefixum(_)),
            _ => true,
        })
        .map(|item| runnable_item(item, &reached))
        .chain(std::iter::once(HirItem {
            id,
            def_id: EVALUATION_DEF_ID,
            annotations: Vec::new(),
            kind: HirItemKind::Function(Box::new(function)),
            span,
        }))
        .collect())
}

/// An item with the methods the evaluation cannot lower removed: a method
/// that still holds an unevaluated local `praefixum` and is not reached by the
/// body (a reached method's sites were evaluated first, in dependency order).
fn runnable_item(item: &HirItem, reached: &FxHashSet<DefId>) -> HirItem {
    let mut item = item.clone();
    if let HirItemKind::Struct(strukt) = &mut item.kind {
        strukt
            .methods
            .retain(|method| reached.contains(&method.def_id) || !holds_praefixum(&method.func));
    }
    item
}

/// Whether a function body still contains a `praefixum` local initializer.
/// The walk includes nested local bodies; it does not follow calls into other functions.
fn holds_praefixum(function: &HirFunction) -> bool {
    /// Conservative syntactic presence test, not a dynamic reachability result.
    struct Finder(bool);
    impl HirVisitor for Finder {
        fn visit_local(&mut self, local: &HirLocal) {
            self.0 |= local
                .init
                .as_ref()
                .is_some_and(|init| matches!(init.kind, HirExpressionKind::Praefixum(_)));
            walk_local(self, local);
        }
    }
    let mut finder = Finder(false);
    finder.visit_function(function);
    finder.0
}

/// The body as a zero-argument synchronous function returning the declared
/// type, with its HIR id.
///
/// Clones the block rather than moving it out of the real module. The new HIR ID requires
/// headroom above the live maximum; the definition uses `EVALUATION_DEF_ID` separately.
/// Missing site or non-block `praefixum` shape returns `praefixum_unsupported`.
fn evaluation_function(
    unit: &mut AnalyzedModule,
    def_id: DefId,
    span: Span,
) -> Result<(HirFunction, radix_hir::HirId), SemanticError> {
    let (body, ret_ty) = with_initializer_mut(unit, def_id, |init| match &init.kind {
        HirExpressionKind::Praefixum(inner) => match &inner.kind {
            HirExpressionKind::Block(block) => Some((block.clone(), init.ty)),
            _ => None,
        },
        _ => None,
    })
    .flatten()
    .ok_or_else(|| invalid("praefixum_unsupported", span))?;
    let symbol = unit.interner.intern("praefixum_evaluatio");
    let id = radix_hir::HirId(semantic::passes::statica::max_hir_id(&unit.hir) + 1);
    Ok((
        HirFunction {
            name: symbol,
            type_params: Vec::new(),
            params: Vec::new(),
            cli_args: None,
            ret_ty,
            err_ty: None,
            body: Some(body),
            posture: CallablePosture::SyncFinite,
            is_async: false,
            is_generator: false,
            is_kernel: false,
            nucleum_fragment: false,
            is_vertex: false,
            is_fragment: false,
            test: None,
        },
        id,
    ))
}

/// Lower the temporary application view, locate the synthetic source identity, and execute it.
/// Only the first lowering error is retained as detail; the public failure stays site-local.
fn lower_and_run(unit: &AnalyzedModule, span: Span) -> Result<Value, SemanticError> {
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).map_err(|errors| {
        let detail = errors
            .first()
            .map_or_else(|| "MIR lowering failed".to_owned(), |error| error.message.clone());
        invalid("praefixum_unsupported", span).with_arg("detail", detail)
    })?;
    let Some(function_id) = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| function.source == Some(EVALUATION_DEF_ID))
        .map(|function| function.id)
    else {
        return Err(invalid("praefixum_unsupported", span).with_arg("detail", "no lowered body"));
    };

    run_linked_function(&lowered.validated, function_id, span)
}

/// Run the lowered function `function_id` of `validated` under the step
/// budget and map execution failures to a `praefixum` issue. A `mori` unwind is trapped quietly.
/// This is the shared execution tail of local and package-linked evaluation.
///
/// `function_id` belongs to the validated program and should name a zero-argument initializer;
/// the runner starts at block zero without arguments and requires interner context in the
/// token. This adapter does not check the root's shader stage or signature. The returned value
/// retains that context's symbols and definition identities; it is not yet a HIR literal.
/// Unit results are rejected. Raised values use the carried display context, falling back to
/// `"error"` if display is unavailable. Buffered output is not forwarded to the caller.
///
/// Each call has a fresh budget of 10,000,000 basic-block visits, shared with nested calls.
/// Completion on the final visit succeeds. There is no wall-clock or allocation bound; a
/// long-running operation within one block is not interrupted by this budget.
///
/// The process-wide panic hook is suppressed during execution and restored before classifying
/// its result. Coordinate calls and other hook users externally: no hook lock is held here.
/// Execution unwinds are converted to errors, including unexpected panics; aborting panics
/// cannot be caught. Purity is an upstream obligation, not something this adapter checks.
///
/// # Panics
///
/// Changing the panic hook from an already panicking thread panics. Panics outside the
/// `evaluate_function` call, such as during raised-value rendering, are not trapped here.
///
/// # Errors
///
/// Returns `praefixum_failed` for raised values or trapped unwinds, `praefixum_step_limit`
/// for budget exhaustion, `praefixum_no_result` for absent/unit results, or
/// `praefixum_unsupported` for runner diagnostics such as missing context/function or an
/// unsupported operation. Each error uses `span`; only the first runner diagnostic is detail.
pub fn run_linked_function(
    validated: &ValidatedMir<'_>,
    function_id: MirFunctionId,
    span: Span,
) -> Result<Value, SemanticError> {
    // `mori` reaches `BufferHost::abort`, which panics; trap it quietly.
    let mut host = BufferHost::default();
    // Keep the hook suppressed only across execution, not subsequent diagnostic rendering.
    // There is no lock: concurrent hook users must be excluded by the caller.
    let previous_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let trapped = catch_unwind(AssertUnwindSafe(|| {
        evaluate_function(validated, function_id, &mut host, PRAEFIXUM_STEP_BUDGET)
    }));
    std::panic::set_hook(previous_hook);

    match trapped {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(EvaluationFailure::Errors(errors))) => Err(runner_failure(&errors, span)),
        Ok(Err(EvaluationFailure::Raised(value))) => {
            let context = validated.validation();
            let message = context
                .interner
                .as_interner()
                .and_then(|interner| {
                    value
                        .display(
                            interner,
                            radix_mir_interpreter::FieldOrder::new(
                                &context.struct_field_order,
                                &context.variant_field_order,
                            )
                            .with_names(&context.display_names),
                            span,
                        )
                        .ok()
                })
                .unwrap_or_else(|| "error".to_owned());
            Err(invalid("praefixum_failed", span).with_arg("message", message))
        }
        Ok(Err(EvaluationFailure::NoValue)) => Err(invalid("praefixum_no_result", span)),
        Ok(Err(EvaluationFailure::StepLimit)) => {
            Err(invalid("praefixum_step_limit", span).with_arg("limit", PRAEFIXUM_STEP_BUDGET.to_string()))
        }
        Err(_) => {
            let message = host.last_abort.unwrap_or_default();
            Err(invalid("praefixum_failed", span).with_arg("message", message))
        }
    }
}

/// Retain the first runtime diagnostic as unsupported-operation detail.
/// An empty error list still fails closed, but has no detail argument.
fn runner_failure(errors: &[RunnerError], span: Span) -> SemanticError {
    let Some(error) = errors.first() else {
        return invalid("praefixum_unsupported", span);
    };
    invalid("praefixum_unsupported", span).with_arg("detail", error.message.clone())
}
