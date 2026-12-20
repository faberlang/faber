//! MIR execution on the Cranelift JIT for one analyzed `praefixum` initializer.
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
//! Execution compiles the root function to an in-process Cranelift image, runs it on the linked
//! CLIF runtime under a fresh root arena, and decodes the returned runtime cell into a MIR
//! value (`praefixum_value`) before the arena is released. The run happens in a forked child
//! (`praefixum_isolate`) under a wall-clock budget: a runtime trap (`mori`, an out-of-range
//! store, a failed bound) becomes `praefixum_failed` carrying the trap text, and a body that has
//! not returned in time becomes `praefixum_step_limit` naming the budget. There is no purity
//! sandbox. Whatever the JIT does not support (a
//! capability gap in the root or anything it reaches, a result shape with no literal form) is
//! refused by name as a site-local semantic error, never run elsewhere. Structural MIR
//! validation is not proof that an arbitrary supplied root is a pure, host-evaluable
//! initializer. Value-to-HIR conversion and initializer replacement live in `praefixum_literal`
//! and `praefixum`, not in this execution layer.

use super::evaluation::{invalid, with_initializer_mut};
use super::isolate::Outcome;
use crate::driver::AnalyzedModule;
use crate::mir::{MirFunctionId, MirLoweringOptions, ValidatedMir, lower_analyzed_unit};
use crate::semantic::{self, SemanticError};
use handroll::FxHashSet;
use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr_mut, walk_local, walk_stmt_mut};
use radix_hir::{DefId, HirExpressionKind, HirFunction, HirItem, HirItemKind, HirLocal};
use radix_lexer::Span;
use radix_mir_values::Value;
use radix_syntax::CallablePosture;
use std::sync::Mutex;
use std::time::Duration;

/// Wall-clock budget of one evaluation. The JIT has no instruction counter, so an initializer
/// that has not returned within this time is killed and refused as `praefixum_step_limit`.
pub(super) const PRAEFIXUM_TIME_BUDGET: Duration = Duration::from_secs(5);

/// Serializes evaluation because the runtime's execution state is process-global.
/// A poisoned lock only means an earlier evaluation panicked; it guards no state, so recover it.
static EVALUATION: Mutex<()> = Mutex::new(());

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
    let reached = semantic::passes::comptime::reached_functions(&unit.hir, &unit.types, def_id);
    // Lower only what the body needs: the synthetic function, the functions
    // it reaches, and every declaration. Statics still awaiting evaluation
    // are unread by this body (dependency order) and would not lower.
    Ok(unit
        .hir
        .items
        .iter()
        .filter(|item| match &item.kind {
            HirItemKind::Function(_) => reached.contains(&item.def_id),
            HirItemKind::Constant(konst) => !matches!(konst.value.kind, HirExpressionKind::Comptime(_)),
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
                .is_some_and(|init| matches!(init.kind, HirExpressionKind::Comptime(_)));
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
    let (mut body, mut ret_ty) = with_initializer_mut(unit, def_id, |init| match &init.kind {
        HirExpressionKind::Comptime(inner) => match &inner.kind {
            HirExpressionKind::Block(block) => Some((block.clone(), init.ty)),
            _ => None,
        },
        _ => None,
    })
    .flatten()
    .ok_or_else(|| invalid(radix_diagnostics::DiagnosticId::ComptimeUnsupported, span))?;
    // A policy-float initializer is checked before it becomes a destination store.
    // Evaluate its return in a wide bare carrier and validate before installation.
    let mut resolved = ret_ty;
    while let Some(ty) = resolved {
        match unit.types.get(ty) {
            radix_types::Type::Alias(_, inner) => resolved = Some(*inner),
            _ => break,
        }
    }
    if resolved.is_some_and(|ty| {
        matches!(
            unit.types.get(ty),
            radix_types::Type::PolicyFloat(..) | radix_types::Type::RangedFloat { .. }
        )
    }) {
        let wide = unit
            .types
            .sized_numeric(radix_types::Primitive::Float, radix_types::NumericWidth::F64);
        struct Returns {
            wide: radix_types::TypeId,
            next: u32,
        }
        impl HirVisitorMut for Returns {
            fn visit_expr_mut(&mut self, expr: &mut radix_hir::HirExpression) {
                if !matches!(
                    expr.kind,
                    HirExpressionKind::Closure(..)
                        | HirExpressionKind::Reduction { .. }
                        | HirExpressionKind::CarriedReduction { .. }
                        | HirExpressionKind::Comptime(_)
                ) {
                    walk_expr_mut(self, expr);
                }
            }
            fn visit_stmt_mut(&mut self, stmt: &mut radix_hir::HirStatement) {
                if let radix_hir::HirStatementKind::Return(Some(expr)) = &mut stmt.kind
                    && let HirExpressionKind::Conversion { source, implicit: Some(site), .. } = &expr.kind
                    && site.kind == radix_hir::HirStoreKind::Return
                {
                    *expr = (**source).clone();
                }
                if let radix_hir::HirStatementKind::Return(Some(expr)) = &mut stmt.kind {
                    let source = expr.clone();
                    expr.kind = HirExpressionKind::Conversion {
                        source: Box::new(source),
                        target: radix_hir::HirConversionTarget::Type(self.wide),
                        params: Vec::new(),
                        recovery: None,
                        route: None,
                        implicit: None,
                    };
                    expr.ty = Some(self.wide);
                    expr.id = radix_hir::HirId(self.next);
                    self.next += 1;
                }
                walk_stmt_mut(self, stmt);
            }
        }
        Returns { wide, next: semantic::passes::statics::max_hir_id(&unit.hir) + 2 }.visit_block_mut(&mut body);
        ret_ty = Some(wide);
    }
    let symbol = unit.interner.intern("praefixum_evaluatio");
    let id = radix_hir::HirId(semantic::passes::statics::max_hir_id(&unit.hir) + 1);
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
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
            is_arena: false,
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
        invalid(radix_diagnostics::DiagnosticId::ComptimeUnsupported, span).with_arg("detail", detail)
    })?;
    let Some(function_id) = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| function.source == Some(EVALUATION_DEF_ID))
        .map(|function| function.id)
    else {
        return Err(
            invalid(radix_diagnostics::DiagnosticId::ComptimeUnsupported, span).with_arg("detail", "no lowered body")
        );
    };

    run_linked_function(&lowered.validated, function_id, span)
}

/// Register this crate's own test runtime before the first in-process evaluation.
///
/// The crate has no `runtime/*` edge, so its unit tests take the host from the product crate that
/// links the runtime and registers it the way a product binary does. Non-test builds are a no-op.
#[cfg(test)]
fn install_test_runtime() {
    faber_cli::package::register_clif_runtime();
}

#[cfg(not(test))]
const fn install_test_runtime() {}

/// Run the lowered function `function_id` of `validated` on the Cranelift JIT and decode its
/// result as a MIR value. This is the shared execution tail of local and package-linked
/// evaluation.
///
/// `function_id` belongs to the validated program and must name a zero-argument, non-failable
/// initializer; the validation token must carry the interner. The returned value retains that
/// context's symbols and definition identities; it is not yet a HIR literal. A unit result is
/// rejected. Buffered output is flushed to the process's stdout when the run ends.
///
/// Runs are serialized process-wide: the CLIF runtime keeps process-global execution state. Each
/// runs in a forked child, so a trap or an endless body cannot take the compiler down.
///
/// # Errors
///
/// Returns `praefixum_failed` (with the trap or abort text as `message`) when the child ends in a
/// runtime trap, `praefixum_step_limit` when it outlives the wall-clock budget,
/// `praefixum_no_result` for a unit result, and `praefixum_unsupported` (with the
/// compiler's or decoder's reason as `detail`) for anything the JIT or the value decoder does
/// not support: a missing interner or function, a capability gap, an emission failure, or a
/// result shape without a runtime cell form. Each error uses `span`.
pub fn run_linked_function(
    validated: &ValidatedMir<'_>,
    function_id: MirFunctionId,
    span: Span,
) -> Result<Value, SemanticError> {
    let unsupported =
        |detail: String| invalid(radix_diagnostics::DiagnosticId::ComptimeUnsupported, span).with_arg("detail", detail);
    let context = validated.validation();
    let Some(interner) = context.interner.as_interner() else {
        return Err(unsupported("no interner".to_owned()));
    };
    let Some(function) = validated
        .program()
        .functions
        .iter()
        .find(|function| function.id == function_id)
    else {
        return Err(unsupported("no lowered body".to_owned()));
    };
    let result_ty = function.return_ty;
    // The process that links a CLIF runtime registers its symbol table and host operations at
    // startup; without them the site is refused by name, never run elsewhere.
    install_test_runtime();
    let (Some(runtime), Some(host)) = (crate::installed_clif_runtime(), crate::installed_clif_host_ops()) else {
        return Err(unsupported("no CLIF runtime registered in this process".to_owned()));
    };
    let runtime = runtime.symbols();
    let image = radix_mir_clif::emit_jit_value(validated, interner, &runtime, function_id).map_err(|error| {
        if error.shape == radix_mir_clif::NO_VALUE_SHAPE {
            invalid(radix_diagnostics::DiagnosticId::ComptimeNoResult, span)
        } else {
            unsupported(error.message)
        }
    })?;
    let _serial = EVALUATION
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let entry = image.value_entry();
    // The run is isolated: a runtime trap exits the process and nothing else interrupts an endless
    // body, so the child runs the image and the parent classifies how it ended.
    let outcome = super::isolate::run_isolated(PRAEFIXUM_TIME_BUDGET, || {
        // SAFETY: `entry` is the value shim of `image`, which the forked child inherits whole; its
        // runtime symbols are the table of the runtime linked into this process. The run-scope
        // wrapper installs the root arena the shim requires, and the cell is decoded before that
        // arena is released.
        let mut decoded = None;
        unsafe {
            (host.run_with_arena)(Vec::new(), &mut |arena| {
                let mut cell = [0_i64; 2];
                let _status = entry(arena, cell.as_mut_ptr());
                decoded = Some(super::value::decode(validated, result_ty, cell[0], cell[1], host));
            });
        }
        let decoded = decoded.unwrap_or_else(|| Err("the run scope returned without the body".to_owned()));
        let mut wire = Vec::new();
        match decoded.and_then(|value| {
            let mut payload = Vec::new();
            super::value::encode(&value, &mut payload).map(|()| payload)
        }) {
            Ok(payload) => {
                wire.push(super::value::WIRE_VALUE);
                wire.extend_from_slice(&payload);
            }
            Err(reason) => {
                wire.push(super::value::WIRE_REFUSED);
                wire.extend_from_slice(reason.as_bytes());
            }
        }
        wire
    });
    match outcome {
        Outcome::Bytes(wire) => match wire.split_first() {
            Some((&super::value::WIRE_VALUE, bytes)) => super::value::decode_wire(bytes).map_err(unsupported),
            Some((_, reason)) => Err(unsupported(String::from_utf8_lossy(reason).into_owned())),
            None => Err(unsupported("empty evaluation result".to_owned())),
        },
        Outcome::Failed(message) => {
            Err(invalid(radix_diagnostics::DiagnosticId::ComptimeFailed, span).with_arg("message", message))
        }
        Outcome::TimedOut => Err(invalid(radix_diagnostics::DiagnosticId::ComptimeStepLimit, span)
            .with_arg("limit", format!("{} seconds", PRAEFIXUM_TIME_BUDGET.as_secs()))),
        Outcome::Unavailable(reason) => Err(unsupported(reason)),
    }
}
