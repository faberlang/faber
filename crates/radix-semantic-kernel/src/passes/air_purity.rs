//! Post-typecheck admission of concrete AIR-lane functions to the pure subset.
//!
//! `check` first delegates higher-order callback rewriting to `air_closure_lift`, then checks
//! top-level, non-generic functions selected by the `DefId`-keyed `RadixLaneMetadata`. HIR,
//! the type table, and the interner must come from the same analysis, with valid handles and
//! acyclic type/index references. On selected MIR-backed routes `air_specialize` precedes
//! `air_unroll` and this gate. The semantic coordinator skips this gate after earlier errors;
//! symbolic templates are excluded from the subset walk.
//!
//! This module owns effect/subset refusals, lexical recovery-region checks, and integer range
//! and unbounded-type checks. Typechecking owns call signatures and type consistency;
//! `air_tensor_intrinsics` owns the shared method-name set. Success is not a general HIR
//! validity, termination, or differentiability proof: missing optional type facts and existing
//! `Error` nodes are not rejected here, and calls are not followed into their definitions.
//!
//! Failures accumulate structured `SemanticError` values rather than stopping at the first
//! violation. Callback lifting may append functions, update lanes, intern names, or leave
//! recovery nodes even on failure; the subsequent checker is read-only. No resolver or
//! presentation rows are created here. There is no file or process I/O. The coordinator in
//! `crate::analyze_with_cli` retains these diagnostics before access/region analysis and later
//! HIR consumption; for Faber re-emission it checks disposable clones instead of retaining
//! the rewrite. This module does not construct the AIR representation.

use super::air_tensor_intrinsics::is_allowed_tensor_intrinsic;
use super::typecheck::integer_range::const_int_value;
use crate::{RadixLane, RadixLaneMetadata, SemanticError, SemanticErrorKind, TypeTable};
use radix_diagnostics::DiagnosticId;
use radix_hir::HirBinOp;
use radix_hir::{
    DefId, HirBlock, HirCallArg, HirCatch, HirExpression, HirExpressionKind, HirFunction,
    HirItemKind, HirLocal, HirModule, HirObjectField, HirObjectKey, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_types::numeric_range as range;
use radix_types::{NumericWidth, Primitive, Type, TypeId};

/// Recognize the checked single-axis sum shared by AIR admission and lowering.
/// The group must keep every other coordinate in order, even for square tensors.
#[must_use]
pub fn tensor_axis_sum<'a>(
    expr: &'a HirExpression,
    types: &TypeTable,
) -> Option<(&'a HirExpression, i64)> {
    let HirExpressionKind::Reduction {
        op: radix_hir::HirReductionOp::Sum,
        source,
        coordinates,
        group: Some(group),
        lockstep,
        walk_coordinates,
        prelude,
        filum: None,
        binding: None,
        filter: None,
        body: None,
        identity: None,
        mutable: false,
        raw_binding: None,
    } = &expr.kind
    else {
        return None;
    };
    if !lockstep.is_empty()
        || !walk_coordinates.is_empty()
        || !prelude.is_empty()
        || coordinates.len() < 2
    {
        return None;
    }
    let Type::Tensor(_, shape) = crate::tensor_type_directed::normalized_type(source.ty?, types)
    else {
        return None;
    };
    let Type::Tensor(_, result) = crate::tensor_type_directed::normalized_type(expr.ty?, types)
    else {
        return None;
    };
    let (radix_types::IndexExpr::Tuple(dims), radix_types::IndexExpr::Tuple(out)) =
        (types.get_index(*shape), types.get_index(*result))
    else {
        return None;
    };
    if dims.len() != coordinates.len() || out.len() + 1 != dims.len() {
        return None;
    }
    if let HirExpressionKind::Array(items) = &group.kind
        && items
            .iter()
            .any(|item| !matches!(item, radix_hir::HirArrayElement::Expr(_)))
    {
        return None;
    }
    let [axis] = *radix_hir::reduction_reduced_coordinates(coordinates, group).as_slice() else {
        return None;
    };
    let keys = radix_hir::reduction_group_keys(group);
    if keys.len() != out.len() {
        return None;
    }
    let mut kept = keys.into_iter().zip(out);
    for (i, (id, _)) in coordinates.iter().enumerate() {
        if i == axis {
            continue;
        }
        let (key, extent) = kept.next()?;
        if !matches!(key.kind, HirExpressionKind::Path(path) if path == *id)
            || !types.index_equals(dims[i], *extent)
        {
            return None;
        }
    }
    Some((source, i64::try_from(axis).ok()?))
}

/// Lift eligible callbacks and check concrete AIR-lane functions against the pure subset.
///
/// Supply typechecked HIR after any applicable AIR specialization and unrolling, with its
/// matching lane metadata, type table, and interner. Only top-level AIR functions without
/// generic parameters receive the subset walk; callback lifting can also inspect AIR templates.
/// Non-AIR items do not receive the subset walk, and the module entry is not an AIR function.
/// `Ok(())` means neither lifting nor this walk reported a violation, not that every HIR node
/// or missing type was validated.
///
/// The call mutates `hir`, `lanes`, and `interner` through callback lifting, including on error.
/// It does not roll back accepted lifts or rejected callbacks replaced by recovery nodes.
/// Callers must retain the returned diagnostics and must not emit error-bearing analysis.
///
/// # Errors
///
/// Returns all callback-lifting errors followed by the checker's `AirPurityViolation` errors.
/// Checker diagnostics carry `issue` and `lane = air`, with method names or refusal details
/// where relevant. Mutation, unsupported effects/control flow, non-AIR calls, invalid recovery
/// shapes, and unsupported integer ranges/types are refused. No source files or tools are used.
///
/// # Panics
///
/// Panics if a visited type/index ID or resolved symbol is out of bounds in its supplied arena.
/// Type/index references must be acyclic. Callback lifting also assumes available synthetic
/// definition and HIR node identities; exhaustion is not converted into a semantic diagnostic.
pub fn check(
    hir: &mut HirModule,
    lanes: &mut RadixLaneMetadata,
    interner: &mut Interner,
    types: &TypeTable,
) -> Result<(), Vec<SemanticError>> {
    check_with_resolver(hir, lanes, interner, types, None)
}

/// [`check`] with optional resolver context for imported `RadixLane::Air` callables.
///
/// # Errors
///
/// Returns every AIR-lane purity and callback-lifting violation found in `hir`.
pub fn check_with_resolver(
    hir: &mut HirModule,
    lanes: &mut RadixLaneMetadata,
    interner: &mut Interner,
    types: &TypeTable,
    resolver: Option<&crate::Resolver>,
) -> Result<(), Vec<SemanticError>> {
    let mut errors = match super::air_closure_lift::lift(hir, lanes, interner, types) {
        Ok(()) => Vec::new(),
        Err(errors) => errors,
    };
    let facts = super::kernel_legality::collect_facts(hir, interner);
    let mut checker = AirPurityChecker {
        lanes,
        resolver,
        tensor_namespaces: hir
            .items
            .iter()
            .filter_map(|item| match &item.kind {
                HirItemKind::Import(import)
                    if !import.selective
                        && import.target.is_none()
                        && matches!(
                            interner.resolve(import.path),
                            "norma:tensor" | "faber:tensor"
                        ) =>
                {
                    Some(import.items.iter().map(|item| item.def_id))
                }
                _ => None,
            })
            .flatten()
            .collect(),
        interner,
        types,
        errors: Vec::new(),
        handler_regions: Vec::new(),
        unbounded_sites: Vec::new(),
        nominal_fields: facts
            .struct_fields
            .into_iter()
            .chain(facts.enum_fields)
            .collect(),
    };
    checker.check_program(hir);
    errors.extend(checker.errors);

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

/// Read-only subset walk after callback lifting; diagnostics are accumulated in traversal order.
struct AirPurityChecker<'a> {
    /// Explicit lane rows, including any functions just introduced by callback lifting.
    lanes: &'a RadixLaneMetadata,
    /// Optional resolver for verifying exported `RadixLane::Air` status of imported callees.
    resolver: Option<&'a crate::Resolver>,
    tensor_namespaces: handroll::FxHashSet<DefId>,
    /// The module's canonical method spellings; source-locale aliases are not matched here.
    interner: &'a Interner,
    /// Read-only semantic types; this walk does not resolve inference or populate missing types.
    types: &'a TypeTable,
    /// Subset refusals only; lifting errors are prepended by `check` after this walk finishes.
    errors: Vec<SemanticError>,
    /// Nearest enclosing handler determines whether a throw is caught locally (`Try`),
    /// refused as a rethrow (`Catch`), or refused as unhandled (empty stack).
    /// Push/pop pairs keep nested handlers independent of the surrounding region.
    handler_regions: Vec<HandlerRegion>,
    /// Spans already reported for an unsupported type; contained sites are suppressed.
    unbounded_sites: Vec<Span>,
    /// Locally declared nominal fields for rational containment.
    nominal_fields: handroll::FxHashMap<DefId, Vec<TypeId>>,
}

/// Unsupported heap-backed integer representation, including the wrappers visited below.
const ISSUE_AIR_UNBOUNDED_INTEGER: DiagnosticId = DiagnosticId::AirUnboundedInteger;
/// Open-ended ranged list: AIR admission requires a finite maximum size.
const ISSUE_AIR_UNBOUNDED_LIST_SIZE: DiagnosticId = DiagnosticId::AirUnboundedListSize;

/// Lexical throw policy; this is not a control-flow or exception-reachability analysis.
#[derive(Clone, Copy)]
enum HandlerRegion {
    /// Throws are resolved by the enclosing local handler or capture boundary.
    Try,
    /// Throws leave recovery and therefore remain outside the accepted subset.
    Catch,
}

impl AirPurityChecker<'_> {
    /// Select functions by semantic lane identity, excluding symbolic generic templates.
    fn check_program(&mut self, hir: &HirModule) {
        for item in &hir.items {
            if self.lanes.lane_for(item.def_id) != Some(RadixLane::Air) {
                continue;
            }
            let HirItemKind::Function(function) = &item.kind else {
                continue;
            };
            // Symbolic generic AIR templates are source/FHIR declarations. The
            // concrete clones produced before this pass own executable AIR
            // admission; checking the template would reject its intentional
            // symbolic loop bounds a second time.
            if !function.type_params.is_empty() {
                continue;
            }
            self.check_air_function(function, item.def_id, item.span);
        }
    }

    /// Check callable posture and selected interface types before walking the required body.
    /// Missing bodies are diagnosed once; default values are refused rather than evaluated.
    /// Unbounded-type checks cover parameter and normal return types, not `err_ty`; they do
    /// not replace typechecking or recursively expand nominal aggregate definitions.
    fn check_air_function(&mut self, function: &HirFunction, def_id: DefId, span: Span) {
        if function.is_async {
            self.reject(span, DiagnosticId::AsyncFunction);
        }
        if function.is_generator {
            self.reject(span, DiagnosticId::GeneratorFunction);
        }
        // A backward-annotated device function needs AIR for its generated derivative,
        // while the device representation still supplies the forward implementation.
        // Plain kernels/fragments have no such AIR role and remain outside this subset.
        if (function.is_kernel) && self.lanes.backward_for(def_id).is_none() {
            self.reject(span, DiagnosticId::KernelDeviceFunction);
        }
        if function.cli_args.is_some() {
            self.reject(span, DiagnosticId::CliMountedFunction);
        }

        for param in &function.params {
            if param.default.is_some() {
                self.reject(param.span, DiagnosticId::DefaultedParameter);
            }
            self.check_unbounded_type(Some(param.ty), param.span);
        }
        // A return diagnostic uses the whole function span. Do not let a rational
        // return hide independently declared rational locals inside the body.
        let sites_before_return = self.unbounded_sites.len();
        self.check_unbounded_type(function.ret_ty, span);
        if function.ret_ty.is_some_and(|ty| {
            !self.mentions_unbounded(ty)
                && crate::numeric_width::contains_rational_with(self.types, ty, &|def| {
                    self.nominal_fields.get(&def).cloned().unwrap_or_default()
                })
        }) {
            self.unbounded_sites.truncate(sites_before_return);
        }
        if let Some(err_ty) = function.err_ty
            && crate::numeric_width::contains_rational_with(self.types, err_ty, &|def| {
                self.nominal_fields.get(&def).cloned().unwrap_or_default()
            })
        {
            self.reject(span, DiagnosticId::AirRational);
        }

        let Some(body) = &function.body else {
            self.reject(span, DiagnosticId::MissingBody);
            return;
        };
        self.check_block(body);
    }

    /// Walk statements and the optional tail under the current lexical handler policy.
    fn check_block(&mut self, block: &HirBlock) {
        // `fac` bodies carry a breakable marker even when no escape occurs. In a try
        // region each actual break/continue is already refused by `check_stmt`, so an
        // inert marker need not exclude an otherwise locally resolved handler.
        if block.breakable.is_some()
            && !matches!(self.handler_regions.last(), Some(HandlerRegion::Try))
        {
            self.reject(block.span, DiagnosticId::BreakableBlock);
        }
        for stmt in &block.statements {
            self.check_stmt(stmt);
        }
        if let Some(expr) = &block.expr {
            self.check_expr(expr);
        }
    }

    /// Check with local throws enabled, then derive the normal-exit type for recovery checking.
    /// The previous region is restored before the recovery arm is visited.
    fn check_handler_region(&mut self, body: &HirBlock) -> Option<TypeId> {
        self.handler_regions.push(HandlerRegion::Try);
        self.check_block(body);
        self.handler_regions.pop();
        self.normal_exit_type(body)
    }

    /// Permit value/control exits but refuse discarded ordinary expressions and mutable effects.
    fn check_stmt(&mut self, stmt: &HirStatement) {
        match &stmt.kind {
            HirStatementKind::Local(local) => self.check_local(local, stmt.span),
            HirStatementKind::Return(Some(expr)) => self.check_expr(expr),
            HirStatementKind::Return(None) => {}
            HirStatementKind::Expr(expr) => {
                // A region throw transfers control rather than discarding a value. Keep
                // its statement admissible so `check_expr` can classify the throw using
                // the nearest region; an unhandled throw retains the ordinary rule.
                let is_region_throw = matches!(expr.kind, HirExpressionKind::Throw(_))
                    && !self.handler_regions.is_empty();
                if !is_control_expr_statement(expr) && !is_region_throw {
                    self.reject(stmt.span, DiagnosticId::ExpressionStatement);
                }
                self.check_expr(expr);
            }
            HirStatementKind::Break(_)
            | HirStatementKind::Continue(_)
            | HirStatementKind::ReturnThread(_)
            | HirStatementKind::ReduceNext(_)
            | HirStatementKind::ReduceStop
            | HirStatementKind::UnsupportedReduceStop => {
                self.reject(stmt.span, DiagnosticId::LoopControl);
            }
            HirStatementKind::Pass => self.reject(stmt.span, DiagnosticId::Pass),
            HirStatementKind::IncDec(_) => {
                self.reject(stmt.span, DiagnosticId::IncDecMutation);
            }
            HirStatementKind::Guard(custodi) => {
                for clause in &custodi.clauses {
                    self.check_expr(&clause.cond);
                    self.check_block(&clause.body);
                }
            }
        }
    }

    /// Require an immutable, eagerly initialized binding rather than a runtime-provided slot.
    fn check_local(&mut self, local: &HirLocal, span: Span) {
        if local.mutable {
            self.reject(span, DiagnosticId::MutableMut);
        }
        if local.runtime_provided {
            self.reject(span, DiagnosticId::RuntimeProvidedBinding);
        }
        self.check_unbounded_type(local.ty, span);
        match &local.init {
            Some(init) => self.check_expr(init),
            None => self.reject(span, DiagnosticId::DeferredLocalInit),
        }
    }

    /// Classify each HIR form explicitly, retaining nested diagnostics after a refusal.
    /// Recovery `Error` nodes are inert here: earlier diagnostics remain the caller's concern.
    fn check_expr(&mut self, expr: &HirExpression) {
        self.check_unbounded_type(expr.ty, expr.span);
        match &expr.kind {
            HirExpressionKind::Path(_)
            | HirExpressionKind::Literal(_)
            | HirExpressionKind::Embed(_)
            | HirExpressionKind::Empty
            | HirExpressionKind::SpaceSpecialize { .. }
            | HirExpressionKind::Error => {}
            HirExpressionKind::PointConstruct { space, fields, .. } => {
                fn check_space(
                    checker: &mut AirPurityChecker<'_>,
                    space: &radix_hir::HirSpaceExpr,
                ) {
                    match &space.kind {
                        radix_hir::HirSpaceExprKind::Named { .. } => {}
                        radix_hir::HirSpaceExprKind::Apply { base, args } => {
                            check_space(checker, base);
                            for arg in args {
                                checker.check_expr(arg);
                            }
                        }
                        radix_hir::HirSpaceExprKind::Binder { domain, body, .. } => {
                            check_space(checker, domain);
                            check_space(checker, body);
                        }
                        radix_hir::HirSpaceExprKind::Paren(inner)
                        | radix_hir::HirSpaceExprKind::Specialize { base: inner, .. } => {
                            check_space(checker, inner);
                        }
                        radix_hir::HirSpaceExprKind::Refine { base, constraints } => {
                            check_space(checker, base);
                            for constraint in constraints {
                                checker.check_expr(&constraint.predicate);
                            }
                        }
                        radix_hir::HirSpaceExprKind::Mapping {
                            domain: left,
                            codomain: right,
                        }
                        | radix_hir::HirSpaceExprKind::Binary { left, right, .. }
                        | radix_hir::HirSpaceExprKind::Relation { left, right } => {
                            check_space(checker, left);
                            check_space(checker, right);
                        }
                    }
                }
                check_space(self, space);
                for field in fields {
                    if let radix_hir::HirObjectKey::Computed(expr)
                    | radix_hir::HirObjectKey::Spread(expr) = &field.key
                    {
                        self.check_expr(expr);
                    }
                    if let Some(value) = &field.value {
                        self.check_expr(value);
                    }
                }
            }
            HirExpressionKind::Widen { operand, .. } | HirExpressionKind::Unary(_, operand) => {
                self.check_expr(operand);
            }
            HirExpressionKind::Binary(op, lhs, rhs) => {
                if self.integer_op_unproven(*op, lhs, rhs) {
                    self.reject(expr.span, DiagnosticId::AirIntegerRangeUnproven);
                }
                self.check_expr(lhs);
                self.check_expr(rhs);
            }
            HirExpressionKind::Assign(lhs, rhs) => {
                self.reject(expr.span, DiagnosticId::AssignmentMutation);
                self.check_expr(lhs);
                self.check_expr(rhs);
            }
            // `↤` is a mutation of the target place too: AIR-lane purity
            // rejects it exactly like ordinary assignment.
            HirExpressionKind::ConversionAssign {
                target,
                source,
                recovery,
                ..
            } => {
                self.reject(expr.span, DiagnosticId::AssignmentMutation);
                self.check_expr(target);
                self.check_expr(source);
                if let Some(recovery) = recovery {
                    self.check_expr(recovery);
                }
            }
            HirExpressionKind::Call(callee, _, args, _) => self.check_call(callee, args, expr.span),
            // `target ⇇ value` copies into storage the target already names:
            // a mutation of the target place, rejected exactly like `←`.
            HirExpressionKind::CopyInto { target, value } => {
                self.reject(expr.span, DiagnosticId::AssignmentMutation);
                self.check_expr(target);
                self.check_expr(value);
            }
            // `sink ⇇ item` writes through the sink, the same mutation of a
            // place that `←` is; reject it exactly like `⇇`.
            HirExpressionKind::SinkInto { sink, item } => {
                self.reject(expr.span, DiagnosticId::AssignmentMutation);
                self.check_expr(sink);
                self.check_expr(item);
            }
            HirExpressionKind::Gradient {
                call,
                selected_arguments,
            } => {
                // Gradient requests have no admitted representation in this gate. Refuse
                // them explicitly rather than inferring support from the inner AIR call.
                self.reject(
                    expr.span,
                    DiagnosticId::SemanticGradientExpressionUnsupported059,
                );
                self.check_expr(call);
                for selector in selected_arguments {
                    self.check_expr(selector);
                }
            }
            HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                self.check_method_call(receiver, *method, args, expr.ty, expr.span);
            }
            HirExpressionKind::Field(object, _) => self.check_expr(object),
            HirExpressionKind::Index(object, index) => {
                self.check_expr(object);
                self.check_expr(index);
            }
            HirExpressionKind::OptionalChain(object, _) | HirExpressionKind::NonNull(object, _) => {
                self.reject(expr.span, DiagnosticId::OptionalNullChain);
                self.check_expr(object);
            }
            HirExpressionKind::Marked { expr: inner, .. } => self.check_expr(inner),
            HirExpressionKind::Block(block) => self.check_block(block),
            HirExpressionKind::If {
                cond,
                then_block,
                then_catch,
                else_block,
            } => {
                // A per-arm catch resolves only the then region. The condition and else
                // arm keep the surrounding throw policy; recovery must match the normal
                // value type found in the then region, not a guessed branch result.
                self.check_expr(cond);
                if let Some(catch) = then_catch {
                    let outer = self.check_handler_region(then_block);
                    self.check_recovery(catch, outer);
                } else {
                    self.check_block(then_block);
                }
                if let Some(else_block) = else_block {
                    self.check_block(else_block);
                }
            }
            HirExpressionKind::Match {
                scrutinees, arms, ..
            } => {
                for scrutinee in scrutinees {
                    self.check_expr(scrutinee);
                }
                for arm in arms {
                    self.check_expr(&arm.body);
                }
            }
            HirExpressionKind::PolicyDispatch { arms, .. } => {
                for arm in arms {
                    self.check_expr(&arm.body);
                }
            }
            HirExpressionKind::PolicyTest { .. } => {}
            HirExpressionKind::For {
                iter: source,
                guard,
                filter,
                body: block,
                ..
            } => {
                self.reject(expr.span, DiagnosticId::ForLoopLoop);
                self.check_expr(source);
                if let Some(guard) = guard {
                    self.check_expr(&guard.cond);
                }
                if let Some(filter) = filter {
                    self.check_expr(filter);
                }
                self.check_block(block);
            }
            HirExpressionKind::ForLockstep {
                sources,
                guard,
                filter,
                body,
                ..
            } => {
                self.reject(expr.span, DiagnosticId::ForLoopLoop);
                for source in sources {
                    self.check_expr(source);
                }
                if let Some(guard) = guard {
                    self.check_expr(&guard.cond);
                }
                if let Some(filter) = filter {
                    self.check_expr(filter);
                }
                self.check_block(body);
            }
            HirExpressionKind::ForFields {
                source,
                authored_body,
                steps,
                ..
            } => {
                // Same fail-closed stance as the other itera loops.
                self.reject(expr.span, DiagnosticId::ForLoopLoop);
                self.check_expr(source);
                self.check_block(authored_body);
                for step in steps {
                    self.check_block(&step.body);
                }
            }
            HirExpressionKind::MapFields {
                source,
                additional,
                authored_body,
                steps,
                ..
            } => {
                // A field map is a per-field pure term construction, but it has
                // no MIR lowering yet: keep the same fail-closed stance until
                // the lowering lands, while nested effects still walk.
                self.reject(expr.span, DiagnosticId::UnapprovedEffect);
                self.check_expr(source);
                for (source, _, _) in additional {
                    self.check_expr(source);
                }
                self.check_block(authored_body);
                for step in steps {
                    self.check_block(&step.body);
                }
            }
            HirExpressionKind::ForRange { ranges, body, .. } => {
                // Same AIR fail-closed stance as the other itera loops: the
                // product is rejected as a loop effect while its ranges and
                // body still walk for nested purity facts.
                self.reject(expr.span, DiagnosticId::ForLoopLoop);
                for range in ranges {
                    self.check_expr(range);
                }
                self.check_block(body);
            }
            HirExpressionKind::Reduction {
                op,
                source,
                lockstep,
                group,
                body,
                identity,
                ..
            } => {
                // The axis sugar becomes a coordinate-keyed sum before purity.
                // Its keys are plain paths; only the tensor source needs a walk.
                if let Some((input, _)) = tensor_axis_sum(expr, self.types) {
                    self.check_expr(input);
                    return;
                }
                // Only first-match reduction has a bounded-source admission path here.
                // Other reductions still walk their children so nested effects retain
                // their own refusal causes. Admission here does not promise a reverse
                // differentiation rule for the accepted reduction.
                if *op != radix_hir::HirReductionOp::First {
                    self.reject(expr.span, DiagnosticId::ReductionExpressionUnsupported);
                } else if !super::air_unroll::first_source_is_bounded(source, self.types) {
                    self.reject_with_arg(
                        expr.span,
                        DiagnosticId::ReductionFirstUnboundedSource,
                        "causa",
                        "not_bounded",
                    );
                }
                self.check_expr(source);
                for extra in lockstep {
                    self.check_expr(&extra.source);
                }
                if let Some(group) = group {
                    self.check_expr(group);
                }
                if let Some(body) = body {
                    self.check_block(body);
                }
                if let Some(identity) = identity {
                    self.check_expr(identity);
                }
            }
            HirExpressionKind::CarriedReduction { init, walk, .. } => {
                self.reject(expr.span, DiagnosticId::UnapprovedEffect);
                self.check_expr(init);
                self.check_expr(walk);
            }
            HirExpressionKind::CarriedReduce { init, nest, .. } => {
                self.reject(expr.span, DiagnosticId::UnapprovedEffect);
                self.check_expr(init);
                self.check_expr(nest);
            }
            HirExpressionKind::Scan {
                source,
                group,
                body,
                ..
            } => {
                self.reject(expr.span, DiagnosticId::UnapprovedEffect);
                self.check_expr(source);
                if let Some(group) = group {
                    self.check_expr(group);
                }
                self.check_block(body);
            }
            HirExpressionKind::Sort { source, body, .. } => {
                self.reject(expr.span, DiagnosticId::SortExpressionUnsupported);
                self.check_expr(source);
                if let Some(body) = body {
                    self.check_block(body);
                }
            }
            HirExpressionKind::SortKeys { source, range, .. } => {
                self.reject(expr.span, DiagnosticId::SortExpressionUnsupported);
                self.check_expr(source);
                if let Some(range) = range {
                    self.check_expr(&range.expr);
                }
            }
            HirExpressionKind::ShapedConversion(conversion) => {
                use radix_types::shaped_conversion::{ShapedFamily, lane_float, parts};
                let supported = conversion.params.is_empty()
                    && conversion.recovery.is_none()
                    && conversion
                        .source
                        .ty
                        .and_then(|ty| parts(self.types, ty))
                        .is_some_and(|(family, from, _)| {
                            family == ShapedFamily::Tensor
                                && lane_float(self.types, from)
                                && lane_float(self.types, conversion.target_element)
                        });
                if !supported {
                    self.reject(conversion.operator_span, DiagnosticId::RuntimeConversion);
                }
                self.check_expr(&conversion.source);
                if let Some(recovery) = &conversion.recovery {
                    self.check_expr(recovery);
                }
            }
            HirExpressionKind::ShapedConversionAssign(assignment) => {
                self.reject(assignment.operator_span, DiagnosticId::RuntimeConversion);
                self.check_expr(&assignment.target);
                self.check_expr(&assignment.source);
                if let Some(recovery) = &assignment.recovery {
                    self.check_expr(recovery);
                }
            }
            HirExpressionKind::ShapedCompare(compare) => {
                self.check_expr(compare.operands.left());
                self.check_expr(compare.operands.right());
            }
            HirExpressionKind::Range {
                start, end, step, ..
            } => {
                self.check_expr(start);
                self.check_expr(end);
                if let Some(step) = step {
                    self.check_expr(step);
                }
            }
            HirExpressionKind::Array(elements) => {
                for element in elements {
                    match element {
                        radix_hir::HirArrayElement::Expr(expr)
                        | radix_hir::HirArrayElement::Spread(expr) => {
                            self.check_expr(expr);
                        }
                        radix_hir::HirArrayElement::Infer(_) => {}
                    }
                }
            }
            HirExpressionKind::Struct(_, fields) => {
                for (_, value) in fields {
                    self.check_expr(value);
                }
            }
            HirExpressionKind::Tuple(elements, _) | HirExpressionKind::FormatCall(_, elements) => {
                for element in elements {
                    self.check_expr(element);
                }
            }
            HirExpressionKind::ReadLine => self.reject(expr.span, DiagnosticId::InputRead),
            HirExpressionKind::Assert(cond, message) => {
                self.reject(expr.span, DiagnosticId::RuntimeAssertion);
                self.check_expr(cond);
                if let Some(message) = message {
                    self.check_expr(message);
                }
            }
            HirExpressionKind::Panic(message) => {
                self.reject(expr.span, DiagnosticId::Panic);
                self.check_expr(message);
            }
            HirExpressionKind::Throw(value) => {
                // Only the nearest region matters: an inner recovery must not send a
                // rethrow back into its own try region merely because an outer try exists.
                match self.handler_regions.last() {
                    Some(HandlerRegion::Try) => {}
                    Some(HandlerRegion::Catch) => {
                        self.reject(expr.span, DiagnosticId::RethrowInRecovery)
                    }
                    None => self.reject(expr.span, DiagnosticId::Throw),
                }
                self.check_expr(value);
            }
            HirExpressionKind::Handled { body, catch } => {
                // A local handler is admitted as value/branch dataflow, not an escaping
                // exception effect. Its children still undergo the ordinary subset checks.
                let outer = self.check_handler_region(body);
                self.check_recovery(catch, outer);
            }
            // Capture resolves alternate exits into a union value, so there is no
            // separate recovery block whose normal-exit type needs comparing.
            HirExpressionKind::Trap(body) => {
                self.check_handler_region(body);
            }
            // The default executes after the capture region has ended and must retain
            // the surrounding throw policy, rather than catching its own failure.
            HirExpressionKind::CallDefault { body, default, .. } => {
                self.check_handler_region(body);
                self.check_expr(default);
            }
            HirExpressionKind::Closure(params, _, _, body) => {
                // Callback lifting has already replaced eligible capture-free combines.
                // Any literal remaining here is outside that callback position or was
                // not eligible, so general closure support must not be inferred.
                self.reject(expr.span, DiagnosticId::Closure);
                for param in params {
                    if let Some(default) = &param.default {
                        self.check_expr(default);
                    }
                }
                self.check_expr(body);
            }
            HirExpressionKind::LegacySuspend(value)
            | HirExpressionKind::ReturnAwait(value)
            | HirExpressionKind::Await(value)
            | HirExpressionKind::Yield(value) => {
                self.reject(expr.span, DiagnosticId::AirSuspendYield);
                self.check_expr(value);
            }
            HirExpressionKind::Ascribe {
                source, entries, ..
            } => {
                self.check_expr(source);
                if let Some(entries) = entries {
                    for field in entries {
                        self.check_object_field(field);
                    }
                }
            }
            HirExpressionKind::Conversion {
                source,
                target,
                recovery,
                implicit,
                ..
            } => {
                // An inline default resolves conversion failure locally. Without one,
                // conversion needs an escaping runtime check even within a try region.
                // An implicit store gets a distinct cause because range analysis failed
                // to prove that the destination can hold the value without such a check.
                // A compile-time integer into a sized numeric cell is the one
                // recovery-less exception: its value is known here, so AIR
                // lowering folds it to a literal (`N ↦ f32`, the size scaling
                // of a differentiable loss, arrives as a literal after
                // instance specialization) and no runtime check exists to
                // demand. The lowering folds exactly this pair; anything else
                // it still refuses by name.
                if recovery.is_none() && !self.const_numeric_conversio(source, target) {
                    let issue = if implicit.is_some() {
                        DiagnosticId::AirStoreNotProven
                    } else {
                        DiagnosticId::RuntimeConversion
                    };
                    self.reject(expr.span, issue);
                }
                self.check_expr(source);
                if let Some(recovery) = recovery {
                    // A failure while producing the fallback escapes this conversion's
                    // recovery; classify it as a rethrow rather than a local throw.
                    self.handler_regions.push(HandlerRegion::Catch);
                    self.check_expr(recovery);
                    self.handler_regions.pop();
                }
            }
            HirExpressionKind::Ref(_, operand) | HirExpressionKind::Deref(operand) => {
                self.reject(expr.span, DiagnosticId::ReferencePlaceOp);
                self.check_expr(operand);
            }
            HirExpressionKind::Route { opener, .. } => {
                self.reject(expr.span, DiagnosticId::ExpressionAd);
                if let Some(opener) = opener {
                    self.check_expr(opener);
                }
            }
            HirExpressionKind::TypeCheck { expr: inner, .. } => {
                self.reject(expr.span, DiagnosticId::RuntimeVariantCheck);
                self.check_expr(inner);
            }
            HirExpressionKind::Comptime(inner) | HirExpressionKind::Format { value: inner, .. } => {
                self.check_expr(inner);
            }
        }
    }

    /// Require a direct AIR-lane definition; argument typing/arity belongs to typechecking.
    /// Lane membership is sufficient here: no body lookup, specialization-completeness check,
    /// or recursion analysis occurs. A refused indirect callee is not recursively inspected,
    /// but its arguments are, so this helper is not a general callee-expression visitor.
    fn check_call(&mut self, callee: &HirExpression, args: &[HirCallArg], span: Span) {
        if !is_air_callable_expr(callee, self.lanes, self.resolver) {
            self.reject(span, DiagnosticId::NotAirCall);
        }
        self.check_call_args(args);
    }

    /// Combine shared name admission with a semantic tensor receiver and callback policy.
    /// A name in the shared set alone is not evidence that this receiver supports the method.
    fn check_method_call(
        &mut self,
        receiver: &HirExpression,
        method: Symbol,
        args: &[HirCallArg],
        result_ty: Option<TypeId>,
        span: Span,
    ) {
        if matches!(receiver.kind, HirExpressionKind::Path(id) if self.tensor_namespaces.contains(&id))
            && self.interner.resolve(method)
                == radix_intrinsics::IntrinsicId::Concat.canonical_key()
        {
            self.check_call_args(args);
            return;
        }
        if let Some(is_air) = namespace_method_air_status(receiver, method, self.resolver) {
            if !is_air {
                self.reject(span, DiagnosticId::NotAirCall);
            }
            self.check_call_args(args);
            return;
        }
        let method = self.interner.resolve(method).to_owned();
        // Rounding glyphs and `.round()` carry the glyph marker; the admission name is the
        // canonical twin. Only the float-valued form is AIR: an integer destination keeps
        // today's receiver refusal.
        let method = match method.strip_prefix("__faber_glyph_round:") {
            Some(canonical) => canonical.to_owned(),
            None => method,
        };
        if !is_allowed_tensor_intrinsic(&method) {
            self.reject_with_arg(span, DiagnosticId::MethodCall, "method", &method);
        } else if !self.is_typed_tensor_receiver(receiver)
            && !(method == radix_intrinsics::IntrinsicId::Detach.canonical_key()
                && self.is_float_scalar_receiver(receiver))
            || (method == radix_intrinsics::IntrinsicId::Round.canonical_key()
                && !(result_ty.is_some_and(|ty| self.is_float_tensor_type(ty))
                    && receiver.ty.is_none_or(|ty| self.is_float_tensor_type(ty))))
        {
            // Stop-gradient is the one shared name that also takes a float scalar receiver.
            self.reject_with_arg(span, DiagnosticId::TensorMethodReceiver, "method", &method);
        }
        if super::air_closure_lift::is_higher_order_method(&method) {
            self.check_higher_order_combine(args);
        }
        self.check_expr(receiver);
        self.check_call_args(args);
    }

    /// Check lane membership when the first higher-order operand is a direct definition path.
    ///
    /// Named AIR functions keep the `DefId` edge needed to discover a companion. Missing
    /// operands are left to typechecking's arity rules; non-path operands receive only the
    /// ordinary expression checks afterward. In particular, a remaining closure literal is
    /// rejected by `check_expr` with `closure`, not by this path-only helper.
    fn check_higher_order_combine(&mut self, args: &[HirCallArg]) {
        let Some(combine) = args.first() else {
            return;
        };
        if matches!(
            &combine.expr.kind,
            HirExpressionKind::Path(_) | HirExpressionKind::Field(_, _)
        ) && !is_air_callable_expr(&combine.expr, self.lanes, self.resolver)
        {
            self.reject(combine.span, DiagnosticId::NotAirCall);
        }
    }

    /// Refuse named/spread arguments even when the callee or receiver was already rejected.
    fn check_call_args(&mut self, args: &[HirCallArg]) {
        for arg in args {
            if arg.name.is_some() {
                self.reject(arg.span, DiagnosticId::NamedCallArg);
            }
            if arg.spread {
                self.reject(arg.span, DiagnosticId::SpreadCallArg);
            }
            self.check_expr(&arg.expr);
        }
    }

    /// Inspect computed/spread keys as well as values, since either may hide an effect.
    fn check_object_field(&mut self, field: &HirObjectField) {
        match &field.key {
            HirObjectKey::Ident(_) | HirObjectKey::String(_) => {}
            HirObjectKey::Computed(expr) | HirObjectKey::Spread(expr) => self.check_expr(expr),
        }
        if let Some(value) = &field.value {
            self.check_expr(value);
        }
    }

    /// Compare recovery's normal value type with the protected region's, then forbid rethrows.
    ///
    /// `outer_ty = None` imposes no value-type comparison. A direct throw statement in the
    /// recovery body also suppresses this comparison, but the catch walk still rejects it.
    /// Equality here is `TypeId` equality, not assignability; typechecking owns branch typing.
    fn check_recovery(&mut self, cape: &HirCatch, outer_ty: Option<TypeId>) {
        if !block_has_unconditional_throw(&cape.body)
            && let Some(outer) = outer_ty
            && self.normal_exit_type(&cape.body) != Some(outer)
        {
            self.reject(cape.span, DiagnosticId::RecoveryTypeMismatch);
        }
        self.handler_regions.push(HandlerRegion::Catch);
        self.check_block(&cape.body);
        self.handler_regions.pop();
    }

    /// Approximate a region's normal value using its tail, overridden by each `redde` value.
    /// A direct throw expression statement returns `None` immediately; absent values or types
    /// also produce `None`. This is a syntactic summary, not reachability analysis, and does
    /// not stop scanning at a return or model nested throws on all paths.
    fn normal_exit_type(&self, block: &HirBlock) -> Option<TypeId> {
        let mut ty = block
            .expr
            .as_ref()
            .and_then(|expr| self.construct_exit_type(expr));
        for stmt in &block.statements {
            match &stmt.kind {
                HirStatementKind::Expr(expr) => {
                    if matches!(expr.kind, HirExpressionKind::Throw(_)) {
                        return None;
                    }
                }
                HirStatementKind::Return(Some(value)) => ty = value.ty,
                _ => {}
            }
        }
        ty
    }

    /// Find the first available normal type through blocks and conditional/match arms.
    /// A throw contributes `None`; ordinary expressions contribute their optional `ty`.
    /// This does not unify arms or include per-arm catches: branch consistency is expected
    /// from typechecking, and only a type representative is needed for recovery comparison.
    fn construct_exit_type(&self, expr: &HirExpression) -> Option<TypeId> {
        match &expr.kind {
            HirExpressionKind::Throw(_) => None,
            HirExpressionKind::Block(block) => self.normal_exit_type(block),
            HirExpressionKind::If {
                then_block,
                else_block,
                ..
            } => {
                let arms = [Some(then_block), else_block.as_ref()];
                arms.iter()
                    .flatten()
                    .find_map(|block| self.normal_exit_type(block))
            }
            HirExpressionKind::Match { arms, .. } => arms
                .iter()
                .find_map(|arm| self.construct_exit_type(&arm.body)),
            HirExpressionKind::PolicyDispatch { arms, .. } => arms
                .iter()
                .find_map(|arm| self.construct_exit_type(&arm.body)),
            _ => expr.ty,
        }
    }

    /// Whether a covered integer operation may exceed the combined i64/u64 value envelope.
    /// Missing operand ranges or an uncovered operator yield `false`, not a proof of safety;
    /// typechecking and the separate unbounded-type checks handle other cases.
    fn integer_op_unproven(&self, op: HirBinOp, lhs: &HirExpression, rhs: &HirExpression) -> bool {
        let (Some(a), Some(b)) = (self.operand_range(lhs), self.operand_range(rhs)) else {
            return false;
        };
        binary_range(op, a, b).is_some_and(|result| !range::fits_container(result))
    }

    /// Whether a recovery-less conversion folds at lowering time: the source's
    /// integer value is known now ([`const_int_value`]) and the destination is
    /// a float cell. A size read as a loss scale (`N ↦ f32`) is the admitting
    /// case; an integer destination keeps needing an inline default (its
    /// runtime range check is not folded away). The AIR lowering
    /// (`radix-module`) folds the same pair to a literal, and each side fails
    /// closed alone.
    fn const_numeric_conversio(
        &self,
        source: &HirExpression,
        target: &radix_hir::HirConversionTarget,
    ) -> bool {
        let radix_hir::HirConversionTarget::Type(ty) = target;
        let float = match self.types.get(*ty) {
            Type::Primitive(Primitive::Float) => true,
            Type::SizedNumeric(Primitive::Float, width) => !width.is_unbounded(),
            _ => false,
        };
        float && const_int_value(source).is_some()
    }

    /// Constant singleton or supported declared integer-width range, refined by binary arithmetic.
    /// Named bindings are not followed to their initializers, and no branch facts are consulted.
    /// Derived intervals require a declared range and are intersected with it when nonempty;
    /// if disjoint, the derived interval is retained so an out-of-envelope intermediate stays
    /// visible. `None` means no supported integer range was obtained. These are interval bounds,
    /// not necessarily exact value sets; arithmetic saturates at the helper's i128 limits.
    fn operand_range(&self, expr: &HirExpression) -> Option<range::IntRange> {
        if let Some(value) = const_int_value(expr) {
            return Some((value, value));
        }
        let declared = self.declared_range(expr);
        let HirExpressionKind::Binary(op, lhs, rhs) = &expr.kind else {
            return declared;
        };
        let derived = declared.and(
            self.operand_range(lhs)
                .zip(self.operand_range(rhs))
                .and_then(|(a, b)| binary_range(*op, a, b)),
        );
        match (declared, derived) {
            (Some(d), Some(e)) => {
                let (lo, hi) = (d.0.max(e.0), d.1.min(e.1));
                Some(if lo <= hi { (lo, hi) } else { e })
            }
            (declared, _) => declared,
        }
    }

    /// Recover ranges for default, sized, or saturating integers after access/alias peeling.
    /// Missing types and other representations, including `RangedInt`, have no range here.
    /// The default `Number` contributes its full i64 range, not its initializer's value.
    fn declared_range(&self, expr: &HirExpression) -> Option<range::IntRange> {
        let mut ty = self.types.peel_access_marker(expr.ty?).1;
        while let Type::Alias(_, inner) = self.types.get(ty) {
            ty = *inner;
        }
        match self.types.get(ty) {
            Type::Primitive(Primitive::Int | Primitive::Signed) => {
                NumericWidth::I64.integer_range()
            }
            // `inf` has no range; AIR rejects it by type (`air_unbounded_integer`).
            Type::SizedNumeric(Primitive::Int, width) | Type::SaturatingWord(width) => {
                width.integer_range()
            }
            _ => None,
        }
    }

    /// Refuse unsupported heap integers, rational values, or open-ended list sizes.
    /// `None` is skipped. Once a span is reported, contained spans do not emit another
    /// unbounded-type diagnostic, even if the nested issue would have a different cause.
    fn check_unbounded_type(&mut self, ty: Option<TypeId>, span: Span) {
        let Some(ty) = ty else { return };
        // A nested node inside an already-reported site (a local's own
        // initializer) adds no information.
        let covered = self
            .unbounded_sites
            .iter()
            .any(|site| site.start <= span.start && span.end <= site.end);
        let issue = if self.mentions_unbounded(ty) {
            ISSUE_AIR_UNBOUNDED_INTEGER
        } else if crate::numeric_width::contains_rational_with(self.types, ty, &|def| {
            self.nominal_fields.get(&def).cloned().unwrap_or_default()
        }) {
            DiagnosticId::AirRational
        } else if self.mentions_unbounded_list(ty) {
            ISSUE_AIR_UNBOUNDED_LIST_SIZE
        } else {
            return;
        };
        if covered {
            return;
        }
        self.unbounded_sites.push(span);
        self.reject(span, issue);
    }

    /// Find open-ended ranged arrays through aliases, options, and array wrappers.
    /// Other aggregate kinds are not traversed; ordinary `Array` alone is not an open-ended
    /// size diagnosis here. This is intentionally not a general type-graph visitor.
    fn mentions_unbounded_list(&self, ty: TypeId) -> bool {
        let ty = self.types.peel_access_marker(ty).1;
        match self.types.get(ty) {
            Type::RangedArray { max: None, .. } => true,
            Type::Alias(_, inner) | Type::Option(inner) | Type::Array(inner) => {
                self.mentions_unbounded_list(*inner)
            }
            Type::RangedArray { element, .. } | Type::BoundedArray { element, .. } => {
                self.mentions_unbounded_list(*element)
            }
            _ => false,
        }
    }

    /// Find unbounded integer widths through aliases, options, and ordinary arrays only.
    /// Other containers and nominal aggregate definitions are not recursively inspected.
    fn mentions_unbounded(&self, ty: TypeId) -> bool {
        let ty = self.types.peel_access_marker(ty).1;
        match self.types.get(ty) {
            Type::Alias(_, inner) | Type::Option(inner) | Type::Array(inner) => {
                self.mentions_unbounded(*inner)
            }
            Type::SizedNumeric(Primitive::Int, width) => width.is_unbounded(),
            _ => false,
        }
    }

    /// Append a stable diagnostic without interrupting the enclosing walk.
    fn reject(&mut self, span: Span, id: DiagnosticId) {
        self.errors.push(
            SemanticError::from_id(id, SemanticErrorKind::AirPurityViolation, span)
                .with_arg("lane", "air"),
        );
    }

    /// Add one named detail to the same structured refusal surface used by `reject`.
    fn reject_with_arg(
        &mut self,
        span: Span,
        id: DiagnosticId,
        name: &'static str,
        value: impl Into<String>,
    ) {
        self.errors.push(
            SemanticError::from_id(id, SemanticErrorKind::AirPurityViolation, span)
                .with_arg("lane", "air")
                .with_arg(name, value),
        );
    }

    /// Require a present tensor type; aliases/access markers are normalized by the type helper.
    /// Missing types return `false`, unlike the optional unbounded-type check. Static dimensions,
    /// element types, and intrinsic-specific shape constraints are not checked here.
    fn is_typed_tensor_receiver(&self, receiver: &HirExpression) -> bool {
        receiver
            .ty
            .is_some_and(|ty| crate::tensor_type_directed::is_tensor_type(ty, self.types))
    }

    /// Whether the receiver's static type is a float scalar (`f32`/`f64`-like), the
    /// non-tensor receiver `.detach()` admits. Other scalar kinds stay refused.
    fn is_float_scalar_receiver(&self, receiver: &HirExpression) -> bool {
        receiver.ty.is_some_and(|ty| match self.types.get(ty) {
            Type::Primitive(Primitive::Float) => true,
            Type::SizedNumeric(Primitive::Float, width) => !width.is_unbounded(),
            _ => false,
        })
    }

    /// Whether `ty` normalizes to a tensor whose element is a bounded float
    /// (bare `fractus` or a sized float width, following aliases). Integer-element
    /// tensors — an integer-destination `.round()` — are not float tensors.
    fn is_float_tensor_type(&self, ty: TypeId) -> bool {
        let Type::Tensor(element, _) = crate::tensor_type_directed::normalized_type(ty, self.types)
        else {
            return false;
        };
        self.is_bounded_float_element(*element)
    }

    fn is_bounded_float_element(&self, ty: TypeId) -> bool {
        match self.types.get(ty) {
            Type::Primitive(Primitive::Float) => true,
            Type::SizedNumeric(Primitive::Float, width) => !width.is_unbounded(),
            Type::Alias(_, inner) => self.is_bounded_float_element(*inner),
            _ => false,
        }
    }
}

/// Detect only direct throw expression statements, without descending into nested constructs.
fn block_has_unconditional_throw(block: &HirBlock) -> bool {
    block.statements.iter().any(|stmt| {
        matches!(
            &stmt.kind,
            HirStatementKind::Expr(expr) if matches!(expr.kind, HirExpressionKind::Throw(_))
        )
    })
}

/// Control/value-region forms permitted in statement position without discarding a scalar.
/// Their contents still need the ordinary expression walk; membership is not admission.
fn is_control_expr_statement(expr: &HirExpression) -> bool {
    matches!(
        expr.kind,
        HirExpressionKind::If { .. }
            | HirExpressionKind::Match { .. }
            | HirExpressionKind::PolicyDispatch { .. }
            | HirExpressionKind::Block(_)
            | HirExpressionKind::Handled { .. }
            | HirExpressionKind::Trap(_)
            | HirExpressionKind::CallDefault { .. }
    )
}

/// Whether `callee` targets an AIR-lane local definition, selective AIR import, or namespace AIR export.
pub(super) fn is_air_callable_expr(
    callee: &HirExpression,
    lanes: &RadixLaneMetadata,
    resolver: Option<&crate::Resolver>,
) -> bool {
    match &callee.kind {
        HirExpressionKind::Path(def_id) => {
            lanes.lane_for(*def_id) == Some(RadixLane::Air)
                || resolver.is_some_and(|resolver| {
                    resolver
                        .selective_air_callable(*def_id)
                        .is_some_and(|(ns, member)| resolver.namespace_file_is_air(ns, member))
                })
        }
        HirExpressionKind::Field(object, member) => {
            namespace_method_air_status(object, *member, resolver) == Some(true)
        }
        _ => false,
    }
}

/// Classify `receiver.method` when `receiver` names an imported module namespace:
/// `Some(true)` for exported `RadixLane::Air` callables, `Some(false)` for non-AIR module members,
/// and `None` for non-namespace receivers.
pub(super) fn namespace_method_air_status(
    receiver: &HirExpression,
    method: Symbol,
    resolver: Option<&crate::Resolver>,
) -> Option<bool> {
    let HirExpressionKind::Path(def_id) = &receiver.kind else {
        return None;
    };
    let resolver = resolver?;
    let symbol = resolver.get_symbol(*def_id)?;
    if symbol.kind != crate::SymbolKind::Module {
        return None;
    }
    Some(resolver.namespace_file_is_air_canonical(symbol.name, method))
}

/// Interval result for the covered integer operators; `None` means the operator is not covered.
/// This list is narrower than typechecking's arithmetic support. Division/remainder use helper
/// estimates rather than divisor validation; negative shift counts are not rejected here either.
fn binary_range(op: HirBinOp, a: range::IntRange, b: range::IntRange) -> Option<range::IntRange> {
    Some(match op {
        HirBinOp::Add => range::add(a, b),
        HirBinOp::Sub => range::sub(a, b),
        HirBinOp::Mul => range::mul(a, b),
        HirBinOp::Div => range::floor_div(a, b),
        HirBinOp::Mod => range::floor_rem(a, b),
        HirBinOp::Shl => range::shl(a, b),
        _ => return None,
    })
}
