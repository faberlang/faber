//! Compile-time validation and scalar folding of module constants.
//!
//! Owns admission of top-level bindings through `reject_top_level_bindings`,
//! folding of marked `HirConst::value` initializers, and extraction of portable
//! interface values. Local constant discovery belongs to `local_constants`,
//! which reuses this evaluator on a scratch module. General expression typing,
//! arbitrary function execution, and runtime initialization do not live here.
//!
//! Folding requires typed HIR, its type arena and interner, and optionally the
//! same resolver's installed import interfaces. Definition IDs key a private
//! dependency cache; type IDs and symbols must use those companion arenas.
//! Only marked top-level initializers are rewritten, not constant uses in
//! function bodies. No folded-value side table leaves the pass: later semantic
//! checks and HIR/MIR consumers read the rewritten HIR. `export_value` supplies
//! the smaller scalar-or-flat-list payload carried across file interfaces.
//!
//! Validation evaluates a snapshot in dependency order before any rewrite. A
//! reportable fault returns diagnostics with HIR and the interner unchanged.
//! Otherwise scalar roots or eligible collection children may fold, preserving
//! outer IDs, types, and spans; negative results can require fresh child IDs.
//! A changed initializer is copied to `HirStatic::authored` for Faber re-emission.
//! Success need not mean a literal: admitted non-scalar values stay structural,
//! and deferred `Praefixum` values and their dependents remain unevaluated.
//!
//! The evaluator admits a closed set of HIR forms, not general source execution.
//! Unsupported forms, cycles, overflow, and integer zero division produce
//! structured errors; dependency faults suppress duplicate cascades. Numeric
//! evaluation and materialization limits are documented at their helpers below.
//! `Praefixum` purity/cycle admission belongs to `praefixum`; the module driver's
//! `driver::praefixum` evaluates those bodies through MIR, installs their values,
//! and calls `fold` again for dependent constants. Nothing here reads files,
//! launches processes, or runs user code.

use super::float_literal_fold::rounded_tree;
use crate::file_interface::InterfaceConstValue;
use crate::{Resolver, SemanticError, SemanticErrorKind, SymbolKind, Type, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
use radix_hir::{
    DefId, HirArrayElement, HirBinOp, HirExpression, HirExpressionKind, HirId, HirItemKind,
    HirLiteral, HirModule, HirObjectKey, HirUnOp,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_types::{FloatPolicy, IntPolicy, Primitive, TypeId};

/// Apply the appropriate policy for a compile-time fact or a runtime store.
pub(crate) fn float_store_verdict(
    types: &TypeTable,
    ty: TypeId,
    value: f64,
    fact: bool,
) -> Option<Result<f64, String>> {
    if fact {
        check_float_domain(types, ty, value)
    } else {
        apply_float_store_policy(types, ty, value)
    }
}

/// Construct the common diagnostic for an invalid proven float store.
pub(crate) fn float_store_error(value: f64, slot: String, span: Span) -> SemanticError {
    SemanticError::from_id(
        DiagnosticId::StoreConstantOutOfRange,
        SemanticErrorKind::TypeMismatch,
        span,
    )
    .with_arg("value", format_float_diagnostic_value(value))
    .with_arg("slot", slot)
}

/// Check a constant fact against the declared float domain without clamping.
pub fn check_float_domain(
    types: &TypeTable,
    mut ty: TypeId,
    value: f64,
) -> Option<Result<f64, String>> {
    ty = types.peel_access_marker(ty).1;
    while let Type::Alias(_, inner) = types.get(ty) {
        ty = types.peel_access_marker(*inner).1;
    }
    match types.get(ty) {
        Type::PolicyFloat(policy, width) => {
            let fmt = width.float_format()?;
            let slot = format!(
                "{}<{}>",
                match policy {
                    FloatPolicy::Trapping => "trapping",
                    FloatPolicy::Saturating => "saturating",
                },
                width.faber_spelling("float")
            );
            Some(
                if fmt.trapping_store_fails(value) || value.abs() > fmt.max_finite() {
                    Err(slot)
                } else {
                    Ok(fmt.round_f64(value))
                },
            )
        }
        Type::RangedFloat {
            policy,
            width,
            lo,
            hi,
            hi_inclusive,
        } => {
            let fmt = width.float_format()?;
            let slot = radix_types::ranged_float_display(*policy, *width, *lo, *hi, *hi_inclusive);
            let low = f64::from_bits(*lo);
            let high = f64::from_bits(*hi);
            Some(
                if !value.is_finite()
                    || fmt.trapping_store_fails(value)
                    || value.abs() > fmt.max_finite()
                    || value < low
                    || if *hi_inclusive {
                        value > high
                    } else {
                        value >= high
                    }
                {
                    Err(slot)
                } else {
                    Ok(fmt.round_f64(value))
                },
            )
        }
        _ => None,
    }
}

/// Apply a `trapping` or `saturating` float store policy (ranged or unranged) to
/// a compile-time `f64` value.
///
/// Returns `None` when `ty` is not a policy/ranged binary float type, `Some(Ok(v))`
/// with the rounded/clamped value when the store succeeds, or `Some(Err(slot))`
/// with the slot spelling when the store must fail (any `NaN`, or a `trapping`
/// non-finite / out-of-range value).
pub(crate) fn apply_float_store_policy(
    types: &TypeTable,
    mut ty: TypeId,
    value: f64,
) -> Option<Result<f64, String>> {
    ty = types.peel_access_marker(ty).1;
    while let Type::Alias(_, inner) = types.get(ty) {
        ty = types.peel_access_marker(*inner).1;
    }
    match types.get(ty) {
        Type::PolicyFloat(policy, width) => {
            let fmt = width.float_format()?;
            let policy_word = match policy {
                FloatPolicy::Trapping => "trapping",
                FloatPolicy::Saturating => "saturating",
            };
            let slot = format!("{policy_word}<{}>", width.faber_spelling("float"));
            Some(match policy {
                FloatPolicy::Trapping => {
                    if fmt.trapping_store_fails(value) {
                        Err(slot)
                    } else {
                        Ok(fmt.round_f64(value))
                    }
                }
                FloatPolicy::Saturating => {
                    if value.is_nan() {
                        Err(slot)
                    } else {
                        Ok(fmt.finite_saturating_round_f64(value))
                    }
                }
            })
        }
        Type::RangedFloat {
            policy,
            width,
            lo,
            hi,
            hi_inclusive,
        } => {
            let fmt = width.float_format()?;
            let slot = radix_types::ranged_float_display(*policy, *width, *lo, *hi, *hi_inclusive);
            if value.is_nan() {
                return Some(Err(slot));
            }
            let lo_f = f64::from_bits(*lo);
            let hi_f = f64::from_bits(*hi);
            Some(match policy {
                FloatPolicy::Trapping => {
                    let rounded = fmt.round_f64(value);
                    let in_range = !rounded.is_nan()
                        && rounded >= lo_f
                        && if *hi_inclusive {
                            rounded <= hi_f
                        } else {
                            rounded < hi_f
                        };
                    if !fmt.trapping_store_fails(value) && in_range {
                        Ok(rounded)
                    } else {
                        Err(slot)
                    }
                }
                FloatPolicy::Saturating => {
                    let rounded = fmt.saturating_round_f64(value);
                    if rounded.is_nan() {
                        return Some(Err(slot));
                    }
                    let hi_clamp = if *hi_inclusive {
                        hi_f
                    } else {
                        match fmt.next_below(hi_f) {
                            Some(upper) => upper,
                            None => return Some(Err(slot)),
                        }
                    };
                    if rounded < lo_f {
                        Ok(fmt.round_f64(lo_f))
                    } else if rounded > hi_clamp {
                        Ok(fmt.round_f64(hi_clamp))
                    } else {
                        Ok(rounded)
                    }
                }
            })
        }
        _ => None,
    }
}

use radix_diagnostics::DiagnosticId;

/// An ordinary top-level store cannot become implicit module runtime state.
const ISSUE_TOP_LEVEL_BINDING: DiagnosticId = DiagnosticId::TopLevelBinding;
/// The initializer uses a form, operand domain, or dependency not admitted here.
const ISSUE_NOT_CONSTANT: DiagnosticId = DiagnosticId::ConstantInitializerNotConstant;
/// A local constant dependency revisits an active evaluation.
const ISSUE_CYCLE: DiagnosticId = DiagnosticId::ConstantCycle;
/// Arithmetic, a shift count, or a declared integer store exceeds its bounds.
const ISSUE_OVERFLOW: DiagnosticId = DiagnosticId::ConstantArithmeticOverflow;
/// Integer division or remainder has a zero divisor; floats use finite checks.
const ISSUE_DIVISION_BY_ZERO: DiagnosticId = DiagnosticId::ConstantDivisionByZero;

/// Diagnose top-level constant items that lack the compile-time `statica` marker.
///
/// Supply the interner that owns the HIR names. Returns one
/// `TopLevelBindingForbidden` error (`top_level_binding`, with a `name` argument)
/// per unmarked binding, in item order and at the item span. An empty vector
/// means none were found; this does not validate marked initializers, consult
/// types, or inspect locals and fields. Neither input is changed. `fold` does
/// not call this check, so a caller admitting a whole module must run both.
///
/// # Panics
///
/// May panic if a diagnosed constant's name is outside `interner`.
#[must_use]
pub fn reject_top_level_bindings(hir: &HirModule, interner: &Interner) -> Vec<SemanticError> {
    hir.items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Constant(konst) if konst.statica.is_none() => Some(
                SemanticError::from_id(
                    ISSUE_TOP_LEVEL_BINDING,
                    SemanticErrorKind::TopLevelBindingForbidden,
                    item.span,
                )
                .with_arg("name", interner.resolve(konst.name)),
            ),
            _ => None,
        })
        .collect()
}

/// Validate and fold marked module constants without imported-value lookup.
///
/// Requires typed HIR and its matching type arena and interner, with unique
/// constant definition IDs and room for additional HIR nodes. Paths to module
/// constants use those IDs; only marked top-level declarations enter the
/// dependency environment. Unmarked bindings must be rejected separately by
/// `reject_top_level_bindings`.
///
/// No rewriting occurs if validation produces a diagnostic. Otherwise scalar
/// subexpressions may be replaced and text interned, with collection structure
/// retained and changed initializers copied to `HirStatic::authored`. Existing
/// literal forms and computed `i64::MIN` results stay as-is. Repeated calls can
/// replace the authored snapshot after a further rewrite. This does not update
/// other analysis or presentation tables. Use `fold_with_imports` when namespace
/// constant values must be available.
///
/// # Errors
///
/// Returns `CircularDependency` diagnostics for cycles and
/// `StaticInitializerInvalid` diagnostics for unsupported forms or arithmetic
/// faults. Each carries an `issue`, the owning constant's `name`, and the fault
/// span. Findings follow item order even when dependencies evaluate out of order.
/// Failed dependencies are quiet unless a cycle fault propagates through them.
///
/// An empty vector means no reportable fault, also when no marked constants
/// exist. `Praefixum` initializers and their dependents are left for the driver,
/// not diagnosed. Admitted opaque values need not have a scalar replacement.
/// Thus an empty result does not prove that every initializer was evaluated.
///
/// # Panics
///
/// May panic for out-of-range type IDs or symbols. Alias chains must terminate.
/// Computing the next HIR ID and advancing it use unchecked `u32` arithmetic:
/// exhaustion may panic in overflow-checked builds or wrap otherwise. Callers
/// must leave ID headroom even when no replacement ultimately needs a child.
pub fn fold(hir: &mut HirModule, types: &TypeTable, interner: &mut Interner) -> Vec<SemanticError> {
    fold_inner(hir, types, interner, None, false, None, None, None, false).0
}

/// Refold after successful comptime execution. Dependent float expressions and
/// bindings round at their own widths; literal-only trees retain their existing
/// exact-tree treatment. The mutation and diagnostic contracts match [`fold`].
///
/// # Panics
///
/// Has the same arena and HIR-ID headroom requirements as [`fold`].
pub fn fold_after_comptime(
    hir: &mut HirModule,
    types: &TypeTable,
    interner: &mut Interner,
) -> Vec<SemanticError> {
    fold_inner(hir, types, interner, None, false, None, None, None, true).0
}

/// Fold module constants with imported scalar values from installed interfaces.
///
/// Has the same input, mutation, deferred-value, and ID-headroom contracts as
/// [`fold`]. The resolver must belong to this HIR and expose canonical
/// namespace/member names in the same interner. Only values already carried by
/// an interface are available: this does not load files, evaluate foreign code,
/// or independently recheck member access. Lookup recognizes a direct
/// `module.member` expression, not arbitrary projections or calls. Imported
/// lists are accepted as opaque, not materialized into local literals.
///
/// # Errors
///
/// Returns the diagnostics described by [`fold`]. A namespace member without a
/// carried constant payload is not constant here, even if its provider source
/// could compute one. A missing interface is not a request to load that source.
///
/// # Panics
///
/// Has the same invalid-handle and HIR-ID-exhaustion conditions as [`fold`].
pub fn fold_with_imports(
    hir: &mut HirModule,
    types: &TypeTable,
    interner: &mut Interner,
    resolver: &Resolver,
) -> Vec<SemanticError> {
    fold_inner(
        hir,
        types,
        interner,
        Some(resolver),
        false,
        None,
        None,
        None,
        false,
    )
    .0
}

/// Validate local constants while preserving width-parameter members symbolically.
///
/// Returns the reportable diagnostics and, separately, the marked locals whose
/// initializer can only be checked against a concrete width witness: those are
/// quiet at admission and must be re-evaluated when their template is
/// specialized. Concrete instance evaluation supplies its required scalar
/// locals and the module's fresh-node cursor for any published literal children.
pub(super) fn fold_local_constants(
    hir: &mut HirModule,
    types: &TypeTable,
    interner: &mut Interner,
    resolver: &Resolver,
    width_params: Option<&super::local_constants::WidthParams>,
    required_scalars: Option<&FxHashSet<DefId>>,
    next_id: Option<&mut u32>,
) -> (Vec<SemanticError>, Vec<DefId>) {
    fold_inner(
        hir,
        types,
        interner,
        Some(resolver),
        false,
        width_params,
        required_scalars,
        next_id,
        false,
    )
}

/// Fold module constants and class field defaults with imported scalar values,
/// optionally keeping authored field-default HIR intact for source-preserving
/// targets while still validating constant store policies (such as `NaN` or
/// trapping out-of-range refusals).
pub fn fold_with_imports_preserving_field_defaults(
    hir: &mut HirModule,
    types: &TypeTable,
    interner: &mut Interner,
    resolver: &Resolver,
    preserve_field_defaults: bool,
) -> Vec<SemanticError> {
    fold_inner(
        hir,
        types,
        interner,
        Some(resolver),
        preserve_field_defaults,
        None,
        None,
        None,
        false,
    )
    .0
}

/// Extract the interface payload of a typed, normally already-folded initializer.
///
/// Uses `value`'s expression types from `types` and string symbols from
/// `interner`; `declared`, when present, adds the constant store's integer range
/// check. `None` for `declared` skips that extra check, not expression typing.
/// Inputs are not mutated and no local or imported dependency environment is
/// installed, so unresolved constant references cannot be followed here.
///
/// Returns a scalar or text payload, or a list whose elements each evaluate to a
/// scalar or text, preserving element order. Nested list literals recurse, so
/// list-of-list constants keep their value. An empty literal list exports as an
/// empty list. Returns `None` for evaluation/range failures, deferred values,
/// other opaque literals, non-list collections, spreads, holes, or non-scalar
/// list elements. `None` means no portable value, not a null value;
/// the owning interface may still carry the constant's type. Failure is
/// intentionally silent: no diagnostics are returned by this probe.
///
/// # Panics
///
/// May panic for out-of-range type IDs or symbols. Alias chains must terminate.
#[must_use]
pub fn export_value(
    value: &HirExpression,
    declared: Option<TypeId>,
    types: &TypeTable,
    interner: &Interner,
) -> Option<InterfaceConstValue> {
    let mut evaluator = Evaluator {
        types,
        imports: None,
        inits: FxHashMap::default(),
        state: FxHashMap::default(),
        allow_nonfinite_float: false,
        width_params: None,
        width_owner: None,
        concrete_local_fold: false,
        round_float_ops: false,
    };
    let allow_nonfinite = declared.is_some_and(|ty| evaluator.is_policy_float(ty));
    evaluator.allow_nonfinite_float = allow_nonfinite;
    let eval_res = evaluator.eval(value, interner);
    evaluator.allow_nonfinite_float = false;
    let folded = eval_res
        .and_then(|folded| evaluator.fit_slot(folded, declared, value.span))
        .ok()?;
    match folded {
        Value::Opaque => export_list(&mut evaluator, value, interner),
        scalar => scalar_value(scalar),
    }
}

/// Convert the scalar evaluator domain to the interface domain; opaque has no
/// payload here, since list extraction needs the original expression tree.
fn scalar_value(value: Value) -> Option<InterfaceConstValue> {
    match value {
        Value::Int(v) => Some(InterfaceConstValue::Int(v)),
        Value::Float(v) => Some(InterfaceConstValue::Float(v)),
        Value::Bool(b) => Some(InterfaceConstValue::Bool(b)),
        Value::Text(text) => Some(InterfaceConstValue::Text(text)),
        Value::Opaque | Value::Symbolic(..) => None,
    }
}

/// A list literal whose every element folds to a scalar, text, or nested list, as
/// the interface value of a list constant. Spreads, holes and other non-scalar
/// elements leave the constant value-less.
fn export_list(
    evaluator: &mut Evaluator<'_>,
    value: &HirExpression,
    interner: &Interner,
) -> Option<InterfaceConstValue> {
    let HirExpressionKind::Array(elements) = &value.kind else {
        return None;
    };
    let mut items = Vec::with_capacity(elements.len());
    for element in elements {
        let HirArrayElement::Expr(inner) = element else {
            return None;
        };
        // A nested list literal recurses: the interface value is recursive, and a
        // consumer rebuilds the inner list at its own element type.
        if matches!(inner.kind, HirExpressionKind::Array(_)) {
            items.push(export_list(evaluator, inner, interner)?);
            continue;
        }
        let folded = evaluator
            .eval(inner, interner)
            .and_then(|folded| evaluator.fit_slot(folded, inner.ty, inner.span))
            .ok()?;
        items.push(scalar_value(folded)?);
    }
    Some(InterfaceConstValue::List(items))
}

/// Validate a frozen dependency graph before making any observable rewrite.
/// `imports == None` disables namespace lookup but not local dependencies.
fn fold_inner(
    hir: &mut HirModule,
    types: &TypeTable,
    interner: &mut Interner,
    imports: Option<&Resolver>,
    preserve_field_defaults: bool,
    width_params: Option<&super::local_constants::WidthParams>,
    required_scalars: Option<&FxHashSet<DefId>>,
    next_id: Option<&mut u32>,
    round_float_ops: bool,
) -> (Vec<SemanticError>, Vec<DefId>) {
    // Snapshotting lets dependency evaluation remain independent of source order
    // and prevents a rewritten initializer from changing another evaluation.
    let mut inits = FxHashMap::default();
    let mut order = Vec::new();
    let mut has_field_defaults = false;
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Constant(konst) if konst.statica.is_some() => {
                inits.insert(item.def_id, (konst.name, konst.value.clone(), konst.ty));
                order.push(item.def_id);
            }
            HirItemKind::Struct(struct_item)
                if struct_item.fields.iter().any(|f| f.init.is_some()) =>
            {
                has_field_defaults = true;
            }
            _ => {}
        }
    }
    if order.is_empty() && !has_field_defaults {
        return (Vec::new(), Vec::new());
    }

    let mut evaluator = Evaluator {
        types,
        imports,
        inits,
        state: FxHashMap::default(),
        allow_nonfinite_float: false,
        width_params,
        width_owner: None,
        concrete_local_fold: required_scalars.is_some(),
        round_float_ops,
    };
    // Keep a source-order list alongside the lookup map: DFS may evaluate a
    // later declaration first, but diagnostic ordering must not depend on the
    // hash map or on which dependent happened to reach a faulty initializer.
    let mut errors = Vec::new();
    let mut unresolved = None;
    for def_id in &order {
        let result = evaluator.eval_static(*def_id, interner);
        let required_scalar = required_scalars.is_some_and(|required| required.contains(def_id));
        let fault = match result {
            Ok(Value::Opaque | Value::Symbolic(..)) if required_scalar => Some(Fault::at(
                ISSUE_NOT_CONSTANT,
                evaluator.inits[def_id].1.span,
            )),
            Err(fault) if required_scalar && fault.is_quiet() => {
                unresolved.get_or_insert((*def_id, fault.span));
                None
            }
            Err(fault) if !fault.is_quiet() => Some(fault),
            _ => None,
        };
        if let Some(fault) = fault {
            let name = evaluator.inits[def_id].0;
            let kind = if fault.issue == ISSUE_CYCLE {
                SemanticErrorKind::CircularDependency
            } else {
                SemanticErrorKind::StaticInitializerInvalid
            };
            let mut error = SemanticError::from_id(fault.issue, kind, fault.span)
                .with_arg("name", interner.resolve(name));
            if fault.issue == DiagnosticId::StoreConstantOutOfRange {
                let init = evaluator.inits[def_id].1.clone();
                let ty = evaluator.inits[def_id].2;
                let value = evaluator.eval(&init, interner).ok();
                let value = match value {
                    Some(Value::Int(v)) => v.to_string(),
                    Some(Value::Float(v)) => format_float_diagnostic_value(v),
                    _ => evaluator
                        .eval_magnus(&init, interner)
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "?".to_owned()),
                };
                let slot = ty
                    .map(|ty| match evaluator.class(Some(ty)) {
                        Some(Class::Int { .. }) => int_slot_spelling(types, ty),
                        _ => check_float_domain(types, ty, f64::NAN)
                            .and_then(Result::err)
                            .unwrap_or_else(|| "?".to_owned()),
                    })
                    .unwrap_or_else(|| "?".to_owned());
                error = error.with_arg("value", value).with_arg("slot", slot);
            }
            errors.push(error);
        }
    }
    if errors.is_empty()
        && let Some((def, span)) = unresolved
    {
        errors.push(
            SemanticError::from_id(
                ISSUE_NOT_CONSTANT,
                SemanticErrorKind::StaticInitializerInvalid,
                span,
            )
            .with_arg("name", interner.resolve(evaluator.inits[&def].0)),
        );
    }
    let deferred = order
        .iter()
        .copied()
        .filter(|def| {
            width_params.is_some_and(|params| params.owner(*def).is_some())
                && matches!(
                    evaluator.state.get(def),
                    Some(State::Done(Ok(Value::Symbolic(..))))
                )
        })
        .collect::<Vec<_>>();
    if !errors.is_empty() || !deferred.is_empty() {
        return (errors, deferred);
    }

    // Evaluate constant expressions in class field defaults and class `const`
    // members against their declared destination store policies (`trapping`,
    // `saturating`, `wrapping`), so non-literal constant trees (such as
    // `const f32 X = 2.5` or `Z / Z`) fold and diagnose identically to literals.
    let mut folded_field_defaults: Vec<(usize, usize, Value, TypeId)> = Vec::new();
    for (item_idx, item) in hir.items.iter().enumerate() {
        let HirItemKind::Struct(struct_item) = &item.kind else {
            continue;
        };
        for (field_idx, field) in struct_item.fields.iter().enumerate() {
            let Some(init) = &field.init else {
                continue;
            };
            let (eval_expr, slot_ty) = field_default_store_slot(init, field.ty);
            let Some(class) = evaluator.class(Some(slot_ty)) else {
                continue;
            };
            if !matches!(
                class,
                Class::Int { .. } | Class::Float { policy_ty: Some(_) }
            ) {
                continue;
            }
            let prev_nonfinite = evaluator.allow_nonfinite_float;
            evaluator.allow_nonfinite_float = evaluator.is_policy_float(slot_ty);
            let eval_res = evaluator.eval(eval_expr, interner);
            evaluator.allow_nonfinite_float = prev_nonfinite;
            let eval_res = match eval_res {
                Err(fault) if fault.issue == ISSUE_OVERFLOW => evaluator.fit_fact_result(
                    Err(fault),
                    eval_expr,
                    Some(slot_ty),
                    init.span,
                    interner,
                ),
                result => result,
            };
            match eval_res {
                Err(fault)
                    if matches!(
                        fault.issue,
                        ISSUE_NOT_CONSTANT | ISSUE_DEPENDENCY | ISSUE_DEFERRED | ISSUE_CYCLE
                    ) => {}
                Err(fault) if fault.issue == DiagnosticId::StoreConstantOutOfRange => {
                    let value = evaluator
                        .eval_magnus(eval_expr, interner)
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "?".to_owned());
                    errors.push(
                        SemanticError::from_id(
                            fault.issue,
                            SemanticErrorKind::TypeMismatch,
                            fault.span,
                        )
                        .with_arg("value", value)
                        .with_arg("slot", int_slot_spelling(types, slot_ty)),
                    );
                }
                Err(fault) => {
                    errors.push(
                        SemanticError::from_id(
                            fault.issue,
                            SemanticErrorKind::StaticInitializerInvalid,
                            fault.span,
                        )
                        .with_arg("name", interner.resolve(field.name)),
                    );
                }
                Ok(value) => match (value, class) {
                    (Value::Int(v), Class::Int { lo, hi, .. }) => {
                        if v < lo || v > hi {
                            errors.push(
                                SemanticError::from_id(
                                    DiagnosticId::StoreConstantOutOfRange,
                                    SemanticErrorKind::TypeMismatch,
                                    init.span,
                                )
                                .with_arg("value", v.to_string())
                                .with_arg("slot", int_slot_spelling(types, slot_ty)),
                            );
                        } else {
                            folded_field_defaults.push((
                                item_idx,
                                field_idx,
                                Value::Int(v),
                                slot_ty,
                            ));
                        }
                    }
                    (
                        Value::Float(v),
                        Class::Float {
                            policy_ty: Some(policy_ty),
                        },
                    ) => match check_float_domain(types, policy_ty, v) {
                        Some(Err(slot_spelling)) => {
                            errors.push(
                                SemanticError::from_id(
                                    DiagnosticId::StoreConstantOutOfRange,
                                    SemanticErrorKind::TypeMismatch,
                                    init.span,
                                )
                                .with_arg("value", format_float_diagnostic_value(v))
                                .with_arg("slot", slot_spelling),
                            );
                        }
                        Some(Ok(folded)) => {
                            folded_field_defaults.push((
                                item_idx,
                                field_idx,
                                Value::Float(folded),
                                slot_ty,
                            ));
                        }
                        None => {}
                    },
                    _ => {}
                },
            }
        }
    }
    if !errors.is_empty() {
        return (errors, deferred);
    }

    // Reuse every cached result, including quiet failures. Empty `inits` is safe
    // here because all module constants have already reached a cached state.
    let state = std::mem::take(&mut evaluator.state);
    let mut rewriter = Rewriter {
        evaluator: Evaluator {
            types,
            imports,
            inits: FxHashMap::default(),
            state,
            allow_nonfinite_float: false,
            width_params,
            width_owner: None,
            concrete_local_fold: required_scalars.is_some(),
            round_float_ops,
        },
        next_id: next_id
            .as_deref()
            .copied()
            .unwrap_or_else(|| max_hir_id(hir) + 1),
    };
    for item in &mut hir.items {
        let HirItemKind::Constant(konst) = &mut item.kind else {
            continue;
        };
        let Some(statica) = konst.statica.as_mut() else {
            continue;
        };
        let authored = konst.value.clone();
        if rewriter.rewrite_root(
            &mut konst.value,
            konst.ty,
            interner,
            required_scalars.is_some_and(|ids| ids.contains(&item.def_id)),
        ) {
            statica.authored = Some(Box::new(authored));
        }
    }
    if !preserve_field_defaults {
        for (item_idx, field_idx, folded, slot_ty) in folded_field_defaults {
            if folded == Value::Int(i128::from(i64::MIN)) {
                continue;
            }
            if let HirItemKind::Struct(struct_item) = &mut hir.items[item_idx].kind
                && let Some(init) = struct_item.fields[field_idx].init.as_mut()
            {
                if is_literal_form(init) && literal_matches_value(init, &folded) {
                    continue;
                }
                *init = rewriter.materialize_with_type(folded, init, slot_ty, interner);
            }
        }
    }
    if let Some(next_id) = next_id {
        *next_id = rewriter.next_id;
    }
    (Vec::new(), deferred)
}

/// Peel an outer implicit store conversion on a class field default so the
/// underlying constant expression can be evaluated and checked directly against
/// its destination slot type.
fn field_default_store_slot<'a>(
    expr: &'a HirExpression,
    field_ty: TypeId,
) -> (&'a HirExpression, TypeId) {
    if let HirExpressionKind::Conversion {
        source,
        target: radix_hir::HirConversionTarget::Type(target),
        route: None,
        recovery: None,
        implicit: Some(_),
        ..
    } = &expr.kind
    {
        (source, *target)
    } else {
        (expr, field_ty)
    }
}

/// Diagnostic spelling for a bounded integer slot (`u8`, `trapping<u8, 10 … 200>`, etc.).
fn int_slot_spelling(types: &TypeTable, mut ty: TypeId) -> String {
    loop {
        ty = types.peel_access_marker(ty).1;
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            Type::Primitive(Primitive::Int | Primitive::Signed) => return "signed".to_owned(),
            Type::SizedNumeric(Primitive::Int, width) => {
                return format!("{width:?}").to_lowercase();
            }
            Type::SaturatingWord(width) => {
                return format!("saturating<{}>", format!("{width:?}").to_lowercase());
            }
            Type::ModularWord(width) => {
                return format!("wrapping<{}>", format!("{width:?}").to_lowercase());
            }
            Type::RangedInt {
                policy,
                width,
                lo,
                hi,
            } => {
                let word = match policy {
                    IntPolicy::Trapping => "trapping",
                    IntPolicy::Saturating => "saturating",
                    IntPolicy::Wrapping => "wrapping",
                };
                return format!(
                    "{word}<{}, {lo} … {hi}>",
                    format!("{width:?}").to_lowercase()
                );
            }
            _ => return "int".to_owned(),
        }
    }
}

/// Diagnostic spelling for an evaluated float value in `StoreConstantOutOfRange`.
fn format_float_diagnostic_value(value: f64) -> String {
    if value.is_nan() {
        "NaN".to_owned()
    } else if value.is_infinite() {
        if value.is_sign_negative() {
            "-∞".to_owned()
        } else {
            "∞".to_owned()
        }
    } else {
        value.to_string()
    }
}

// EVALUATION

/// Marker issue: a static failed because a static it references failed.
/// The referenced static carries the diagnostic; this one stays quiet.
const ISSUE_DEPENDENCY: DiagnosticId = DiagnosticId::ConstantDependency;

/// Quiet marker for a `Praefixum` initializer. The driver evaluates it through
/// MIR after analysis and refolds; dependents stay quiet until that happens.
const ISSUE_DEFERRED: DiagnosticId = DiagnosticId::ConstantDeferred;

/// Evaluation domain: materializable scalars plus admitted opaque values.
/// `Opaque` is success without a scalar payload, not failed or deferred analysis.
#[derive(Debug, Clone, PartialEq)]
enum Value {
    /// Exact integer carrier, range-checked by `fit` after each expression.
    Int(i128),
    /// Floating result carried in `f64`. A literal-only tree carries its
    /// exactly rounded value (rounded once at the tree's width); other
    /// float arithmetic is computed per operation in `f64`, even for
    /// narrower floating types.
    Float(f64),
    /// Boolean literal or comparison result.
    Bool(bool),
    /// Owned text, interned only when rewriting constructs a new literal.
    Text(String),
    /// A constant with no scalar fold: a collection literal of constants,
    /// `nihil`, a JSON/regex/ascii/bytes literal, or a decimal-width value.
    Opaque,
    /// A checked numeric parameter member awaiting specialization.
    Symbolic(ScalarKind, TypeId),
}

/// Internal failure transported until the owning constant supplies its name.
#[derive(Debug, Clone, Copy)]
struct Fault {
    /// Diagnostic ID, or a quiet dependency/deferred marker.
    issue: DiagnosticId,
    /// Offending expression; a cycle may initially use the empty span at zero.
    span: Span,
}

impl Fault {
    /// Attach a diagnostic ID to its expression without emitting a diagnostic yet.
    fn at(issue: DiagnosticId, span: Span) -> Self {
        Self { issue, span }
    }

    /// Whether the fault is a quiet marker: a failed dependency carries its own
    /// diagnostic elsewhere, and a deferred initializer waits for its witness.
    fn is_quiet(&self) -> bool {
        self.issue == ISSUE_DEPENDENCY || self.issue == ISSUE_DEFERRED
    }
}

/// DFS state distinguishes a back edge from reuse of an evaluated dependency.
enum State {
    /// The constant is on the active dependency stack, so revisiting is a cycle.
    InProgress,
    /// Evaluated; a failure keeps the static's own fault so it is reported
    /// even when a dependent evaluated it first.
    Done(Result<Value, Fault>),
}

/// The scalar class a node's type folds as, if any.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Class {
    /// Inclusive store bounds and destination store policy (not intermediate bounds).
    Int {
        policy: IntPolicy,
        lo: i128,
        hi: i128,
    },
    /// Binary floating-point operations use the evaluator's `f64` carrier.
    /// `policy_ty` is `Some(ty)` for `PolicyFloat` / `RangedFloat` cells.
    Float { policy_ty: Option<TypeId> },
    /// Boolean scalar class.
    Bool,
    /// Text scalar class.
    Text,
}

/// Snapshot-based, memoized evaluator; never mutates the HIR or interner.
struct Evaluator<'a> {
    /// Arena owning all expression and declared types.
    types: &'a TypeTable,
    /// Resolver whose installed file interfaces supply imported constants;
    /// `None` disables imported lookup without disabling local references.
    imports: Option<&'a Resolver>,
    /// Constant name, cloned initializer, and optional declared store type.
    /// `None` for the type skips the extra declared integer-slot range check.
    inits: FxHashMap<DefId, (Symbol, HirExpression, Option<TypeId>)>,
    /// Absence means not visited; a cached fault remains attached to its owner.
    state: FxHashMap<DefId, State>,
    /// When true, non-finite float intermediates pass through `fit` so the
    /// enclosing policy float slot (`fit_slot`) can clamp `±∞` or reject `NaN`.
    allow_nonfinite_float: bool,
    /// Numeric type parameter identities admitted by the local-constant pass.
    width_params: Option<&'a super::local_constants::WidthParams>,
    width_owner: Option<DefId>,
    concrete_local_fold: bool,
    /// Round intermediate float values only in the post-comptime refold.
    round_float_ops: bool,
}

/// Scalar carriers available in the static evaluator. A sample identifies which
/// operator dispatch will apply after substitution, not the expression's value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScalarKind {
    Int,
    Float,
    Bool,
}

impl Value {
    fn sample(&self) -> Self {
        match self {
            Self::Int(_) | Self::Symbolic(ScalarKind::Int, _) => Self::Int(1),
            Self::Float(_) | Self::Symbolic(ScalarKind::Float, _) => Self::Float(1.0),
            Self::Bool(_) | Self::Symbolic(ScalarKind::Bool, _) => Self::Bool(true),
            other => other.clone(),
        }
    }
}

fn scalar_family(family: radix_syntax::NumericParamKind) -> Option<ScalarKind> {
    use radix_syntax::NumericParamKind;
    match family {
        NumericParamKind::Signed | NumericParamKind::Unsigned => Some(ScalarKind::Int),
        NumericParamKind::Float => Some(ScalarKind::Float),
        _ => None,
    }
}

impl Evaluator<'_> {
    /// Whether `ty` (peeling aliases and access markers) is a policy/ranged binary float.
    fn is_policy_float(&self, ty: TypeId) -> bool {
        matches!(
            self.class(Some(ty)),
            Some(Class::Float { policy_ty: Some(_) })
        )
    }

    /// Evaluate one known constant, caching its own success or fault.
    /// The definition must occur in `inits` unless a completed state is cached;
    /// an unknown definition would panic at the initializer-map index.
    fn eval_static(&mut self, def_id: DefId, interner: &Interner) -> Result<Value, Fault> {
        let init = match self.state.get(&def_id) {
            Some(State::Done(Ok(value))) => return Ok(value.clone()),
            Some(State::Done(Err(fault))) => return Err(*fault),
            Some(State::InProgress) => return Err(Fault::at(ISSUE_CYCLE, Span::new(0, 0))),
            None => self.inits[&def_id].1.clone(),
        };
        let declared = self.inits.get(&def_id).and_then(|entry| entry.2);
        self.state.insert(def_id, State::InProgress);
        let prev_nonfinite = self.allow_nonfinite_float;
        let previous_owner = self.width_owner;
        self.width_owner = self.width_params.and_then(|params| params.owner(def_id));
        self.allow_nonfinite_float = declared.is_some_and(|ty| self.is_policy_float(ty));
        // A root implicit conversion is the destination store inserted by
        // typechecking, not an authored conversion. Inspect its source before
        // applying any policy so an `=` fact cannot be silently clamped.
        let fact = if let HirExpressionKind::Conversion {
            source,
            implicit: Some(_),
            ..
        } = &init.kind
        {
            source.as_ref()
        } else {
            &init
        };
        let eval_res = self.eval(fact, interner);
        self.allow_nonfinite_float = prev_nonfinite;
        let result = self.fit_fact_result(eval_res, fact, declared, init.span, interner);
        let result = result.map(|value| self.round_float(value, declared));
        self.width_owner = previous_owner;
        // Cache the owner's original fault before any reference maps it to a
        // quiet dependency fault. Otherwise a forward dependent could consume
        // the only reportable error before the outer item-order loop sees it.
        self.state.insert(def_id, State::Done(result.clone()));
        result
    }

    fn fit_fact_result(
        &mut self,
        result: Result<Value, Fault>,
        expr: &HirExpression,
        declared: Option<TypeId>,
        span: Span,
        interner: &Interner,
    ) -> Result<Value, Fault> {
        match result {
            Ok(value) => self.fit_fact(value, declared, span),
            Err(fault) if fault.issue == ISSUE_OVERFLOW => {
                if let (Some(Class::Int { lo, hi, .. }), Some(exact)) =
                    (self.class(declared), self.eval_magnus(expr, interner))
                {
                    use radix_types::Magnus;
                    if exact.to_i128().is_none() && (lo == i128::MIN || hi == i128::MAX) {
                        return Err(fault);
                    }
                    if exact < Magnus::from_i128(lo) || exact > Magnus::from_i128(hi) {
                        Err(Fault::at(DiagnosticId::StoreConstantOutOfRange, span))
                    } else if let Some(value) = exact.to_i128() {
                        Ok(Value::Int(value))
                    } else {
                        Err(fault)
                    }
                } else {
                    Err(fault)
                }
            }
            Err(fault) => Err(fault),
        }
    }

    /// A constant declaration is a domain fact, not a policy store.
    fn fit_fact(&self, value: Value, declared: Option<TypeId>, span: Span) -> Result<Value, Fault> {
        match (value, self.class(declared)) {
            (Value::Int(v), Some(Class::Int { lo, hi, .. })) if v < lo || v > hi => {
                Err(Fault::at(DiagnosticId::StoreConstantOutOfRange, span))
            }
            (
                Value::Float(v),
                Some(Class::Float {
                    policy_ty: Some(ty),
                }),
            ) => match check_float_domain(self.types, ty, v) {
                Some(Ok(v)) => Ok(Value::Float(v)),
                Some(Err(_)) => Err(Fault::at(DiagnosticId::StoreConstantOutOfRange, span)),
                None => Ok(Value::Float(v)),
            },
            (value, _) => self.fit_slot(value, declared, span),
        }
    }

    /// Apply a saturating or wrapping integer store policy to an exact
    /// arbitrary-precision intermediate that overflowed the 64-bit carrier.
    fn fit_magnus_policy(&self, exact: &radix_types::Magnus, slot_ty: TypeId) -> Option<Value> {
        use radix_types::Magnus;
        match self.class(Some(slot_ty)) {
            Some(Class::Int {
                policy: IntPolicy::Saturating,
                lo,
                hi,
            }) => exact
                .clone()
                .clamp(Magnus::from_i128(lo), Magnus::from_i128(hi))
                .to_i128()
                .map(Value::Int),
            Some(Class::Int {
                policy: IntPolicy::Wrapping,
                lo,
                hi,
            }) => {
                let lo_m = Magnus::from_i128(lo);
                let span = Magnus::from_i128(hi - lo + 1);
                let offset = (exact - &lo_m).mod_floor(&span).ok()?;
                (&lo_m + &offset).to_i128().map(Value::Int)
            }
            _ => None,
        }
    }

    /// Evaluate an exact integer constant tree in arbitrary precision so
    /// saturating and wrapping stores can fold out-of-64-bit intermediates
    /// without discarding the authored HIR during typecheck.
    fn eval_magnus(
        &mut self,
        expr: &HirExpression,
        interner: &Interner,
    ) -> Option<radix_types::Magnus> {
        use radix_types::Magnus;
        match &expr.kind {
            HirExpressionKind::Literal(HirLiteral::Int(v)) => Some(Magnus::from_u64(*v)),
            HirExpressionKind::Literal(HirLiteral::BigInt(digits)) => digits.parse::<Magnus>().ok(),
            HirExpressionKind::Path(def_id) => match self.eval_static(*def_id, interner) {
                Ok(Value::Int(v)) => Some(Magnus::from_i128(v)),
                _ => None,
            },
            HirExpressionKind::Field(object, member) => {
                match self.imported_value(object, *member) {
                    Some(Value::Int(v)) => Some(Magnus::from_i128(v)),
                    _ => None,
                }
            }
            HirExpressionKind::Widen { operand, .. } => self.eval_magnus(operand, interner),
            HirExpressionKind::Unary(HirUnOp::Neg, inner) => {
                Some(-self.eval_magnus(inner, interner)?)
            }
            HirExpressionKind::Unary(HirUnOp::BitNot, inner) => {
                Some(self.eval_magnus(inner, interner)?.bit_not())
            }
            HirExpressionKind::Binary(op, lhs, rhs) => {
                let a = self.eval_magnus(lhs, interner)?;
                let b = self.eval_magnus(rhs, interner)?;
                super::typecheck::integer_range::fold_const_binary(*op, &a, &b)
            }
            _ => None,
        }
    }

    /// Apply a declared store's integer or float policy (`trapping`, `saturating`,
    /// `wrapping`) to an evaluated constant value.
    /// `None` or an unclassified type adds no check; other value kinds pass
    /// through. Expression intermediates use `fit`'s wider bounds instead.
    fn fit_slot(&self, value: Value, declared: Option<TypeId>, span: Span) -> Result<Value, Fault> {
        if let Value::Symbolic(_, source_ty) = value {
            if self.width_owner.is_some() {
                return self.symbolic(declared, span);
            }
            // Outside a materializable template, preserve admission for
            // direct members and their copies only (no new witness-time work).
            return if declared == Some(source_ty)
                && matches!(self.types.get(source_ty), Type::Param(_))
            {
                Ok(value)
            } else {
                Err(Fault::at(ISSUE_NOT_CONSTANT, span))
            };
        }
        if let Some(family) = self.param_family(declared) {
            use radix_syntax::NumericParamKind;
            // Values outside the range shared by all admitted widths have a
            // witness-specific store, even when the arithmetic itself is known.
            let needs_width = match (&value, family) {
                (Value::Int(v), NumericParamKind::Signed) => !(-2..=1).contains(v),
                (Value::Int(v), NumericParamKind::Unsigned) => !(0..=1).contains(v),
                (Value::Float(v), NumericParamKind::Float) => {
                    v.is_finite() && v.abs() > radix_types::FloatFormat::F16.max_finite()
                }
                _ => false,
            };
            if needs_width {
                return self.symbolic(declared, span);
            }
        }
        match (value, self.class(declared)) {
            (Value::Int(v), Some(Class::Int { policy, lo, hi })) => match policy {
                IntPolicy::Trapping => {
                    if v < lo || v > hi {
                        Err(Fault::at(ISSUE_OVERFLOW, span))
                    } else {
                        Ok(Value::Int(v))
                    }
                }
                IntPolicy::Saturating => Ok(Value::Int(v.clamp(lo, hi))),
                IntPolicy::Wrapping => {
                    let span_len = hi - lo + 1;
                    Ok(Value::Int(lo + (v - lo).rem_euclid(span_len)))
                }
            },
            (
                Value::Float(v),
                Some(Class::Float {
                    policy_ty: Some(ty),
                }),
            ) => match apply_float_store_policy(self.types, ty, v) {
                Some(Ok(folded)) => Ok(Value::Float(folded)),
                Some(Err(_)) => Err(Fault::at(ISSUE_OVERFLOW, span)),
                None => Ok(Value::Float(v)),
            },
            (value, _) => Ok(value),
        }
    }

    fn param_family(&self, ty: Option<TypeId>) -> Option<radix_syntax::NumericParamKind> {
        let mut ty = ty?;
        let name = loop {
            match self.types.get(self.types.peel_access_marker(ty).1) {
                Type::Alias(_, inner) => ty = *inner,
                Type::Param(name) => break *name,
                _ => return None,
            }
        };
        self.width_params?.family(self.width_owner?, name)
    }

    fn scalar(&self, ty: Option<TypeId>) -> Option<ScalarKind> {
        match self.class(ty) {
            Some(Class::Int { .. }) => Some(ScalarKind::Int),
            Some(Class::Float { .. }) => Some(ScalarKind::Float),
            Some(Class::Bool) => Some(ScalarKind::Bool),
            _ => self.param_family(ty).and_then(scalar_family),
        }
    }

    fn symbolic(&self, ty: Option<TypeId>, span: Span) -> Result<Value, Fault> {
        ty.zip(self.scalar(ty))
            .map(|(ty, kind)| Value::Symbolic(kind, ty))
            .ok_or(Fault::at(ISSUE_NOT_CONSTANT, span))
    }

    /// Peel aliases to identify supported scalar carriers, bounds, and store policies.
    /// Missing types, unbounded integer widths, and unsupported kinds yield
    /// `None`. Alias chains are assumed to be well formed by earlier analysis.
    fn class(&self, ty: Option<TypeId>) -> Option<Class> {
        let mut ty = ty?;
        loop {
            ty = self.types.peel_access_marker(ty).1;
            match self.types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                Type::Primitive(Primitive::Int | Primitive::Signed) => {
                    return Some(Class::Int {
                        policy: IntPolicy::Trapping,
                        lo: i128::from(i64::MIN),
                        hi: i128::from(i64::MAX),
                    });
                }
                Type::Primitive(Primitive::Unsigned) => {
                    return Some(Class::Int {
                        policy: IntPolicy::Trapping,
                        lo: 0,
                        hi: i128::from(u64::MAX),
                    });
                }
                Type::SizedNumeric(Primitive::Int, width) => {
                    // Fixed widths beyond the i128 carrier still cover its
                    // representable values; inf remains deliberately opaque.
                    let (lo, hi) = width.integer_range().or_else(|| match width {
                        radix_types::NumericWidth::SignedBits(bits) if *bits > 128 => {
                            Some((i128::MIN, i128::MAX))
                        }
                        radix_types::NumericWidth::UnsignedBits(bits) if *bits >= 128 => {
                            Some((0, i128::MAX))
                        }
                        _ => None,
                    })?;
                    return Some(Class::Int {
                        policy: IntPolicy::Trapping,
                        lo,
                        hi,
                    });
                }
                Type::SaturatingWord(width) => {
                    let (lo, hi) = width.integer_range()?;
                    return Some(Class::Int {
                        policy: IntPolicy::Saturating,
                        lo,
                        hi,
                    });
                }
                Type::ModularWord(width) => {
                    let (lo, hi) = width.integer_range()?;
                    return Some(Class::Int {
                        policy: IntPolicy::Wrapping,
                        lo,
                        hi,
                    });
                }
                Type::RangedInt { policy, lo, hi, .. } => {
                    return Some(Class::Int {
                        policy: *policy,
                        lo: *lo,
                        hi: *hi,
                    });
                }
                Type::Primitive(Primitive::Float) => return Some(Class::Float { policy_ty: None }),
                Type::SizedNumeric(Primitive::Float, width) if width.is_float() => {
                    return Some(Class::Float { policy_ty: None });
                }
                Type::PolicyFloat(_, width) | Type::RangedFloat { width, .. }
                    if width.is_float() =>
                {
                    return Some(Class::Float {
                        policy_ty: Some(ty),
                    });
                }
                Type::Primitive(Primitive::Bool) => return Some(Class::Bool),
                Type::Primitive(Primitive::String) => return Some(Class::Text),
                _ => return None,
            }
        }
    }

    /// Whether `ty` (peeling aliases) is a literal-shaped tensor whose scalar
    /// element type is supported by `Evaluator::class`.
    fn is_static_tensor_target(&self, mut ty: TypeId) -> bool {
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                Type::Tensor(elem, shape) => {
                    if self.class(Some(*elem)).is_none() {
                        return false;
                    }
                    return match self.types.get_index(*shape) {
                        radix_types::IndexExpr::Literal(_) => true,
                        radix_types::IndexExpr::Tuple(dims) => dims.iter().all(|dim| {
                            matches!(
                                self.types.get_index(*dim),
                                radix_types::IndexExpr::Literal(_)
                            )
                        }),
                        _ => false,
                    };
                }
                _ => return false,
            }
        }
    }

    /// Whether `ty` (peeling aliases) is a set type (`Type::Set`).
    fn is_set_target(&self, mut ty: TypeId) -> bool {
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                Type::Set(_) => return true,
                _ => return false,
            }
        }
    }

    /// Whether `ty` (peeling aliases) is a list type (`Array`, `BoundedArray`,
    /// or `RangedArray`).
    fn is_list_type(&self, ty: Option<TypeId>) -> bool {
        let Some(mut ty) = ty else {
            return false;
        };
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. } => {
                    return true;
                }
                _ => return false,
            }
        }
    }

    /// Evaluate only admitted forms, then fit ordinary results to their type.
    /// Collection children must be evaluable even though their parent is opaque;
    /// both binary operands are evaluated, including for boolean operators.
    /// Explicit conversions, calls, indexing, and arbitrary blocks are refused.
    fn eval(&mut self, expr: &HirExpression, interner: &Interner) -> Result<Value, Fault> {
        // Recognize a maximal literal-only float tree before recursive IEEE
        // arithmetic would round its intermediate results. The shared reader
        // computes one exact rational and rounds once at the tree's own width,
        // including on targets that skip the whole-module float fold. A tree
        // with a constant reference cannot use this path; its operations use
        // the evaluator's f64 carrier instead. Reader refusal falls through to
        // ordinary evaluation rather than rejecting the initializer outright.
        if let Some(rounded) = rounded_tree(expr, self.types, interner) {
            return Ok(Value::Float(rounded));
        }
        let value = match &expr.kind {
            HirExpressionKind::Literal(HirLiteral::BigInt(digits))
                if self.scalar(expr.ty) == Some(ScalarKind::Int) =>
            {
                return digits
                    .parse::<i128>()
                    .map(Value::Int)
                    .map_err(|_| Fault::at(ISSUE_OVERFLOW, expr.span));
            }
            HirExpressionKind::Literal(literal) => self.eval_literal(expr, literal, interner),
            HirExpressionKind::Path(def_id) => {
                if !self.state.contains_key(def_id) && !self.inits.contains_key(def_id) {
                    return Err(Fault::at(ISSUE_NOT_CONSTANT, expr.span));
                }
                // A cycle retains the reference span so it remains reportable.
                // Other failures belong to the referenced declaration, including
                // deferred execution, and must not produce cascading errors.
                self.eval_static(*def_id, interner)
                    .map_err(|fault| match fault.issue {
                        ISSUE_CYCLE => Fault::at(ISSUE_CYCLE, expr.span),
                        _ => Fault::at(ISSUE_DEPENDENCY, expr.span),
                    })?
            }
            HirExpressionKind::Field(object, member) => {
                if let HirExpressionKind::Path(def) = object.kind
                    && let Some(kind) = self
                        .width_params
                        .and_then(|params| params.member_family(def))
                        .and_then(scalar_family)
                {
                    Value::Symbolic(
                        kind,
                        expr.ty.ok_or(Fault::at(ISSUE_NOT_CONSTANT, expr.span))?,
                    )
                } else {
                    self.imported_value(object, *member)
                        .ok_or(Fault::at(ISSUE_NOT_CONSTANT, expr.span))?
                }
            }
            HirExpressionKind::Comptime(_) => return Err(Fault::at(ISSUE_DEFERRED, expr.span)),
            // An implicit store node (a narrowing into the static's slot), or
            // an explicit/desugared list-to-static-tensor (`[...] ↦ tensor<T, [N]>`)
            // or list-to-set (`[...] ↦ set<T>` / destination-typed `[...]`)
            // conversion: the exact source value must evaluate as a constant and
            // fit the target slot.
            HirExpressionKind::Conversion {
                source,
                target: radix_hir::HirConversionTarget::Type(target),
                route: None,
                recovery: None,
                implicit,
                ..
            } if implicit.is_some()
                || ((self.is_static_tensor_target(*target) || self.is_set_target(*target))
                    && self.is_list_type(source.ty)) =>
            {
                let prev_nonfinite = self.allow_nonfinite_float;
                self.allow_nonfinite_float = self.is_policy_float(*target);
                let eval_res = self.eval(source, interner);
                self.allow_nonfinite_float = prev_nonfinite;
                match eval_res {
                    Ok(value) => self.fit_slot(value, Some(*target), expr.span)?,
                    Err(fault) if fault.issue == ISSUE_OVERFLOW => self
                        .eval_magnus(source, interner)
                        .and_then(|exact| self.fit_magnus_policy(&exact, *target))
                        .ok_or(fault)?,
                    Err(fault) => return Err(fault),
                }
            }
            // Widening evaluates the operand, but an unclassified result type
            // becomes opaque in `fit`; it does not enable arithmetic on `inf`.
            HirExpressionKind::Widen { operand, .. } => self.eval(operand, interner)?,
            HirExpressionKind::Unary(op, operand) => {
                let operand = self.eval(operand, interner)?;
                if matches!(operand, Value::Symbolic(..)) {
                    if self.width_owner.is_some() && unary(*op, operand.sample()).is_some() {
                        return self.symbolic(expr.ty, expr.span);
                    }
                    return Err(Fault::at(ISSUE_NOT_CONSTANT, expr.span));
                }
                unary(*op, operand).ok_or(Fault::at(ISSUE_NOT_CONSTANT, expr.span))?
            }
            HirExpressionKind::Binary(op, lhs, rhs) => {
                let left = self.eval(lhs, interner);
                // A quiet dependency on the left must not mask an independently
                // invalid operand on the right during template admission.
                let right = match &left {
                    Err(fault) if self.width_owner.is_none() || !fault.is_quiet() => return left,
                    _ => self.eval(rhs, interner),
                };
                let (lhs, rhs) = match (left, right) {
                    (Ok(lhs), Ok(rhs)) => (lhs, rhs),
                    // A width witness alone cannot evaluate a comptime value.
                    (Ok(Value::Symbolic(..)), Err(fault))
                    | (Err(fault), Ok(Value::Symbolic(..)))
                        if fault.is_quiet() =>
                    {
                        return Err(Fault::at(ISSUE_NOT_CONSTANT, expr.span));
                    }
                    (_, Err(fault)) if !fault.is_quiet() => return Err(fault),
                    (Err(fault), _) | (_, Err(fault)) => return Err(fault),
                };
                if matches!(lhs, Value::Symbolic(..)) || matches!(rhs, Value::Symbolic(..)) {
                    if self.width_owner.is_none() {
                        return Err(Fault::at(ISSUE_NOT_CONSTANT, expr.span));
                    }
                    let left_sample = lhs.sample();
                    let right_sample = rhs.sample();
                    // Check the actual dispatch, not a list of operators that
                    // happens to include another numeric family's operations.
                    binary(*op, left_sample.clone(), right_sample.clone(), expr.span)?;
                    if matches!((left_sample, right_sample), (Value::Int(_), Value::Int(_))) {
                        if matches!(op, HirBinOp::Div | HirBinOp::Mod) && rhs == Value::Int(0) {
                            return Err(Fault::at(ISSUE_DIVISION_BY_ZERO, expr.span));
                        }
                        if matches!(op, HirBinOp::Shl | HirBinOp::Shr)
                            && matches!(rhs, Value::Int(v) if v < 0)
                        {
                            return Err(Fault::at(ISSUE_OVERFLOW, expr.span));
                        }
                    }
                    if !self.allow_nonfinite_float
                        && self.scalar(expr.ty) == Some(ScalarKind::Float)
                        && matches!(op, HirBinOp::Div | HirBinOp::TrueDiv)
                        && matches!(rhs, Value::Float(v) if v == 0.0)
                    {
                        return Err(Fault::at(ISSUE_OVERFLOW, expr.span));
                    }
                    return self.symbolic(expr.ty, expr.span);
                }
                binary(*op, lhs, rhs, expr.span)?
            }
            HirExpressionKind::Array(elements) => {
                for element in elements {
                    match element {
                        HirArrayElement::Expr(inner) => {
                            if matches!(self.eval(inner, interner)?, Value::Symbolic(..)) {
                                return Err(Fault::at(ISSUE_NOT_CONSTANT, inner.span));
                            }
                        }
                        HirArrayElement::Spread(inner) => {
                            return Err(Fault::at(ISSUE_NOT_CONSTANT, inner.span));
                        }
                        HirArrayElement::Infer(span) => {
                            return Err(Fault::at(ISSUE_NOT_CONSTANT, *span));
                        }
                    }
                }
                Value::Opaque
            }
            HirExpressionKind::Tuple(elements, ..) => {
                for inner in elements {
                    if matches!(self.eval(inner, interner)?, Value::Symbolic(..)) {
                        return Err(Fault::at(ISSUE_NOT_CONSTANT, inner.span));
                    }
                }
                Value::Opaque
            }
            HirExpressionKind::Ascribe {
                source, entries, ..
            } => {
                if matches!(self.eval(source, interner)?, Value::Symbolic(..)) {
                    return Err(Fault::at(ISSUE_NOT_CONSTANT, source.span));
                }
                for field in entries.iter().flatten() {
                    match (&field.key, &field.value) {
                        (HirObjectKey::Ident(_) | HirObjectKey::String(_), Some(value)) => {
                            if matches!(self.eval(value, interner)?, Value::Symbolic(..)) {
                                return Err(Fault::at(ISSUE_NOT_CONSTANT, value.span));
                            }
                        }
                        _ => return Err(Fault::at(ISSUE_NOT_CONSTANT, expr.span)),
                    }
                }
                Value::Opaque
            }
            _ => return Err(Fault::at(ISSUE_NOT_CONSTANT, expr.span)),
        };
        let value = self.fit(value, expr)?;
        Ok(self.round_float(value, expr.ty))
    }

    fn round_float(&self, value: Value, ty: Option<TypeId>) -> Value {
        if self.round_float_ops
            && let Value::Float(v) = value
            && let Some(format) = ty
                .and_then(|ty| radix_types::effective_width(self.types, ty))
                .and_then(radix_types::NumericWidth::float_format)
        {
            return Value::Float(format.round_f64(v));
        }
        value
    }

    /// Read `module.member` only for a direct imported module path with a carried
    /// interface value. No resolver, wrong receiver kind, or absent payload gives
    /// `None`; imported lists are represented as opaque rather than copied.
    /// This reads installed metadata without repeating visibility/availability
    /// admission, which must already have happened during resolution/typecheck.
    fn imported_value(&self, object: &HirExpression, member: Symbol) -> Option<Value> {
        let resolver = self.imports?;
        let HirExpressionKind::Path(module) = &object.kind else {
            return None;
        };
        let namespace = resolver.get_symbol(*module)?;
        if namespace.kind != SymbolKind::Module {
            return None;
        }
        Some(
            match resolver.namespace_file_const_value_canonical(namespace.name, member)? {
                InterfaceConstValue::Int(v) => Value::Int(*v),
                InterfaceConstValue::Float(v) => Value::Float(*v),
                InterfaceConstValue::Bool(b) => Value::Bool(*b),
                InterfaceConstValue::Text(text) => Value::Text(text.clone()),
                InterfaceConstValue::List(_) => Value::Opaque,
            },
        )
    }

    /// Classify numeric literals using their analyzed type; unsupported numeric
    /// and non-scalar literal kinds are accepted as opaque values.
    fn eval_literal(
        &self,
        expr: &HirExpression,
        literal: &HirLiteral,
        interner: &Interner,
    ) -> Value {
        let scalar = self.scalar(expr.ty);
        match literal {
            HirLiteral::Int(v) => match scalar {
                Some(ScalarKind::Float) => Value::Float(radix_types::Magnus::from_u64(*v).to_f64()),
                Some(ScalarKind::Int) => Value::Int(i128::from(*v)),
                _ => Value::Opaque,
            },
            HirLiteral::Infinity => match scalar {
                Some(ScalarKind::Float) => Value::Float(f64::INFINITY),
                _ => Value::Opaque,
            },
            HirLiteral::NaN => match scalar {
                Some(ScalarKind::Float) => Value::Float(f64::NAN),
                _ => Value::Opaque,
            },
            HirLiteral::Float(v) | HirLiteral::FloatText { value: v, .. } => match scalar {
                Some(ScalarKind::Float) => Value::Float(*v),
                _ => Value::Opaque,
            },
            HirLiteral::Bool(b) => Value::Bool(*b),
            HirLiteral::String(sym) => Value::Text(interner.resolve(*sym).to_owned()),
            _ => Value::Opaque,
        }
    }

    /// Apply the common integer intermediate range `[-2^63, 2^64 - 1]`,
    /// integer-to-float widening, and finite float checks for the expression's
    /// class. Integer bounds from that class apply only at `fit_slot`, allowing
    /// an intermediate to exceed a narrow destination before cancellation.
    /// Unclassified numeric values become opaque; this is not general type
    /// compatibility checking or per-operation rounding to a narrow float width.
    fn fit(&self, value: Value, expr: &HirExpression) -> Result<Value, Fault> {
        match (value, self.scalar(expr.ty)) {
            (Value::Int(v), Some(ScalarKind::Int)) => {
                // Wider intermediates allow cancellation before the declared
                // store is checked by `fit_slot`, without unbounded arithmetic.
                if v < i128::from(i64::MIN) || v > i128::from(u64::MAX) {
                    Err(Fault::at(ISSUE_OVERFLOW, expr.span))
                } else {
                    Ok(Value::Int(v))
                }
            }
            (Value::Int(v), Some(ScalarKind::Float)) => {
                Ok(Value::Float(radix_types::Magnus::from_i128(v).to_f64()))
            }
            (Value::Float(v), Some(ScalarKind::Float))
                if !self.allow_nonfinite_float
                    && (!v.is_finite()
                        || (self.concrete_local_fold
                            && expr
                                .ty
                                .and_then(|ty| radix_types::effective_width(self.types, ty))
                                .and_then(radix_types::NumericWidth::float_format)
                                .is_some_and(|format| !format.round_f64(v).is_finite())))
                    && !matches!(
                        expr.kind,
                        HirExpressionKind::Literal(
                            HirLiteral::Float(_) | HirLiteral::Infinity | HirLiteral::NaN
                        ) | HirExpressionKind::Path(_)
                            | HirExpressionKind::Field(..)
                            | HirExpressionKind::Widen { .. }
                    )
                    && !matches!(&expr.kind, HirExpressionKind::Unary(HirUnOp::Neg, inner) if matches!(inner.kind, HirExpressionKind::Literal(HirLiteral::Infinity))) =>
            {
                Err(Fault::at(ISSUE_OVERFLOW, expr.span))
            }
            // A numeric value on a node whose type does not fold (a decimal
            // width, a modular word) is not evaluated further.
            (Value::Int(_) | Value::Float(_), None) => Ok(Value::Opaque),
            (Value::Symbolic(..), _) if self.width_owner.is_some() => {
                self.symbolic(expr.ty, expr.span)
            }
            (value, _) => Ok(value),
        }
    }
}

/// Fold the supported unary operator/domain pairs; `None` is unsupported.
fn unary(op: HirUnOp, value: Value) -> Option<Value> {
    match (op, value) {
        (HirUnOp::Neg, Value::Int(v)) => Some(Value::Int(-v)),
        (HirUnOp::Neg, Value::Float(v)) => Some(Value::Float(-v)),
        (HirUnOp::Not, Value::Bool(b)) => Some(Value::Bool(!b)),
        // The signed exact carrier makes bitwise complement equal to `-x - 1`.
        (HirUnOp::BitNot, Value::Int(v)) => Some(Value::Int(!v)),
        _ => None,
    }
}

/// Dispatch binary operations by scalar domain, widening mixed numeric pairs.
/// Opaque operands and unsupported pairs are non-constant faults, not identities.
fn binary(op: HirBinOp, lhs: Value, rhs: Value, span: Span) -> Result<Value, Fault> {
    let not_constant = Fault::at(ISSUE_NOT_CONSTANT, span);
    match (lhs, rhs) {
        (Value::Int(a), Value::Int(b)) => int_binary(op, a, b, span),
        (Value::Float(a), Value::Float(b)) => float_binary(op, a, b).ok_or(not_constant),
        (Value::Int(a), Value::Float(b)) => {
            float_binary(op, radix_types::Magnus::from_i128(a).to_f64(), b).ok_or(not_constant)
        }
        (Value::Float(a), Value::Int(b)) => {
            float_binary(op, a, radix_types::Magnus::from_i128(b).to_f64()).ok_or(not_constant)
        }
        (Value::Bool(a), Value::Bool(b)) => match op {
            HirBinOp::And => Ok(Value::Bool(a && b)),
            HirBinOp::Or => Ok(Value::Bool(a || b)),
            HirBinOp::Eq | HirBinOp::StrictEq => Ok(Value::Bool(a == b)),
            HirBinOp::NotEq | HirBinOp::StrictNotEq => Ok(Value::Bool(a != b)),
            _ => Err(not_constant),
        },
        (Value::Text(a), Value::Text(b)) => match op {
            HirBinOp::Add => Ok(Value::Text(a + &b)),
            HirBinOp::Eq | HirBinOp::StrictEq => Ok(Value::Bool(a == b)),
            HirBinOp::NotEq | HirBinOp::StrictNotEq => Ok(Value::Bool(a != b)),
            _ => Err(not_constant),
        },
        _ => Err(not_constant),
    }
}

/// Adjust truncating integer division toward negative infinity.
/// `None` propagates zero-divisor or carrier-overflow failure to the caller.
fn floor_div(a: i128, b: i128) -> Option<i128> {
    let quotient = a.checked_div(b)?;
    Some(if a % b != 0 && ((a < 0) != (b < 0)) {
        quotient - 1
    } else {
        quotient
    })
}

/// Compute exact integer operations in `i128`; `fit` checks the narrower domain.
/// Operands must already be in the common intermediate range, so unchecked
/// products in remainder reconstruction still fit the carrier. Division floors
/// and remainder takes the divisor's sign, rather than Rust's truncating rule.
/// Distinguishes zero division from overflow, but negative shifts use overflow.
fn int_binary(op: HirBinOp, a: i128, b: i128, span: Span) -> Result<Value, Fault> {
    let overflow = Fault::at(ISSUE_OVERFLOW, span);
    // Derive remainder from the floor quotient so it has the divisor's sign.
    let divide = |remainder: bool| {
        if b == 0 {
            return Err(Fault::at(ISSUE_DIVISION_BY_ZERO, span));
        }
        let quotient = floor_div(a, b).ok_or(overflow)?;
        Ok(Value::Int(if remainder {
            a - b * quotient
        } else {
            quotient
        }))
    };
    // Mathematical shifts do not mask counts: large right shifts saturate to
    // the sign, while a nonzero left shift must fit the intermediate domain.
    let shift_left = || {
        // Validate the count before the zero fast path: a zero operand must
        // not hide a negative count. There is no separate negative-shift issue.
        if b < 0 {
            return Err(overflow);
        }
        if a == 0 {
            return Ok(Value::Int(0));
        }
        u32::try_from(b)
            .ok()
            .filter(|n| *n <= 64)
            .and_then(|n| a.checked_mul(1_i128 << n))
            .map(Value::Int)
            .ok_or(overflow)
    };
    let shift_right = || match u32::try_from(b) {
        Ok(n) => Ok(Value::Int(if n >= 127 {
            if a < 0 { -1 } else { 0 }
        } else {
            a >> n
        })),
        Err(_) if b > 0 => Ok(Value::Int(if a < 0 { -1 } else { 0 })),
        Err(_) => Err(overflow),
    };
    match op {
        HirBinOp::Add => a.checked_add(b).map(Value::Int).ok_or(overflow),
        HirBinOp::Sub => a.checked_sub(b).map(Value::Int).ok_or(overflow),
        HirBinOp::Mul => a.checked_mul(b).map(Value::Int).ok_or(overflow),
        HirBinOp::Div => divide(false),
        HirBinOp::Mod => divide(true),
        HirBinOp::BitAnd => Ok(Value::Int(a & b)),
        HirBinOp::BitOr => Ok(Value::Int(a | b)),
        HirBinOp::BitXor => Ok(Value::Int(a ^ b)),
        HirBinOp::Shl => shift_left(),
        HirBinOp::Shr => shift_right(),
        HirBinOp::Eq | HirBinOp::StrictEq => Ok(Value::Bool(a == b)),
        HirBinOp::NotEq | HirBinOp::StrictNotEq => Ok(Value::Bool(a != b)),
        HirBinOp::Lt => Ok(Value::Bool(a < b)),
        HirBinOp::Gt => Ok(Value::Bool(a > b)),
        HirBinOp::LtEq => Ok(Value::Bool(a <= b)),
        HirBinOp::GtEq => Ok(Value::Bool(a >= b)),
        _ => Err(Fault::at(ISSUE_NOT_CONSTANT, span)),
    }
}

/// Fold floating arithmetic and ordered comparisons in the `f64` carrier.
/// Equality, remainder, and `TrueDiv` are not implemented by this helper, even
/// though the exact literal-tree reader admits some additional operators.
/// `fit` rejects non-finite numeric results; floating zero division therefore
/// reports overflow rather than the integer division-by-zero issue.
fn float_binary(op: HirBinOp, a: f64, b: f64) -> Option<Value> {
    Some(match op {
        HirBinOp::Add => Value::Float(a + b),
        HirBinOp::Sub => Value::Float(a - b),
        HirBinOp::Mul => Value::Float(a * b),
        HirBinOp::Div | HirBinOp::TrueDiv => Value::Float(a / b),
        HirBinOp::Lt => Value::Bool(a < b),
        HirBinOp::Gt => Value::Bool(a > b),
        HirBinOp::LtEq => Value::Bool(a <= b),
        HirBinOp::GtEq => Value::Bool(a >= b),
        _ => return None,
    })
}

// REWRITE

/// Materialize cached scalar results without changing collection shape.
struct Rewriter<'a> {
    /// Completed evaluation states keep local path lookup independent of HIR edits.
    evaluator: Evaluator<'a>,
    /// Next module-local HIR ID; initialized above the largest visited node ID.
    next_id: u32,
}

impl Rewriter<'_> {
    /// Rewrite a root constant initializer with its declared store policy applied.
    fn rewrite_root(
        &mut self,
        expr: &mut HirExpression,
        declared: Option<TypeId>,
        interner: &mut Interner,
        required_scalar: bool,
    ) -> bool {
        let prev_nonfinite = self.evaluator.allow_nonfinite_float;
        self.evaluator.allow_nonfinite_float =
            declared.is_some_and(|ty| self.evaluator.is_policy_float(ty));
        let eval_res = self.evaluator.eval(expr, interner);
        self.evaluator.allow_nonfinite_float = prev_nonfinite;
        let fact = if let HirExpressionKind::Conversion {
            source,
            implicit: Some(_),
            ..
        } = &expr.kind
        {
            source.as_ref()
        } else {
            &*expr
        };
        let eval_res = if matches!(&eval_res, Err(fault) if fault.issue == ISSUE_OVERFLOW) {
            self.evaluator
                .fit_fact_result(eval_res, fact, declared, expr.span, interner)
        } else {
            eval_res.and_then(|v| self.evaluator.fit_slot(v, declared, expr.span))
        };
        let Ok(value) = eval_res else {
            return false;
        };
        if value != Value::Opaque && !matches!(value, Value::Symbolic(..)) {
            if !required_scalar && value == Value::Int(i128::from(i64::MIN)) {
                return false;
            }
            if is_literal_form(expr) && literal_matches_value(expr, &value) {
                return false;
            }
            *expr = self.materialize(value, expr, interner);
            return true;
        }
        self.rewrite_children(expr, interner)
    }

    /// Rewrite a scalar root or descend through an accepted collection.
    /// Returns whether any node changed, including a collection child. Failure
    /// to evaluate leaves the entire subtree untouched; quiet deferred/dependent
    /// failures are expected here after validation. `Opaque` alone is not
    /// evidence that a replacement can be constructed.
    fn rewrite(&mut self, expr: &mut HirExpression, interner: &mut Interner) -> bool {
        let Ok(value) = self.evaluator.eval(expr, interner) else {
            return false;
        };
        if value != Value::Opaque && !matches!(value, Value::Symbolic(..)) {
            // Keep the existing expression for a computed signed minimum;
            // this materialization path deliberately avoids constructing its
            // unsigned magnitude as the child of a new negative literal.
            if is_literal_form(expr) || value == Value::Int(i128::from(i64::MIN)) {
                return false;
            }
            *expr = self.materialize(value, expr, interner);
            return true;
        }
        self.rewrite_children(expr, interner)
    }

    /// Descend through structural collection/ascription/conversion children.
    fn rewrite_children(&mut self, expr: &mut HirExpression, interner: &mut Interner) -> bool {
        let mut changed = false;
        match &mut expr.kind {
            HirExpressionKind::Array(elements) => {
                for element in elements {
                    if let HirArrayElement::Expr(inner) = element {
                        changed |= self.rewrite(inner, interner);
                    }
                }
            }
            HirExpressionKind::Tuple(elements, ..) => {
                for inner in elements {
                    changed |= self.rewrite(inner, interner);
                }
            }
            HirExpressionKind::Conversion { source, .. } => {
                changed |= self.rewrite(source, interner);
            }
            HirExpressionKind::Ascribe {
                source, entries, ..
            } => {
                changed |= self.rewrite(source, interner);
                for field in entries.iter_mut().flatten() {
                    if let Some(value) = &mut field.value {
                        changed |= self.rewrite(value, interner);
                    }
                }
            }
            _ => {}
        }
        changed
    }

    /// Reserve an ID for a new literal child; the caller must ensure headroom.
    fn fresh_id(&mut self) -> HirId {
        let id = HirId(self.next_id);
        self.next_id += 1;
        id
    }

    /// Materialize a folded scalar value using an explicit destination type.
    fn materialize_with_type(
        &mut self,
        value: Value,
        original: &HirExpression,
        ty: TypeId,
        interner: &mut Interner,
    ) -> HirExpression {
        let mut typed = original.clone();
        typed.ty = Some(ty);
        self.materialize(value, &typed, interner)
    }

    /// Keep the original outer identity/type/span, with fresh children for unary
    /// negatives (including negative zero). Children inherit the outer type and
    /// span; new text is interned only here. Integer evaluation must already have
    /// enforced the representable magnitude; conversion otherwise saturates.
    /// `Opaque` defensively clones the original, though `rewrite` excludes it.
    fn materialize(
        &mut self,
        value: Value,
        original: &HirExpression,
        interner: &mut Interner,
    ) -> HirExpression {
        let literal = |kind: HirLiteral, id: HirId| HirExpression {
            id,
            kind: HirExpressionKind::Literal(kind),
            ty: original.ty,
            span: original.span,
        };
        let negated = |inner: HirExpression| HirExpression {
            id: original.id,
            kind: HirExpressionKind::Unary(HirUnOp::Neg, Box::new(inner)),
            ty: original.ty,
            span: original.span,
        };
        match value {
            Value::Int(v) => {
                let magnitude = v.unsigned_abs();
                let kind = match u64::try_from(magnitude) {
                    Ok(value) => HirLiteral::Int(value),
                    Err(_) => HirLiteral::BigInt(magnitude.to_string().into()),
                };
                if v < 0 {
                    let inner = literal(kind, self.fresh_id());
                    negated(inner)
                } else {
                    literal(kind, original.id)
                }
            }
            Value::Float(v) => {
                if !v.is_finite() {
                    literal(HirLiteral::Float(v), original.id)
                } else if v.is_sign_negative() {
                    let inner = literal(HirLiteral::Float(-v), self.fresh_id());
                    negated(inner)
                } else {
                    literal(HirLiteral::Float(v), original.id)
                }
            }
            Value::Bool(b) => literal(HirLiteral::Bool(b), original.id),
            Value::Text(text) => literal(HirLiteral::String(interner.intern(&text)), original.id),
            Value::Opaque | Value::Symbolic(..) => original.clone(),
        }
    }
}

/// Whether `expr` (already recognized by `is_literal_form`) already represents
/// `value` without needing policy-folded materialization.
fn literal_matches_value(expr: &HirExpression, value: &Value) -> bool {
    match (&expr.kind, value) {
        (HirExpressionKind::Literal(HirLiteral::Int(v)), Value::Int(n)) => i128::from(*v) == *n,
        (HirExpressionKind::Unary(HirUnOp::Neg, inner), Value::Int(n)) => match inner.kind {
            HirExpressionKind::Literal(HirLiteral::Int(v)) => -i128::from(v) == *n,
            _ => false,
        },
        (
            HirExpressionKind::Literal(
                HirLiteral::Float(v) | HirLiteral::FloatText { value: v, .. },
            ),
            Value::Float(target),
        ) => v.to_bits() == target.to_bits(),
        (HirExpressionKind::Literal(HirLiteral::Infinity), Value::Float(target)) => {
            target.to_bits() == f64::INFINITY.to_bits()
        }
        (HirExpressionKind::Unary(HirUnOp::Neg, inner), Value::Float(target)) => match inner.kind {
            HirExpressionKind::Literal(HirLiteral::Float(v)) => (-v).to_bits() == target.to_bits(),
            HirExpressionKind::Literal(HirLiteral::Infinity) => {
                target.to_bits() == f64::NEG_INFINITY.to_bits()
            }
            _ => false,
        },
        (HirExpressionKind::Literal(HirLiteral::Bool(b)), Value::Bool(target)) => b == target,
        (HirExpressionKind::Literal(HirLiteral::String(_)), Value::Text(_)) => true,
        _ => false,
    }
}

/// Whether `expr` is already a literal or a recognized negated literal.
/// Every literal kind is preserved, including `FloatText` with authored spelling.
/// Negation is recognized only over `Int` or `Float`, not `FloatText`; this is
/// a syntactic rewrite guard rather than a value-equivalence test.
fn is_literal_form(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Literal(_) => true,
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => matches!(
            inner.kind,
            HirExpressionKind::Literal(
                HirLiteral::Int(_) | HirLiteral::Infinity | HirLiteral::Float(_)
            )
        ),
        _ => false,
    }
}

/// Return the largest non-companion definition ID observed by the HIR visitor.
///
/// Visits definitions bound in the module, including nested bindings, not every
/// referenced definition or the resolver's whole namespace. Companion IDs are
/// excluded because they occupy a separate identity range. Returns zero if no
/// eligible definition is visited (also a possible observed ID). The result is a
/// high-water mark, not a reserved ID; callers allocating above it must check
/// capacity and preserve the definition namespace. Typecheck uses this scan to
/// seed synthetic definitions; it is not a scan of every reserved ID range.
/// No arena or interner lookup occurs, even for visited names and type handles.
pub fn max_def_id(hir: &HirModule) -> u32 {
    /// Accumulate binding events rather than reference uses; repeats are harmless.
    struct MaxDef(u32);
    impl HirVisitor for MaxDef {
        fn visit_def(&mut self, def_id: radix_hir::DefId, _name: radix_lexer::Symbol) {
            if !def_id.is_companion() {
                self.0 = self.0.max(def_id.0);
            }
        }
    }
    let mut max = MaxDef(0);
    walk_program(&mut max, hir);
    max.0
}

/// Return the largest item, expression, or statement HIR ID visited in a module.
///
/// Traverses the ordinary HIR tree, not presentation or authored-initializer
/// sidecars, and inherits walker omissions such as method annotations. Returns
/// zero if none is visited; zero is also a valid observed ID. This read-only scan
/// does not allocate, reserve an ID, or look up type/symbol handles. A caller
/// using the result for fresh nodes must leave headroom and keep the same module
/// ID scope. Freshness relative to IDs in omitted sidecars is not verified by
/// this scan.
pub fn max_hir_id(hir: &HirModule) -> u32 {
    /// Observe all three node-ID hooks; walkers alone only visit their children.
    struct MaxId(u32);
    impl HirVisitor for MaxId {
        fn visit_item(&mut self, item: &radix_hir::HirItem) {
            self.0 = self.0.max(item.id.0);
            radix_hir::visit::walk_item(self, item);
        }
        fn visit_expr(&mut self, expr: &HirExpression) {
            self.0 = self.0.max(expr.id.0);
            walk_expr(self, expr);
        }
        fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
            self.0 = self.0.max(stmt.id.0);
            radix_hir::visit::walk_stmt(self, stmt);
        }
    }
    let mut max = MaxId(0);
    walk_program(&mut max, hir);
    max.0
}

#[path = "post_eval_float_store.rs"]
pub mod post_eval_float_store;
