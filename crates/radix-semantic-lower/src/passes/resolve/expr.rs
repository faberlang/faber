//! Expression, member, variant, and `est` type-test target resolution.
//!
//! Walks value expressions in the current lexical environment, recording builtin/marker
//! shadow decisions and checking known enum paths, variant constructions, and strict
//! imported spelling surfaces. Expression types and receiver-dependent member lookup
//! remain in HIR lowering and typechecking.

use crate::{
    BareVariantLookup, QualifiedVariantPathLookup, Resolver, ScopeKind, SemanticError,
    SemanticErrorKind, SymbolKind,
};
use radix_hir::DefId;
use radix_lexer::Interner;
use radix_syntax::{ClosureBody, ConversionTarget, Expr, ExprKind, TypeExpr, TypeExprKind};

use super::ISSUE_MATH_WORD_SHADOWED;
use super::pattern::{resolve_deep_qualified_variant_path, resolve_two_segment_variant_path};
use super::stmt::{
    define_symbol, fac_scope_kind, record_iuncta_labels_for_name, resolve_block,
    resolve_carried_reducta_clauses, resolve_catch_binding, resolve_conversio_tail,
};
use super::suggestions::undefined_identifier_error;
use super::type_expr::{is_builtin_type, resolve_conversion_target_type, resolve_type_expr};

fn is_space_name(resolver: &Resolver, expr: &Expr) -> bool {
    let ExprKind::Ident(name) = &expr.kind else {
        return false;
    };
    resolver
        .lookup(name.name)
        .and_then(|id| resolver.bare_space_def_id(id))
        .is_some()
}

/// Collect the identifier segments of a nested member chain
/// (`a.b.c` → `[a, b, c]`). Returns `None` when any step is not a plain
/// identifier (index, call, and optional-chain steps are not variant paths).
pub(super) fn member_segments(
    member: &radix_syntax::MemberExpr,
) -> Option<Vec<radix_lexer::Symbol>> {
    let mut segments = Vec::new();
    segments.push(member.member.name);
    let mut object = member.object.as_ref();
    loop {
        match &object.kind {
            ExprKind::Ident(ident) => {
                segments.push(ident.name);
                break;
            }
            ExprKind::Member(inner) => {
                segments.push(inner.member.name);
                object = inner.object.as_ref();
            }
            _ => return None,
        }
    }
    segments.reverse();
    Some(segments)
}

/// Whether `expr` is exactly a bare name resolving to an `ordo` definition.
///
/// `itera ex Color` names the enum's member series, so it is the one place a
/// type-kind name stands in expression position without the ordinary
/// `name_not_value` rejection.
pub(super) fn is_enum_iteration_source(resolver: &Resolver, expr: &Expr) -> bool {
    let ExprKind::Ident(ident) = &expr.kind else {
        return false;
    };
    resolver
        .lookup(ident.name)
        .and_then(|def_id| resolver.get_symbol(def_id))
        .is_some_and(|symbol| symbol.kind == SymbolKind::Enum)
}

pub(super) fn space_operand_namespace(
    resolver: &Resolver,
    expr: &Expr,
) -> Option<Option<radix_lexer::Symbol>> {
    let (def_id, namespace) = match &expr.kind {
        ExprKind::Ident(ident) => (resolver.lookup(ident.name)?, None),
        ExprKind::Member(member) => {
            let ExprKind::Ident(base) = &member.object.kind else {
                return None;
            };
            let namespace_def = resolver.lookup(base.name)?;
            if resolver.get_symbol(namespace_def)?.kind != SymbolKind::Module {
                return None;
            }
            (
                resolver.namespace_file_type_def(base.name, member.member.name)?,
                Some(base.name),
            )
        }
        _ => return None,
    };
    resolver.bare_space_def_id(def_id).map(|_| namespace)
}

pub(super) fn mark_space_operand(resolver: &mut Resolver, namespace: Option<radix_lexer::Symbol>) {
    if let Some(namespace) = namespace {
        resolver.mark_namespace_used(namespace);
    }
}

/// Build the refusal for a shadowed built-in word in prefix or statement form.
///
/// Operand and call uses resolve to the binding.
/// Only value-name bindings (variables, parameters, constants, functions,
/// imports) and index parameters refuse; type-kind names keep the existing
/// `name_not_value` refusal. The binding's location travels as span args; the
/// `SemanticError` carries no secondary span.
pub(super) fn builtin_word_shadow_error(
    resolver: &Resolver,
    interner: &Interner,
    span: radix_lexer::Span,
    word_symbol: radix_lexer::Symbol,
    def_id: DefId,
    issue: &'static str,
) -> Option<SemanticError> {
    let symbol = resolver.get_symbol(def_id)?;
    if !symbol.kind.is_value_name() && symbol.kind != SymbolKind::IndexParam {
        return None;
    }
    let binding_kind = match symbol.kind {
        SymbolKind::Param => "parameter",
        SymbolKind::Function | SymbolKind::Method => "function",
        SymbolKind::Module => "import",
        SymbolKind::Lane => "lane",
        SymbolKind::Field => "field",
        SymbolKind::Variant => "variant",
        _ => "variable",
    };
    let id = match issue {
        super::ISSUE_OUTPUT_WORD_SHADOWED => radix_diagnostics::DiagnosticId::OutputWordShadowed,
        super::ISSUE_MATH_WORD_SHADOWED => radix_diagnostics::DiagnosticId::MathWordShadowed,
        _ => {
            debug_assert!(false, "unregistered builtin shadow issue: {issue}");
            radix_diagnostics::DiagnosticId::OutputWordShadowed
        }
    };
    let word = interner.resolve(word_symbol);
    Some(
        SemanticError::from_id(id, SemanticErrorKind::VariableUndefined, span)
            .with_arg("word", word)
            .with_arg("binding", interner.resolve(symbol.name))
            .with_arg("binding_kind", binding_kind)
            .with_arg("binding_start", symbol.span.start.to_string())
            .with_arg("binding_end", symbol.span.end.to_string()),
    )
}

/// Walk value expressions, recording lexical failures and builtin-shadow decisions.
///
/// Member suffixes generally need receiver types and are deferred to typecheck;
/// known enum paths and strict imported surfaces are checked here. Closure/static
/// initializer bodies create function contexts, while collection-body bindings are
/// scoped after their sources. AST nodes are not rewritten by this traversal.
pub(super) fn resolve_expr(
    resolver: &mut Resolver,
    interner: &Interner,
    expr: &Expr,
    errors: &mut Vec<SemanticError>,
) {
    match &expr.kind {
        ExprKind::Ident(ident) => resolve_ident_expr(resolver, interner, ident, false, errors),
        ExprKind::Literal(_) | ExprKind::Embed(_) => {}
        // The receiver keyword (`ego` / en `self`) is the fallback when no
        // live value binding of the active receiver spelling is in scope.
        ExprKind::Self_(ident) => {
            record_shadowed_marker(resolver, expr.id, ident.name);
        }
        // A value-literal keyword is the fallback when no same-named value
        // binding is live; a binding in scope wins and lowering emits its
        // name load. Function-kind bindings stay callable but do not shadow.
        ExprKind::KeywordLiteral(keyword) => {
            record_shadowed_marker(resolver, expr.id, keyword.ident.name);
        }
        ExprKind::Binary(binary) => {
            let lhs_space = space_operand_namespace(resolver, &binary.lhs);
            let rhs_space = space_operand_namespace(resolver, &binary.rhs);
            if matches!(
                binary.op,
                radix_syntax::BinOp::Member | radix_syntax::BinOp::NotMember
            ) && let Some(namespace) = rhs_space
            {
                resolve_expr(resolver, interner, &binary.lhs, errors);
                mark_space_operand(resolver, namespace);
                return;
            }
            if matches!(
                binary.op,
                radix_syntax::BinOp::Contains | radix_syntax::BinOp::NotContains
            ) && let Some(namespace) = lhs_space
            {
                mark_space_operand(resolver, namespace);
                resolve_expr(resolver, interner, &binary.rhs, errors);
                return;
            }
            if matches!(
                binary.op,
                radix_syntax::BinOp::Eq
                    | radix_syntax::BinOp::NotEq
                    | radix_syntax::BinOp::Subset
                    | radix_syntax::BinOp::SubsetEq
                    | radix_syntax::BinOp::Supset
                    | radix_syntax::BinOp::SupsetEq
            ) && let (Some(lhs), Some(rhs)) = (lhs_space, rhs_space)
            {
                mark_space_operand(resolver, lhs);
                mark_space_operand(resolver, rhs);
                return;
            }
            // `P ≡ a` / `P ≢ a` on a bare enclosing `via` policy parameter tests a
            // bare domain member name at compile time; neither operand is a runtime
            // value binding, so skip value resolution here and let lowering/typecheck
            // validate the domain and member spelling.
            let is_policy_test = matches!(
                binary.op,
                radix_syntax::BinOp::Eq | radix_syntax::BinOp::NotEq
            ) && matches!(&binary.rhs.kind, ExprKind::Ident(_))
                && matches!(
                    &binary.lhs.kind,
                    ExprKind::Ident(lhs_ident)
                        if resolver
                            .lookup(lhs_ident.name)
                            .and_then(|def_id| resolver.get_symbol(def_id))
                            .is_some_and(|symbol| symbol.kind == SymbolKind::PolicyParam)
                );
            if !is_policy_test {
                resolve_expr(resolver, interner, &binary.lhs, errors);
                resolve_expr(resolver, interner, &binary.rhs, errors);
            }
        }
        ExprKind::Unary(unary) => resolve_unary_expr(resolver, interner, expr.span, unary, errors),
        ExprKind::Ternary(ternary) => {
            resolve_expr(resolver, interner, &ternary.cond, errors);
            resolve_expr(resolver, interner, &ternary.then, errors);
            resolve_expr(resolver, interner, &ternary.else_, errors);
        }
        ExprKind::Call(call) => resolve_call_expr(resolver, interner, call, errors),
        ExprKind::Member(member) if member.size_projection.is_some() => {
            if let (ExprKind::Ident(base), Some((_, symbol))) =
                (&member.object.kind, member.size_projection)
            {
                super::type_expr::resolve_figura_expr(
                    resolver,
                    interner,
                    &radix_syntax::ShapeExpr::Proj {
                        base: base.clone(),
                        member: member.member.clone(),
                        span: base.span.merge(member.member.span),
                        symbol,
                    },
                    errors,
                );
            }
        }
        ExprKind::Member(member) => resolve_member_expr(resolver, interner, member, true, errors),
        ExprKind::Index(index) => {
            if !is_space_name(resolver, &index.object) {
                resolve_expr(resolver, interner, &index.object, errors);
            }
            resolve_expr(resolver, interner, &index.index, errors);
        }
        ExprKind::SuperscriptPower(power) => {
            resolve_expr(resolver, interner, &power.object, errors);
        }
        ExprKind::Gradient(gradient) => {
            resolve_expr(resolver, interner, &gradient.call, errors);
            for selector in &gradient.selectors {
                resolve_expr(resolver, interner, selector, errors);
            }
        }
        ExprKind::OptionalChain(chain) => {
            resolve_optional_chain_expr(resolver, interner, chain, errors);
        }
        ExprKind::NonNull(non_null) => resolve_non_null_expr(resolver, interner, non_null, errors),
        ExprKind::Assign(assign) => {
            resolve_expr(resolver, interner, &assign.target, errors);
            resolve_expr(resolver, interner, &assign.value, errors);
            if matches!(assign.op, radix_syntax::AssignOp::ShapedConversionAssign(_))
                && let Some(recovery) = &assign.recovery
            {
                resolve_expr(resolver, interner, recovery, errors);
            }
        }
        ExprKind::Ascribe(verte) => {
            resolve_expr(resolver, interner, &verte.expr, errors);
            let atomic_record = matches!(
                &verte.expr.kind,
                ExprKind::Object(_)
                    | ExprKind::Literal(radix_syntax::Literal::JsonValue(
                        radix_syntax::JsonValue::Object(_)
                    ))
            ) && matches!(&verte.ty.kind, TypeExprKind::Named(name, _)
                if !resolver.has_user_type_binding(name.name)
                    && verte.ty.builtin_head == Some(radix_syntax::SyntaxBuiltinTypeHead::Atomic));
            if atomic_record {
                errors.push(SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::AtomicConstructionUnsupported,
                    SemanticErrorKind::LoweringError,
                    verte.ty.span,
                ));
            } else {
                resolve_type_expr(resolver, interner, &verte.ty, errors);
            }
        }
        ExprKind::Variant(finge) => resolve_finge_expr(resolver, interner, finge, errors),
        ExprKind::Closure(clausura) => resolve_clausura_expr(resolver, interner, clausura, errors),
        ExprKind::Reduce(reducta) => resolve_reducta_expr(resolver, interner, reducta, errors),
        ExprKind::CarriedReduce(carried) => {
            resolve_expr(resolver, interner, &carried.init, errors);
            resolve_carried_reducta_clauses(resolver, interner, carried, 0, errors);
        }
        ExprKind::Scan(scan) => resolve_scan_expr(resolver, interner, scan, errors),
        ExprKind::Map(map) => resolve_map_expr(resolver, interner, map, errors),
        ExprKind::Sort(sort) => resolve_sort_expr(resolver, interner, sort, errors),
        ExprKind::SortKeys(sort) => resolve_sort_keys_expr(resolver, interner, sort, errors),
        ExprKind::Yield(cede) => resolve_expr(resolver, interner, &cede.expr, errors),
        ExprKind::Array(array) => resolve_array_expr(resolver, interner, array, errors),
        ExprKind::Object(object) => resolve_object_expr(resolver, interner, object, errors),
        ExprKind::Range(range) => resolve_intervallum_expr(resolver, interner, range, errors),
        ExprKind::ShapedConversion(conversion) => {
            resolve_expr(resolver, interner, &conversion.expr, errors);
            resolve_type_expr(resolver, interner, &conversion.target, errors);
            if let Some(recovery) = &conversion.recovery {
                resolve_expr(resolver, interner, recovery, errors);
            }
        }
        ExprKind::Conversion(conversio) => {
            resolve_conversio_expr(resolver, interner, conversio, errors);
        }
        ExprKind::FormatCall(scriptum) => {
            record_shadowed_builtin(resolver, expr.id, scriptum.symbol);
            for arg in &scriptum.args {
                resolve_expr(resolver, interner, arg, errors);
            }
        }
        ExprKind::Read(lege) => record_shadowed_builtin(resolver, expr.id, lege.symbol),
        ExprKind::Route(ad_expr) => {
            if let Some(opener) = &ad_expr.opener {
                resolve_expr(resolver, interner, opener, errors);
            }
        }
        // The parser claims marker spellings before lexical bindings are known.
        // Lowering needs a node-keyed decision to recover a winning value load.
        // Functions are excluded for a bare marker, but remain callable above.
        ExprKind::Empty(ident) => record_shadowed_marker(resolver, expr.id, ident.name),
        // A static initializer body owns its return context; returns and loop
        // control must not accidentally target an enclosing source function.
        ExprKind::Comptime(praefixum) => {
            resolver.enter_scope(ScopeKind::Function);
            resolve_block(resolver, interner, &praefixum.body, errors);
            resolver.exit_scope();
        }
        ExprKind::Paren(inner) => resolve_expr(resolver, interner, inner, errors),
        ExprKind::TypeCheck(check) => {
            resolve_expr(resolver, interner, &check.expr, errors);
            resolve_est_type_target(resolver, interner, &check.ty, errors);
        }
        ExprKind::Tuple(tuple) => {
            for ty in &tuple.type_args {
                resolve_type_expr(resolver, interner, ty, errors);
            }
            for element in &tuple.elements {
                resolve_expr(resolver, interner, element, errors);
            }
        }
        ExprKind::Format(format) => resolve_expr(resolver, interner, &format.value, errors),
        ExprKind::SpaceSpecialize(space) => {
            super::type_expr::resolve_space_expr(resolver, interner, space, errors);
        }
        // A constructor's claimed surface is a type expression, not a value
        // name; extents therefore use the same lookup rules as annotations.
        ExprKind::Construct(ty) => resolve_type_expr(resolver, interner, ty, errors),
        ExprKind::CopyInto(copy_into) => {
            resolve_expr(resolver, interner, &copy_into.target, errors);
            resolve_expr(resolver, interner, &copy_into.value, errors);
        }
        // Capturing an alternate exit does not introduce a function or loop
        // context; lexical visibility still follows an ordinary block.
        ExprKind::Trap(trap) => resolve_block(resolver, interner, &trap.body, errors),
        ExprKind::CallDefault(call_default) => {
            resolve_expr(resolver, interner, &call_default.call, errors);
            resolve_expr(resolver, interner, &call_default.default, errors);
        }
    }
}

/// Resolve a bare identifier in expression position, permitting unique bare union variants.
fn resolve_ident_expr(
    resolver: &Resolver,
    interner: &Interner,
    ident: &radix_syntax::Ident,
    in_call_callee: bool,
    errors: &mut Vec<SemanticError>,
) {
    let Some(def_id) = resolver.lookup(ident.name) else {
        // Bare names may still name a union variant. When exactly one
        // union defines the name the reference is valid; two or more is
        // an explicit ambiguity, never a silent pick.
        match resolver.lookup_variant_bare(ident.name) {
            BareVariantLookup::Single(_) => {}
            BareVariantLookup::Ambiguous { .. } => {
                errors.push(SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::VariantAmbiguous,
                    SemanticErrorKind::VariableUndefined,
                    ident.span,
                ));
            }
            BareVariantLookup::None => {
                errors.push(undefined_identifier_error(
                    resolver,
                    interner,
                    ident,
                    in_call_callee,
                ));
            }
        }
        return;
    };
    // Type-kind names (structs, enums, interfaces, type aliases, type
    // params, schemas) must not be accepted in expression position.
    // A size param (`magnitudo`) is the one exception: it names a
    // read-only integer value as well as a compile-time index term.
    if let Some(symbol) = resolver.get_symbol(def_id)
        && !symbol.kind.is_value_name()
        && symbol.kind != SymbolKind::IndexParam
        && !(symbol.kind == SymbolKind::Space && in_call_callee)
    {
        errors.push(SemanticError::from_id(
            radix_diagnostics::DiagnosticId::NameNotValue,
            SemanticErrorKind::VariableUndefined,
            ident.span,
        ));
    }
}

/// Resolve a unary operator expression, diagnosing shadowed prefix math words.
fn resolve_unary_expr(
    resolver: &mut Resolver,
    interner: &Interner,
    expr_span: radix_lexer::Span,
    unary: &radix_syntax::UnaryExpr,
    errors: &mut Vec<SemanticError>,
) {
    // A prefix word whose spelling is a live binding is refused; the
    // error spans the word alone, and the operand still resolves.
    if let radix_syntax::UnOp::MathWord(key) = unary.op
        && let Some(word_symbol) = resolver.math_word_symbol(key)
        && let Some(def_id) = resolver.lookup(word_symbol)
    {
        let word_len = interner.resolve(word_symbol).len() as u32;
        let span = radix_lexer::Span {
            start: expr_span.start,
            end: expr_span.start + word_len,
        };
        if let Some(error) = builtin_word_shadow_error(
            resolver,
            interner,
            span,
            word_symbol,
            def_id,
            ISSUE_MATH_WORD_SHADOWED,
        ) {
            errors.push(error);
        }
    }
    resolve_expr(resolver, interner, &unary.operand, errors);
}

/// Resolve a call callee (preserving marker/struct-base rules) and all arguments.
fn resolve_call_expr(
    resolver: &mut Resolver,
    interner: &Interner,
    call: &radix_syntax::CallExpr,
    errors: &mut Vec<SemanticError>,
) {
    // A parser-claimed marker or receiver word is only a fallback when no value
    // binding wins. A call also admits a same-named function: `vacua()` or
    // `self()` can call that function while bare uses keep their marker/receiver
    // fallback.
    if let ExprKind::Empty(ident) | ExprKind::Self_(ident) = &call.callee.kind {
        record_shadowed_builtin(resolver, call.callee.id, ident.name);
    } else if let ExprKind::Ident(ident) = &call.callee.kind {
        let width_constructor = call.type_args.is_empty()
            && call.args.len() == 1
            && resolver.lookup(ident.name).is_none()
            && radix_types::numeric_width::standalone_width_type(interner.resolve(ident.name))
                .is_some_and(|(_, width)| width.is_unsigned_int());
        if !width_constructor {
            resolve_ident_expr(resolver, interner, ident, true, errors);
        }
    } else if let ExprKind::Member(callee) = &call.callee.kind
        && callee.size_projection.is_none()
    {
        // A call through a type name (`Tab.f()`) is not a static read.
        resolve_member_expr(resolver, interner, callee, false, errors);
    } else {
        resolve_expr(resolver, interner, &call.callee, errors);
    }
    for arg in &call.type_args {
        if let radix_syntax::GenericArgExpr::Type(ty) = arg
            && let radix_syntax::TypeExprKind::Qualified(path, params) = &ty.kind
            && let [base, member] = path.as_slice()
            && params.is_empty()
            && !ty.nullable
            && ty.mode.is_none()
            && resolver
                .lookup_type(base.name)
                .and_then(|id| resolver.assoc_size_projection(id, member.name))
                .is_some_and(|matches| !matches.is_empty())
        {
            errors.push(SemanticError::from_id(
                radix_diagnostics::DiagnosticId::SizeMarkerRequired,
                SemanticErrorKind::ModeMismatch,
                ty.span,
            ));
        }
        if let radix_syntax::GenericArgExpr::Size(shape @ radix_syntax::ShapeExpr::Lift(extent)) =
            arg
            && matches!(extent.as_ref(), radix_syntax::LiftExtent::Proj { .. })
        {
            super::type_expr::resolve_figura_expr(resolver, interner, shape, errors);
        }
    }
    for arg in &call.args {
        resolve_expr(resolver, interner, &arg.value, errors);
    }
}

/// Resolve an optional-chaining receiver and step payload.
fn resolve_optional_chain_expr(
    resolver: &mut Resolver,
    interner: &Interner,
    chain: &radix_syntax::OptionalChainExpr,
    errors: &mut Vec<SemanticError>,
) {
    resolve_expr(resolver, interner, &chain.object, errors);
    match &chain.chain {
        radix_syntax::OptionalChainKind::Member(_) => {}
        radix_syntax::OptionalChainKind::Index(index) => {
            resolve_expr(resolver, interner, index, errors);
        }
        radix_syntax::OptionalChainKind::Call(args) => {
            for arg in args {
                resolve_expr(resolver, interner, &arg.value, errors);
            }
        }
    }
}

/// Resolve a non-null assertion receiver and step payload.
fn resolve_non_null_expr(
    resolver: &mut Resolver,
    interner: &Interner,
    non_null: &radix_syntax::NonNullExpr,
    errors: &mut Vec<SemanticError>,
) {
    resolve_expr(resolver, interner, &non_null.object, errors);
    match &non_null.chain {
        radix_syntax::NonNullKind::Member(_) => {}
        radix_syntax::NonNullKind::Index(index) => {
            resolve_expr(resolver, interner, index, errors);
        }
        radix_syntax::NonNullKind::Call(args) => {
            for arg in args {
                resolve_expr(resolver, interner, &arg.value, errors);
            }
        }
    }
}

/// Resolve a `finge` variant constructor, its field values, and optional cast type.
fn resolve_finge_expr(
    resolver: &mut Resolver,
    interner: &Interner,
    finge: &radix_syntax::VariantExpr,
    errors: &mut Vec<SemanticError>,
) {
    resolve_variant_path(resolver, &finge.variant, errors);
    for field in &finge.fields {
        resolve_expr(resolver, interner, &field.value, errors);
        if let Some(recovery) = &field.recovery {
            resolve_expr(resolver, interner, recovery, errors);
        }
    }
    if let Some(cast) = &finge.cast {
        resolve_type_expr(resolver, interner, cast, errors);
    }
}

/// Resolve a closure's parameters, return/error annotations, and body in a function scope.
fn resolve_clausura_expr(
    resolver: &mut Resolver,
    interner: &Interner,
    clausura: &radix_syntax::ClosureExpr,
    errors: &mut Vec<SemanticError>,
) {
    resolver.enter_scope(ScopeKind::Function);
    for param in &clausura.params {
        resolve_type_expr(resolver, interner, &param.ty, errors);
        if interner.resolve(param.name.name) != "?" {
            define_symbol(
                resolver,
                param.name.name,
                param.name.span,
                SymbolKind::Param,
                false,
                errors,
            );
            record_iuncta_labels_for_name(resolver, interner, param.name.name, &param.ty);
        }
    }
    if let Some(ret) = &clausura.ret {
        resolve_type_expr(resolver, interner, ret, errors);
    }
    if let Some(err) = &clausura.err {
        super::stmt::resolve_failure_type(resolver, interner, err, errors);
    }
    match &clausura.body {
        ClosureBody::Expr(expr) => resolve_expr(resolver, interner, expr, errors),
        ClosureBody::Block(block) | ClosureBody::Then(block) => {
            resolve_block(resolver, interner, block, errors)
        }
        ClosureBody::Do(stmt) => {
            resolver.enter_scope(fac_scope_kind(stmt));
            resolve_block(resolver, interner, &stmt.body, errors);
            resolver.exit_scope();
            if let Some(catch) = &stmt.catch {
                resolve_catch_binding(resolver, interner, catch, errors);
            }
        }
    }
    resolver.exit_scope();
}

/// Resolve a reduction expression's sources, coordinates, binders, filters, and body.
fn resolve_reducta_group<'a>(
    resolver: &mut Resolver,
    interner: &Interner,
    group: &'a Expr,
    errors: &mut Vec<SemanticError>,
) {
    let mut fresh_keys: Vec<&'a radix_syntax::Ident> = Vec::new();
    let resolve_key = |key: &'a Expr,
                       resolver: &mut Resolver,
                       fresh_keys: &mut Vec<&'a radix_syntax::Ident>,
                       errors: &mut Vec<SemanticError>| {
        if let ExprKind::Ident(ident) = &key.kind
            && resolver.lookup(ident.name).is_none()
            && matches!(
                resolver.lookup_variant_bare(ident.name),
                BareVariantLookup::None
            )
        {
            fresh_keys.push(ident);
            return;
        }
        resolve_expr(resolver, interner, key, errors);
    };
    if let ExprKind::Array(array) = &group.kind {
        for element in &array.elements {
            match element {
                radix_syntax::ArrayElement::Expr { expr, marker: None } => {
                    resolve_key(expr, resolver, &mut fresh_keys, errors);
                }
                radix_syntax::ArrayElement::Expr { expr, .. }
                | radix_syntax::ArrayElement::Spread { expr, .. } => {
                    resolve_expr(resolver, interner, expr, errors);
                }
                radix_syntax::ArrayElement::Infer(_) => {}
            }
        }
    } else {
        resolve_key(group, resolver, &mut fresh_keys, errors);
    }
    // Register each unique fresh named-group-key candidate once in the reduction
    // scope so filters and term bodies can read it without emitting `E0768`.
    // Existing outer bindings and `at [axis: pos]` labels were already found by
    // `resolver.lookup(...)` above and never define a second local.
    let mut seen: Vec<radix_lexer::Symbol> = Vec::with_capacity(fresh_keys.len());
    for ident in fresh_keys {
        if !seen.contains(&ident.name) {
            seen.push(ident.name);
            super::stmt::define_apud_symbol(resolver, ident.name, ident.span, errors);
        }
    }
}

fn resolve_reducta_expr(
    resolver: &mut Resolver,
    interner: &Interner,
    reducta: &radix_syntax::ReduceExpr,
    errors: &mut Vec<SemanticError>,
) {
    let space_source = matches!(&reducta.source.kind, ExprKind::Ident(ident)
        if resolver.lookup(ident.name).and_then(|id| resolver.bare_space_def_id(id)).is_some());
    if !space_source {
        resolve_expr(resolver, interner, &reducta.source, errors);
    }
    for source in &reducta.lockstep {
        resolve_expr(resolver, interner, source, errors);
    }
    if let Some(identity) = &reducta.identity {
        resolve_expr(resolver, interner, identity, errors);
    }
    resolver.enter_scope(ScopeKind::Block);
    if !reducta.apud.is_empty() {
        super::stmt::define_labeled_apud_coordinates(resolver, interner, &reducta.apud, errors);
    }
    if let Some(group) = &reducta.group {
        resolve_reducta_group(resolver, interner, group, errors);
    }
    let mutable = reducta.mutability == radix_syntax::AstMutability::Mutable;
    if let Some(pattern) = &reducta.binding_pattern {
        super::stmt::define_binding_pattern(resolver, pattern, mutable, errors);
    }
    // The `filum` word is a directive, not a binding: it defines no
    // symbol, so a body reference to it stays an unknown identifier.
    if let Some(binding) = &reducta.binding {
        if let Some(tail) = &reducta.binding_conversion {
            resolve_conversio_tail(resolver, interner, tail, errors);
        }
        define_symbol(
            resolver,
            binding.name,
            binding.span,
            SymbolKind::Local,
            mutable,
            errors,
        );
    }
    for (index, binding) in reducta.lockstep_bindings.iter().enumerate() {
        if let Some(tail) = reducta
            .lockstep_binding_conversions
            .get(index)
            .and_then(Option::as_ref)
        {
            resolve_conversio_tail(resolver, interner, tail, errors);
        }
        define_symbol(
            resolver,
            binding.name,
            binding.span,
            SymbolKind::Local,
            mutable,
            errors,
        );
    }
    for filter in &reducta.filters {
        resolve_expr(resolver, interner, filter, errors);
    }
    if let Some(body) = &reducta.body {
        resolve_block(resolver, interner, body, errors);
    }
    resolver.exit_scope();
}

/// Resolve field map sources outside, and binders inside, the body scope.
fn resolve_map_expr(
    resolver: &mut Resolver,
    interner: &Interner,
    map: &radix_syntax::MapExpr,
    errors: &mut Vec<SemanticError>,
) {
    for source in &map.sources {
        let space_source = matches!(&source.kind, ExprKind::Ident(ident)
            if resolver.lookup(ident.name).and_then(|id| resolver.bare_space_def_id(id)).is_some());
        if !space_source {
            resolve_expr(resolver, interner, source, errors);
        }
    }
    resolver.enter_scope(ScopeKind::Block);
    if let Some(coords) = &map.apud {
        super::stmt::define_labeled_apud_coordinates(resolver, interner, coords, errors);
    }
    for ident in &map.binders {
        define_symbol(
            resolver,
            ident.name,
            ident.span,
            SymbolKind::Local,
            false,
            errors,
        );
    }
    if let Some(ty) = &map.conversion {
        resolve_type_expr(resolver, interner, ty, errors);
    }
    resolve_block(resolver, interner, &map.body, errors);
    resolver.exit_scope();
}

/// Resolve a prefix-scan expression's source, coordinates, binder, and body.
fn resolve_scan_expr(
    resolver: &mut Resolver,
    interner: &Interner,
    scan: &radix_syntax::ScanExpr,
    errors: &mut Vec<SemanticError>,
) {
    resolve_expr(resolver, interner, &scan.source, errors);
    resolver.enter_scope(ScopeKind::Block);
    for coordinate in &scan.apud {
        super::stmt::define_apud_symbol(resolver, coordinate.name, coordinate.span, errors);
    }
    if let Some(group) = &scan.group {
        resolve_expr(resolver, interner, group, errors);
    }
    if let Some(tail) = &scan.binding_conversion {
        resolve_conversio_tail(resolver, interner, tail, errors);
    }
    // The `filum` word is a directive, not a binding. The conversion
    // tail resolves before the body binder is introduced.
    define_symbol(
        resolver,
        scan.binding.name,
        scan.binding.span,
        SymbolKind::Local,
        false,
        errors,
    );
    resolve_block(resolver, interner, &scan.body, errors);
    resolver.exit_scope();
}

/// Resolve a sort expression's source, optional key binder, and comparator body.
fn resolve_sort_expr(
    resolver: &mut Resolver,
    interner: &Interner,
    sort: &radix_syntax::SortExpr,
    errors: &mut Vec<SemanticError>,
) {
    resolve_expr(resolver, interner, &sort.source, errors);
    resolver.enter_scope(ScopeKind::Block);
    if let Some(binding) = &sort.binding {
        define_symbol(
            resolver,
            binding.name,
            binding.span,
            SymbolKind::Local,
            sort.mutability == radix_syntax::AstMutability::Mutable,
            errors,
        );
    }
    if let Some(body) = &sort.body {
        resolve_block(resolver, interner, body, errors);
    }
    resolver.exit_scope();
}

/// Resolve a keyed sort expression's source and optional trailing range expression.
/// Key identifiers are projections on the source element type and are checked in typecheck.
fn resolve_sort_keys_expr(
    resolver: &mut Resolver,
    interner: &Interner,
    sort: &radix_syntax::SortKeysExpr,
    errors: &mut Vec<SemanticError>,
) {
    resolve_expr(resolver, interner, &sort.source, errors);
    if let Some(range) = &sort.range {
        resolve_expr(resolver, interner, &range.expr, errors);
    }
}

/// Resolve array literal expressions and spreads.
fn resolve_array_expr(
    resolver: &mut Resolver,
    interner: &Interner,
    array: &radix_syntax::ArrayExpr,
    errors: &mut Vec<SemanticError>,
) {
    for element in &array.elements {
        match element {
            radix_syntax::ArrayElement::Expr { expr, .. }
            | radix_syntax::ArrayElement::Spread { expr, .. } => {
                resolve_expr(resolver, interner, expr, errors);
            }
            radix_syntax::ArrayElement::Infer(_) => {}
        }
    }
}

/// Resolve object literal computed keys, spreads, and field values.
fn resolve_object_expr(
    resolver: &mut Resolver,
    interner: &Interner,
    object: &radix_syntax::ObjectExpr,
    errors: &mut Vec<SemanticError>,
) {
    for field in &object.fields {
        match &field.key {
            radix_syntax::ObjectKey::Computed(expr) | radix_syntax::ObjectKey::Spread(expr) => {
                resolve_expr(resolver, interner, expr, errors);
            }
            _ => {}
        }
        if let Some(value) = &field.value {
            resolve_expr(resolver, interner, value, errors);
        }
        if let Some(recovery) = &field.recovery {
            resolve_expr(resolver, interner, recovery, errors);
        }
    }
}

/// Resolve an interval expression's start, end, and optional step.
fn resolve_intervallum_expr(
    resolver: &mut Resolver,
    interner: &Interner,
    range: &radix_syntax::RangeExpr,
    errors: &mut Vec<SemanticError>,
) {
    resolve_expr(resolver, interner, &range.start, errors);
    resolve_expr(resolver, interner, &range.end, errors);
    if let Some(step) = &range.step {
        resolve_expr(resolver, interner, step, errors);
    }
}

/// Resolve a conversion expression's operand, target type, and optional recovery expression.
fn resolve_conversio_expr(
    resolver: &mut Resolver,
    interner: &Interner,
    conversio: &radix_syntax::ConversionExpr,
    errors: &mut Vec<SemanticError>,
) {
    resolve_expr(resolver, interner, &conversio.expr, errors);
    // Conversion targets use type-position lookup; a `via` formatting
    // hint is not part of this traversal and must not be mistaken for a
    // lexical type name.
    let ConversionTarget::Explicit(ty) = &conversio.target;
    resolve_conversion_target_type(resolver, interner, ty, errors);
    if let Some(recovery) = &conversio.recovery {
        resolve_expr(resolver, interner, recovery, errors);
    }
}

/// Preserve a visible value's precedence over a parser-claimed builtin spelling.
///
/// The node-to-definition record survives scope exit. `lower_shadowed_builtin` uses its
/// presence as the decision, then resolves the spelling in lowering's local environment;
/// the AST resolver's local definition ID is not copied into a HIR path. No record means
/// this helper leaves the builtin fallback available; it does not validate that builtin.
fn record_shadowed_builtin(
    resolver: &mut Resolver,
    node: radix_syntax::NodeId,
    name: radix_lexer::Symbol,
) {
    let Some(def_id) = resolver.lookup(name) else {
        return;
    };
    if resolver
        .get_symbol(def_id)
        .is_some_and(|symbol| !symbol.kind.is_value_name())
    {
        return;
    }
    resolver.record_shadowed_builtin(node, def_id);
}

/// Record a marker shadow only when the visible value is not function-kind.
///
/// This is a symbol-kind test, not a callable-type test: locals, parameters, and
/// constants can win even if their eventual value type is a function. Selective
/// import members also retain their collected local kind here. An absent name
/// or a non-value/function-kind symbol leaves lowering's marker fallback intact.
fn record_shadowed_marker(
    resolver: &mut Resolver,
    node: radix_syntax::NodeId,
    name: radix_lexer::Symbol,
) {
    let Some(def_id) = resolver.lookup(name) else {
        return;
    };
    if resolver
        .get_symbol(def_id)
        .is_some_and(|symbol| !symbol.kind.is_value_name() || symbol.kind == SymbolKind::Function)
    {
        return;
    }
    resolver.record_shadowed_builtin(node, def_id);
}

/// The enum-variant definition an `est` right-hand side names, if any.
///
/// An `est`/`non est` target denotes a type, not an ordinary value path. A
/// variant can denote its member type without appearing in the nominal type
/// namespace. Resolution and HIR lowering share this classification: a bare
/// name must identify one variant, a two-segment path can name a local enum
/// member, and a longer qualified path must resolve through an imported module.
/// Type arguments or any other type-expression shape yield `None`, as do
/// missing, ambiguous, or unrecognized variant paths. This only classifies the
/// target; it does not check the tested value's type, inspect the outer access/
/// nullable flags, or record a namespace-use mark. The returned identity belongs
/// to the resolver's variant index, not to an interned type arena.
pub fn est_target_variant(resolver: &Resolver, ty: &TypeExpr) -> Option<DefId> {
    match &ty.kind {
        TypeExprKind::Named(name, params) if params.is_empty() => {
            resolver.lookup_variant_bare(name.name).def_id()
        }
        TypeExprKind::Qualified(path, params) if params.is_empty() && path.len() == 2 => {
            let parent = resolver.lookup(path[0].name)?;
            if resolver
                .get_symbol(parent)
                .is_some_and(|symbol| symbol.kind == SymbolKind::Enum)
            {
                resolver.variant_child(parent, path[1].name)
            } else {
                None
            }
        }
        TypeExprKind::Qualified(path, params) if path.len() >= 3 && params.is_empty() => {
            match resolver
                .qualified_variant_path(&path.iter().map(|ident| ident.name).collect::<Vec<_>>())
            {
                QualifiedVariantPathLookup::Variant(def_id) => Some(def_id),
                QualifiedVariantPathLookup::NotQualified
                | QualifiedVariantPathLookup::UnknownVariant => None,
            }
        }
        _ => None,
    }
}

/// Resolve the type-test target of `est` / `non est`, not a value comparison.
///
/// The right-hand side is always a type, so this is ordinary type resolution
/// with one addition and one subtraction. An enum-variant target (`r est M`)
/// is legal — it tests the variant's member type. A name that resolves to a
/// value — a declared constant, or the `verum`/`falsum` literals — is rejected
/// by name: value comparison belongs to the equality family.
fn resolve_est_type_target(
    resolver: &mut Resolver,
    interner: &Interner,
    ty: &TypeExpr,
    errors: &mut Vec<SemanticError>,
) {
    if let TypeExprKind::Union(members) = &ty.kind {
        for member in members {
            resolve_est_type_target(resolver, interner, member, errors);
        }
        return;
    }
    if est_target_variant(resolver, ty).is_some() {
        return;
    }
    let handled = match &ty.kind {
        TypeExprKind::Named(name, params) if params.is_empty() => {
            if ty.builtin_head.is_some_and(|head| {
                radix_types::BuiltinTypeHead::from_syntax(head).is_resolvable_builtin_head()
            }) {
                false
            } else {
                check_est_named_value_target(resolver, interner, name, errors)
            }
        }
        TypeExprKind::Qualified(path, params) if params.is_empty() => {
            check_est_qualified_value_target(resolver, path, errors)
        }
        _ => false,
    };
    if !handled {
        resolve_type_expr(resolver, interner, ty, errors);
    }
}

/// Reject bare value names, boolean literals, or ambiguous variants on `est` RHS.
///
/// Returns `true` when this helper emitted a specific diagnostic and ordinary
/// type-expression resolution should be skipped.
fn check_est_named_value_target(
    resolver: &Resolver,
    interner: &Interner,
    name: &radix_syntax::Ident,
    errors: &mut Vec<SemanticError>,
) -> bool {
    let source = interner.resolve(name.name);
    if is_builtin_type(source)
        || resolver.lookup_type(name.name).is_some()
        || resolver.lookup_selective_import_type(name.name).is_some()
    {
        return false;
    }
    // `verum` / `falsum` are boolean literal keywords, never types.
    if matches!(
        radix_lexer::lookup_keyword_spec(source).and_then(|spec| spec.token_kind.clone()),
        Some(radix_lexer::TokenKind::Verum | radix_lexer::TokenKind::Falsum)
    ) {
        errors.push(est_value_rhs_error(name.span));
        return true;
    }
    if let Some(def_id) = resolver.lookup(name.name) {
        if resolver
            .get_symbol(def_id)
            .is_some_and(|symbol| symbol.kind.is_value_name())
        {
            errors.push(est_value_rhs_error(name.span));
            return true;
        }
        return false;
    }
    if matches!(
        resolver.lookup_variant_bare(name.name),
        BareVariantLookup::Ambiguous { .. }
    ) {
        errors.push(SemanticError::from_id(
            radix_diagnostics::DiagnosticId::VariantAmbiguous,
            SemanticErrorKind::VariableUndefined,
            name.span,
        ));
        return true;
    }
    false
}

/// Reject an imported constant or function used as an `est` type-test target.
fn check_est_qualified_value_target(
    resolver: &Resolver,
    path: &[radix_syntax::Ident],
    errors: &mut Vec<SemanticError>,
) -> bool {
    let Some((namespace, member)) = path.first().zip(path.last()) else {
        return false;
    };
    if !resolver.namespace_exports_member(namespace.name, member.name) {
        return false;
    }
    let exports_value = resolver
        .namespace_file_const(namespace.name, member.name)
        .is_some()
        || resolver
            .namespace_file_function(namespace.name, member.name)
            .is_some();
    if exports_value {
        errors.push(est_value_rhs_error(member.span));
        return true;
    }
    false
}

/// Construct the type-test diagnostic for a value used as the right-hand target.
fn est_value_rhs_error(span: radix_lexer::Span) -> SemanticError {
    SemanticError::from_id(
        radix_diagnostics::DiagnosticId::IsValueRhs,
        SemanticErrorKind::OperandTypesInvalid,
        span,
    )
}

/// Resolve a member expression.
///
/// Receiver-dependent field/method membership is not checked here. For a module receiver,
/// only a strict imported spelling surface can reject the suffix at this point; accepting
/// a spelling does not prove export existence, visibility, callability, or availability.
///
/// `allow_struct_base` lets a genus name stand as the base of a read
/// (`Tab.Z`): this walk does not consult field metadata, so typecheck decides from
/// the field's modifier whether the member is a static field and diagnoses misuse.
/// A call callee passes `false` and keeps `name_not_value`.
fn resolve_member_expr(
    resolver: &mut Resolver,
    interner: &Interner,
    expr: &radix_syntax::MemberExpr,
    allow_struct_base: bool,
    errors: &mut Vec<SemanticError>,
) {
    if is_space_name(resolver, &expr.object) {
        return;
    }
    // Enum-variant paths (e.g. `Color.rubrum`) must be accepted in
    // expression position even though the bare enum name is not a
    // value. Mirror the HIR `lower_membrum` logic.
    if let ExprKind::Ident(base) = &expr.object.kind
        && resolve_enum_variant_member(resolver, base, &expr.member, errors)
    {
        return;
    }
    // A value read through an import binding (`module.NAME`, `module.Tab.Z`) is
    // a use of the import, even when later folding or lowering drops the
    // namespace path from the HIR.
    if let ExprKind::Ident(base) = &expr.object.kind
        && let Some(def_id) = resolver.lookup(base.name)
        && resolver
            .get_symbol(def_id)
            .is_some_and(|symbol| symbol.kind == SymbolKind::Module)
    {
        resolver.mark_namespace_used(base.name);
    }
    if allow_struct_base
        && let ExprKind::Ident(base) = &expr.object.kind
        && let Some(def_id) = resolver.lookup(base.name)
        && resolver
            .get_symbol(def_id)
            .is_some_and(|symbol| symbol.kind == SymbolKind::Struct)
    {
        return;
    }
    if let ExprKind::Ident(base) = &expr.object.kind {
        let resolved = resolver.lookup(base.name);
        if allow_struct_base
            && let Some(def) = resolved
            && resolver
                .assoc_size_projection(def, expr.member.name)
                .is_some_and(|matches| !matches.is_empty())
        {
            errors.push(SemanticError::from_id(
                radix_diagnostics::DiagnosticId::NameNotValue,
                SemanticErrorKind::VariableUndefined,
                expr.object.span.merge(expr.member.span),
            ));
            return;
        }
        if resolved.is_some_and(|def| {
            resolver.width_marker(def).is_some()
                || resolver
                    .get_symbol(def)
                    .is_some_and(|symbol| symbol.kind == SymbolKind::TypeParam)
        }) || (resolved.is_none()
            && radix_types::NumericWidth::constant_marker(interner.resolve(base.name)).is_some())
        {
            return;
        }
    }
    resolve_expr(resolver, interner, &expr.object, errors);
    // Strict library-pack surfaces are total for the library they
    // define: only the listed surface spellings resolve at the source
    // boundary. Post-HIR canonical lookups could resolve the installed
    // member, so reject the non-listed spelling here (SEM010).
    if let ExprKind::Ident(base) = &expr.object.kind
        && let Some(def_id) = resolver.lookup(base.name)
        && let Some(symbol) = resolver.get_symbol(def_id)
        && symbol.kind == SymbolKind::Module
    {
        if !resolver.namespace_member_surface_valid(symbol.name, expr.member.name) {
            errors.push(
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::NamespaceMissingExport,
                    SemanticErrorKind::MemberUndefined,
                    expr.member.span,
                )
                .with_arg("member", interner.resolve(expr.member.name).to_owned()),
            );
        } else if let Some(dep) =
            resolver.imported_export_deprecation(symbol.name, expr.member.name)
        {
            errors.push(crate::locale::deprecated_spelling_semantic_error(
                resolver.edition(),
                crate::locale::DeprecatedSpellingKind::LibraryMember,
                &dep.alias,
                &dep.replacement,
                dep.retired,
                expr.member.span,
            ));
        }
    }
}

/// Handle a member whose bare receiver resolves to an enum definition.
///
/// Returns true once the receiver is known to be an enum, even on a rejected
/// suffix, to avoid a second generic `name_not_value` error for that receiver.
/// False means ordinary member resolution must continue. A matching child wins
/// before bare-name ambiguity or wrong-kind suffix diagnostics are considered.
fn resolve_enum_variant_member(
    resolver: &mut Resolver,
    enum_ident: &radix_syntax::Ident,
    variant_ident: &radix_syntax::Ident,
    errors: &mut Vec<SemanticError>,
) -> bool {
    let Some(enum_def) = resolver.lookup(enum_ident.name) else {
        return false;
    };
    let Some(enum_symbol) = resolver.get_symbol(enum_def) else {
        return false;
    };
    if enum_symbol.kind != SymbolKind::Enum {
        return false;
    }

    if resolver
        .variant_child(enum_def, variant_ident.name)
        .is_some()
    {
        return true;
    }

    // `A.X` where the suffix is not one of A's variants: if the bare name is
    // a variant of several unions, the ambiguity is the honest diagnostic;
    // otherwise fall back to the existing bare-table + unknown-variant path.
    if matches!(
        resolver.lookup_variant_bare(variant_ident.name),
        BareVariantLookup::Ambiguous { .. }
    ) {
        errors.push(SemanticError::from_id(
            radix_diagnostics::DiagnosticId::VariantAmbiguous,
            SemanticErrorKind::VariableUndefined,
            variant_ident.span,
        ));
        return true;
    }

    let Some(variant_def) = resolver.lookup(variant_ident.name) else {
        errors.push(SemanticError::from_id(
            radix_diagnostics::DiagnosticId::UnknownVariant,
            SemanticErrorKind::VariableUndefined,
            variant_ident.span,
        ));
        return true;
    };
    let Some(variant_symbol) = resolver.get_symbol(variant_def) else {
        errors.push(SemanticError::from_id(
            radix_diagnostics::DiagnosticId::UnknownVariant,
            SemanticErrorKind::VariableUndefined,
            variant_ident.span,
        ));
        return true;
    };
    if variant_symbol.kind != SymbolKind::Variant {
        errors.push(SemanticError::from_id(
            radix_diagnostics::DiagnosticId::NameNotVariant,
            SemanticErrorKind::VariableUndefined,
            variant_ident.span,
        ));
        return true;
    }
    errors.push(SemanticError::from_id(
        radix_diagnostics::DiagnosticId::UnknownVariant,
        SemanticErrorKind::VariableUndefined,
        variant_ident.span,
    ));
    true
}

/// Resolve the variant path of a `finge` construction.
///
/// A single-segment path (`finge Bonum { … }`) uses lexical lookup, then the bare
/// variant index when no lexical binding exists. A two-segment path such as
/// `finge Exitus.Bonum { … }` first tries the named enum/union parent; otherwise
/// `resolve_variant_path_without_enum_parent` owns the imported-path and suffix fallback.
/// A path with leading segments (`finge a.A.X { … }`) must resolve its qualifier:
/// a qualified imported parent uses the imported union's parent link, and an
/// unrecognized prefix fails closed. `missing.A.X` must never silently select local `A.X`.
fn resolve_variant_path(
    resolver: &mut Resolver,
    path: &[radix_syntax::Ident],
    errors: &mut Vec<SemanticError>,
) {
    let Some((last, init)) = path.split_last() else {
        return;
    };
    if path.len() == 1 {
        return resolve_variant_ident(resolver, last, errors);
    }
    if path.len() >= 3 {
        resolve_deep_qualified_variant_path(resolver, path, last, errors);
        return;
    }
    let Some(parent) = init.last() else {
        return;
    };
    resolve_two_segment_variant_path(resolver, path, parent, last, errors);
}

/// Resolve a bare variant without treating arbitrary visible values as constructors.
///
/// The lexical binding wins when present and must have variant kind. Otherwise a
/// single per-parent variant candidate is accepted; ambiguity is diagnosed rather
/// than choosing whichever declaration was registered first.
pub(super) fn resolve_variant_ident(
    resolver: &mut Resolver,
    ident: &radix_syntax::Ident,
    errors: &mut Vec<SemanticError>,
) {
    let Some(def_id) = resolver.lookup(ident.name) else {
        // Variants no longer occupy the bare scope table: consult the
        // per-union namespace. Exactly one defining union resolves; two or
        // more is an explicit ambiguity, never a silent pick.
        match resolver.lookup_variant_bare(ident.name) {
            BareVariantLookup::Single(_) => return,
            BareVariantLookup::Ambiguous { .. } => {
                errors.push(SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::VariantAmbiguous,
                    SemanticErrorKind::VariableUndefined,
                    ident.span,
                ));
                return;
            }
            BareVariantLookup::None => {}
        }
        errors.push(SemanticError::from_id(
            radix_diagnostics::DiagnosticId::UnknownVariant,
            SemanticErrorKind::VariableUndefined,
            ident.span,
        ));
        return;
    };

    let Some(symbol) = resolver.get_symbol(def_id) else {
        errors.push(SemanticError::from_id(
            radix_diagnostics::DiagnosticId::UnknownVariant,
            SemanticErrorKind::VariableUndefined,
            ident.span,
        ));
        return;
    };

    if symbol.kind != SymbolKind::Variant {
        errors.push(SemanticError::from_id(
            radix_diagnostics::DiagnosticId::NameNotVariant,
            SemanticErrorKind::VariableUndefined,
            ident.span,
        ));
    }
}
