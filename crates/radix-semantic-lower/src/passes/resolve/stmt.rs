//! Statement, declaration, scope, loop, and selective-import resolution.
//!
//! Walks AST statements in lexical order, opens and closes function/loop/block scopes,
//! checks return/break/continue placement, resolves selective imports against installed
//! file interfaces, and installs local bindings, tuple labels, and closed-set hints.

use crate::{
    BareVariantLookup, Primitive, QualifiedVariantPathLookup, Resolver, ScopeKind, SemanticError,
    SemanticErrorKind, Symbol, SymbolKind, TypeTable,
};
use radix_hir::DefId;
use radix_lexer::Interner;
use radix_syntax::{
    AssignOp, BindingPattern, BlockStmt, CatchClause, ConversionTarget, DescribeDecl, Expr,
    ExprKind, IfBody, IfStmt, Program, Stmt, StmtKind, TypeExpr, TypeExprKind,
};

use super::ISSUE_OUTPUT_WORD_SHADOWED;
use super::expr::{
    builtin_word_shadow_error, is_enum_iteration_source, mark_space_operand, member_segments,
    resolve_expr, space_operand_namespace,
};
use super::pattern::{elige_case_not_member_error, resolve_discerne};
use super::type_expr::{resolve_conversion_target_type, resolve_type_expr, resolve_type_ident};

/// Resolve one statement in the current lexical environment, accumulating errors.
///
/// Collected top-level declaration names are reused; parameter, pattern, and
/// statement-local bindings are allocated during the walk. Top-level initializers can
/// therefore see names collection already reserved, unlike sequential block-local bindings.
/// An ordinary local initializer sees the previous environment, but a parser-generated
/// conversion-assignment initializer needs its own binding as an assignment target.
/// Function parameters enter in order, before their defaults, so earlier parameters
/// and the current parameter are visible to that default. This walk does not assign
/// expression types or validate function return/alternate-exit signatures completely.
pub(super) fn resolve_stmt(
    resolver: &mut Resolver,
    interner: &Interner,
    stmt: &Stmt,
    errors: &mut Vec<SemanticError>,
) {
    match &stmt.kind {
        StmtKind::SizeDecl(decl) => resolve_size_decl(resolver, interner, decl, errors),
        StmtKind::Var(decl) => resolve_var_decl(resolver, interner, decl, errors),
        StmtKind::Func(decl) => resolve_func_decl(resolver, interner, decl, errors),
        StmtKind::Class(decl) => resolve_class_decl(resolver, interner, decl, errors),
        StmtKind::Interface(decl) => resolve_interface_decl(resolver, interner, decl, errors),
        StmtKind::TypeAlias(decl) => resolve_type_alias_decl(resolver, interner, decl, errors),
        // Relational schema declarations are resolved by `resolve_schema_decls`
        // (after alias lowering so column types may reference aliases): a
        // schema introduces no value bindings or local scopes for this pass,
        // and its ordered column metadata is type-level only. The written
        // column types still pass through this lexical type walk so a column
        // type is refused here exactly as it would be in any other type
        // position.
        StmtKind::Schema(decl) => resolve_schema_column_types(resolver, interner, decl, errors),
        StmtKind::Space(decl) => resolve_space_decl(resolver, interner, decl, errors),
        StmtKind::Enum(_) | StmtKind::Pass(_) | StmtKind::Stop | StmtKind::Import(_) => {}
        StmtKind::Union(decl) => resolve_union_decl(resolver, interner, decl, errors),
        StmtKind::Block(block) => resolve_block(resolver, interner, block, errors),
        StmtKind::Expr(expr) => resolve_expr_stmt(resolver, interner, expr, errors),
        StmtKind::IncDec(inc_dec) => resolve_expr(resolver, interner, &inc_dec.target, errors),
        StmtKind::If(si) => resolve_si_stmt(resolver, interner, si, errors),
        StmtKind::For(itera) => {
            resolve_itera_clauses(resolver, interner, itera, 0, errors);
            if let Some(catch) = &itera.catch {
                resolve_catch_binding(resolver, interner, catch, errors);
            }
        }
        StmtKind::Switch(elige) => resolve_elige_stmt(resolver, interner, elige, errors),
        StmtKind::Match(discerne) => resolve_discerne(resolver, interner, discerne, errors),
        StmtKind::Guard(custodi) => {
            for clause in &custodi.clauses {
                resolve_expr(resolver, interner, &clause.cond, errors);
                resolve_if_body(resolver, interner, &clause.body, errors);
            }
        }
        StmtKind::Do(fac) => resolve_fac_stmt(resolver, interner, fac, errors),
        StmtKind::Return(redde) => resolve_redde_stmt(resolver, interner, redde, stmt.span, errors),
        StmtKind::ReturnThread(redde_filum) => {
            if let Some(value) = &redde_filum.value {
                resolve_expr(resolver, interner, value, errors);
            }
        }
        StmtKind::Break(rumpe) => resolve_rumpe_stmt(resolver, rumpe, errors),
        StmtKind::Continue(perge) => resolve_perge_stmt(resolver, perge, errors),
        StmtKind::Throw(iace) => resolve_expr(resolver, interner, &iace.value, errors),
        StmtKind::Panic(mori) => resolve_expr(resolver, interner, &mori.value, errors),
        StmtKind::ReturnAwait(reddet) => resolve_expr(resolver, interner, &reddet.future, errors),
        StmtKind::YieldAwait(cede_exspecta) => {
            resolve_expr(resolver, interner, &cede_exspecta.future, errors)
        }
        StmtKind::AwaitDiscard(exspecta) => {
            resolve_expr(resolver, interner, &exspecta.future, errors)
        }
        StmtKind::Assert(adfirma) => {
            resolve_expr(resolver, interner, &adfirma.cond, errors);
            if let Some(message) = &adfirma.message {
                resolve_expr(resolver, interner, message, errors);
            }
        }
        StmtKind::Require(require) => {
            resolve_expr(resolver, interner, &require.cond, errors);
            resolve_expr(resolver, interner, &require.error, errors);
        }
        StmtKind::Reject(reject) => {
            resolve_expr(resolver, interner, &reject.cond, errors);
            resolve_expr(resolver, interner, &reject.error, errors);
        }
        StmtKind::Output(scribe) => {
            if let Some(def_id) = resolver.lookup(scribe.word.name)
                && let Some(error) = builtin_word_shadow_error(
                    resolver,
                    interner,
                    scribe.word.span,
                    scribe.word.name,
                    def_id,
                    ISSUE_OUTPUT_WORD_SHADOWED,
                )
            {
                errors.push(error);
            }
            for arg in &scribe.args {
                resolve_expr(resolver, interner, arg, errors);
            }
        }
        StmtKind::Entry(incipit) => resolve_incipit_stmt(resolver, interner, incipit, errors),
        StmtKind::Describe(test) => resolve_probandum(resolver, interner, test, errors),
        StmtKind::Test(case) => resolve_block(resolver, interner, &case.body, errors),
        StmtKind::Extract(ex) => resolve_ex_stmt(resolver, interner, ex, errors),
    }
}

/// Resolve a `size` binding declaration, rejecting negative literal lifts.
fn resolve_size_decl(
    resolver: &mut Resolver,
    interner: &Interner,
    decl: &radix_syntax::SizeDecl,
    errors: &mut Vec<SemanticError>,
) {
    // A lifted size is immutable and snapshots its source expression
    // before its own name enters scope. A size is a natural, so a
    // negative literal fails the lift store at compile time. This
    // check does not establish the sign of a computed runtime value.
    resolve_expr(resolver, interner, &decl.init, errors);
    if !decl.is_static
        && let ExprKind::Unary(unary) = &decl.init.kind
        && unary.op == radix_syntax::UnOp::Neg
        && matches!(unary.operand.kind, ExprKind::Literal(..))
    {
        errors.push(SemanticError::from_id(
            radix_diagnostics::DiagnosticId::SizeLiftNegative,
            SemanticErrorKind::ConversionInvalid,
            decl.init.span,
        ));
    }
    if interner.resolve(decl.name.name) != "?"
        && !matches!(resolver.current().kind, ScopeKind::Global)
    {
        define_symbol(
            resolver,
            decl.name.name,
            decl.name.span,
            if decl.is_static {
                SymbolKind::IndexParam
            } else {
                SymbolKind::Local
            },
            false,
            errors,
        );
    }
}

/// Resolve a variable declaration, handling conversion-assignment self-target scoping.
fn resolve_var_decl(
    resolver: &mut Resolver,
    interner: &Interner,
    decl: &radix_syntax::VarDecl,
    errors: &mut Vec<SemanticError>,
) {
    if let Some(ty) = &decl.ty {
        if let TypeExprKind::Named(ident, args) = &ty.kind
            && args.is_empty()
            && ty.builtin_head.is_none()
            && radix_lexer::RETIRED_VAR_WORDS.contains(&interner.resolve(ident.name))
            && resolver.lookup_type(ident.name).is_none()
            && resolver.lookup_selective_import_type(ident.name).is_none()
        {
            let name = match &decl.binding {
                BindingPattern::Ident(id) => interner.resolve(id.name).to_owned(),
                _ => "_".to_owned(),
            };
            errors.push(
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::VarRetired,
                    SemanticErrorKind::TypeUndefined,
                    ident.span,
                )
                .with_arg("keyword", interner.resolve(ident.name).to_owned())
                .with_arg("name", name),
            );
        } else {
            resolve_type_expr(resolver, interner, ty, errors);
        }
    }
    let local_scope = !matches!(resolver.current().kind, ScopeKind::Global);
    // A typed `↤` initializer has the binding being declared as its own
    // assignment target (the parser synthesized it), so the binding
    // must be in scope while the initializer resolves. Define it up
    // front and skip the post-init definition so one def_id serves
    // both the target and the declaration.
    let conversion_assign_init = decl.init.as_ref().is_some_and(|init| {
        matches!(
            &init.kind,
            ExprKind::Assign(assign) if matches!(assign.op, AssignOp::ConversionAssign | AssignOp::ShapedConversionAssign(_))
        )
    });
    let mutable = decl.mutability == radix_syntax::AstMutability::Mutable;
    if conversion_assign_init && local_scope {
        define_binding_pattern(resolver, &decl.binding, mutable, errors);
        record_iuncta_labels_for_var(resolver, interner, decl);
    }
    if let Some(init) = &decl.init {
        resolve_expr(resolver, interner, init, errors);
    }
    if local_scope && !conversion_assign_init {
        define_binding_pattern(resolver, &decl.binding, mutable, errors);
        record_iuncta_labels_for_var(resolver, interner, decl);
    }
}

/// Resolve a failure channel while preserving the lowering diagnostic for missing namespaces.
pub(super) fn resolve_failure_type(
    resolver: &mut Resolver,
    interner: &Interner,
    ty: &TypeExpr,
    errors: &mut Vec<SemanticError>,
) {
    let start = errors.len();
    resolve_type_expr(resolver, interner, ty, errors);
    for error in &mut errors[start..] {
        if error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::SemanticUnknownNamespace) {
            error.diagnostic_id =
                Some(radix_diagnostics::DiagnosticId::SemanticUnknownNamespace008);
        }
    }
}

/// Resolve a top-level or nested function declaration inside a fresh function scope.
fn resolve_func_decl(
    resolver: &mut Resolver,
    interner: &Interner,
    decl: &radix_syntax::FuncDecl,
    errors: &mut Vec<SemanticError>,
) {
    resolver.enter_scope(ScopeKind::Function);
    for param in &decl.type_params {
        define_generic_param(resolver, param, errors);
    }
    resolve_generic_bounds(resolver, interner, &decl.type_params, errors);
    resolve_generic_type_defaults(resolver, interner, &decl.type_params, errors);
    for param in &decl.params {
        resolve_func_param(resolver, interner, param, true, errors);
    }
    define_modifier_locals(resolver, &decl.modifiers, errors);
    if let Some(ret) = &decl.ret {
        resolve_type_expr(resolver, interner, ret, errors);
    }
    // The `⇥ E` channel is a type position: resolve it so a namespace named
    // only there is a recorded use of its import.
    if let Some(err) = &decl.err {
        resolve_failure_type(resolver, interner, err, errors);
    }
    if let Some(body) = &decl.body {
        resolve_block(resolver, interner, body, errors);
    }
    resolver.exit_scope();
}

/// Resolve one function or method parameter, its annotation hints, and its default value.
fn resolve_func_param(
    resolver: &mut Resolver,
    interner: &Interner,
    param: &radix_syntax::Param,
    record_hints_for_hole: bool,
    errors: &mut Vec<SemanticError>,
) {
    resolve_type_expr(resolver, interner, &param.ty, errors);
    let binding_name = param.alias.as_ref().unwrap_or(&param.name);
    let is_named = interner.resolve(param.name.name) != "?";
    if is_named {
        let mutable = param.mode == radix_syntax::AstParamMode::Mut
            || param.ty.mode == Some(radix_syntax::TypeMode::Mut);
        define_symbol(
            resolver,
            binding_name.name,
            binding_name.span,
            SymbolKind::Param,
            mutable,
            errors,
        );
    }
    if is_named || record_hints_for_hole {
        record_iuncta_labels_for_name(resolver, interner, binding_name.name, &param.ty);
    }
    if let Some(default) = &param.default {
        resolve_expr(resolver, interner, default, errors);
    }
}

/// Define mutable locals introduced by function or method modifiers.
fn define_modifier_locals(
    resolver: &mut Resolver,
    modifiers: &[radix_syntax::FuncModifier],
    errors: &mut Vec<SemanticError>,
) {
    for modifier in modifiers {
        let ident = match modifier {
            radix_syntax::FuncModifier::Arguments(ident)
            | radix_syntax::FuncModifier::Errors(ident)
            | radix_syntax::FuncModifier::Options(ident)
            | radix_syntax::FuncModifier::Exit(radix_syntax::ExitValue::Name(ident)) => ident,
            _ => continue,
        };
        define_symbol(
            resolver,
            ident.name,
            ident.span,
            SymbolKind::Local,
            true,
            errors,
        );
    }
}

/// Resolve a class (`genus`) declaration's generic parameters, contracts, fields, and methods.
fn resolve_class_decl(
    resolver: &mut Resolver,
    interner: &Interner,
    decl: &radix_syntax::ClassDecl,
    errors: &mut Vec<SemanticError>,
) {
    resolver.enter_scope(ScopeKind::Module);
    for param in &decl.type_params {
        define_generic_param(resolver, param, errors);
    }
    resolve_generic_bounds(resolver, interner, &decl.type_params, errors);
    resolve_generic_type_defaults(resolver, interner, &decl.type_params, errors);
    for contract in &decl.implements {
        resolve_contract_ref(resolver, interner, contract, errors);
    }
    for member in &decl.members {
        match &member.kind {
            radix_syntax::ClassMemberKind::Field(field) => {
                resolve_type_expr(resolver, interner, &field.ty, errors);
                if let Some(init) = &field.init {
                    resolve_expr(resolver, interner, init, errors);
                }
            }
            radix_syntax::ClassMemberKind::ConstSize { name, init } => {
                if let Some(init) = init {
                    resolve_expr(resolver, interner, init, errors);
                }
                let is_owner_size = decl.type_params.iter().any(|param| {
                    param.kind == radix_syntax::GenericParamKind::Size
                        && param.name.name == name.name
                });
                if !is_owner_size {
                    define_symbol(
                        resolver,
                        name.name,
                        name.span,
                        SymbolKind::Field,
                        false,
                        errors,
                    );
                }
            }
            radix_syntax::ClassMemberKind::Method(method) => {
                resolve_class_method(resolver, interner, method, errors);
            }
        }
    }
    resolver.exit_scope();
}

/// Resolve one class method inside a fresh function scope.
fn resolve_class_method(
    resolver: &mut Resolver,
    interner: &Interner,
    method: &radix_syntax::FuncDecl,
    errors: &mut Vec<SemanticError>,
) {
    resolver.enter_scope(ScopeKind::Function);
    for param in &method.type_params {
        define_generic_param(resolver, param, errors);
    }
    resolve_generic_bounds(resolver, interner, &method.type_params, errors);
    resolve_generic_type_defaults(resolver, interner, &method.type_params, errors);
    for param in &method.params {
        resolve_func_param(resolver, interner, param, false, errors);
    }
    define_modifier_locals(resolver, &method.modifiers, errors);
    if let Some(ret) = &method.ret {
        resolve_type_expr(resolver, interner, ret, errors);
    }
    // The `⇥ E` channel is a type position: resolve it so a namespace named
    // only there is a recorded use of its import.
    if let Some(err) = &method.err {
        resolve_failure_type(resolver, interner, err, errors);
    }
    if let Some(body) = &method.body {
        resolve_block(resolver, interner, body, errors);
    }
    resolver.exit_scope();
}

/// Resolve an interface (`pactum`) declaration's generic parameters and method signatures.
fn resolve_interface_decl(
    resolver: &mut Resolver,
    interner: &Interner,
    decl: &radix_syntax::InterfaceDecl,
    errors: &mut Vec<SemanticError>,
) {
    resolver.enter_scope(ScopeKind::Module);
    for param in &decl.type_params {
        define_generic_param(resolver, param, errors);
    }
    resolve_generic_bounds(resolver, interner, &decl.type_params, errors);
    resolve_generic_type_defaults(resolver, interner, &decl.type_params, errors);
    for method in &decl.methods {
        resolve_interface_method(resolver, interner, method, errors);
    }
    resolver.exit_scope();
}

/// Resolve one interface method signature inside a fresh function scope.
fn resolve_interface_method(
    resolver: &mut Resolver,
    interner: &Interner,
    method: &radix_syntax::InterfaceMethod,
    errors: &mut Vec<SemanticError>,
) {
    resolver.enter_scope(ScopeKind::Function);
    for param in &method.params {
        resolve_type_expr(resolver, interner, &param.ty, errors);
        if interner.resolve(param.name.name) != "?" {
            let mutable = param.mode == radix_syntax::AstParamMode::Mut
                || param.ty.mode == Some(radix_syntax::TypeMode::Mut);
            define_symbol(
                resolver,
                param.name.name,
                param.name.span,
                SymbolKind::Param,
                mutable,
                errors,
            );
            record_iuncta_labels_for_name(resolver, interner, param.name.name, &param.ty);
        }
    }
    if let Some(ret) = &method.ret {
        resolve_type_expr(resolver, interner, ret, errors);
    }
    // The `⇥ E` channel is a type position: resolve it so a namespace named
    // only there is a recorded use of its import.
    if let Some(err) = &method.err {
        resolve_failure_type(resolver, interner, err, errors);
    }
    resolver.exit_scope();
}

/// Resolve a type-alias declaration's generic parameters and right-hand type expression.
fn resolve_type_alias_decl(
    resolver: &mut Resolver,
    interner: &Interner,
    decl: &radix_syntax::TypeAliasDecl,
    errors: &mut Vec<SemanticError>,
) {
    resolver.enter_scope(ScopeKind::Module);
    for param in &decl.type_params {
        define_generic_param(resolver, param, errors);
    }
    resolve_generic_type_defaults(resolver, interner, &decl.type_params, errors);
    resolve_type_expr(resolver, interner, &decl.ty, errors);
    resolver.exit_scope();
}

/// Resolve a tagged-union (`discretio`) declaration's generic parameters and variant fields.
fn resolve_union_decl(
    resolver: &mut Resolver,
    interner: &Interner,
    decl: &radix_syntax::UnionDecl,
    errors: &mut Vec<SemanticError>,
) {
    resolver.enter_scope(ScopeKind::Module);
    for param in &decl.type_params {
        define_generic_param(resolver, param, errors);
    }
    resolve_generic_type_defaults(resolver, interner, &decl.type_params, errors);
    for variant in &decl.variants {
        for field in &variant.fields {
            resolve_type_expr(resolver, interner, &field.ty, errors);
        }
    }
    resolver.exit_scope();
}

/// Resolve an expression statement, rejecting bare `siste`/`stop` outside carried reductions.
fn resolve_expr_stmt(
    resolver: &mut Resolver,
    interner: &Interner,
    expr: &radix_syntax::ExprStmt,
    errors: &mut Vec<SemanticError>,
) {
    // Outside a carried reduction body, a bare statement matching the
    // locale's `siste`/`stop` spelling is refused by name when it does
    // not resolve to a live binding or variant; an in-scope variable
    // named `stop` stays an ordinary identifier.
    if let ExprKind::Ident(ident) = &expr.expr.kind
        && resolver.is_siste_word(ident.name)
        && resolver.lookup(ident.name).is_none()
        && matches!(
            resolver.lookup_variant_bare(ident.name),
            BareVariantLookup::None
        )
    {
        errors.push(SemanticError::from_id(
            radix_diagnostics::DiagnosticId::ReductionStopOutsideCarried,
            SemanticErrorKind::TypeMismatch,
            ident.span,
        ));
    } else {
        resolve_expr(resolver, interner, &expr.expr, errors);
    }
}

/// Resolve an `elige` switch statement, its cases, optional default, and optional handler.
fn resolve_elige_stmt(
    resolver: &mut Resolver,
    interner: &Interner,
    stmt: &radix_syntax::SwitchStmt,
    errors: &mut Vec<SemanticError>,
) {
    resolve_expr(resolver, interner, &stmt.expr, errors);
    let subject_members = subject_member_set(resolver, &stmt.expr);
    for case in &stmt.cases {
        for value in &case.values {
            resolve_elige_case_value(
                resolver,
                interner,
                value,
                subject_members.as_deref(),
                errors,
            );
        }
        resolve_if_body(resolver, interner, &case.body, errors);
    }
    if let Some(default) = &stmt.default {
        resolve_if_body(resolver, interner, &default.body, errors);
    }
    if let Some(catch) = &stmt.catch {
        resolve_catch_binding(resolver, interner, catch, errors);
    }
}

/// Resolve a `fac` block and its handler.
fn resolve_fac_stmt(
    resolver: &mut Resolver,
    interner: &Interner,
    stmt: &radix_syntax::DoStmt,
    errors: &mut Vec<SemanticError>,
) {
    resolver.enter_scope(fac_scope_kind(stmt));
    resolve_block(resolver, interner, &stmt.body, errors);
    resolver.exit_scope();
    // The handler does not inherit body-local
    // bindings or this body's break/continue context.
    if let Some(catch) = &stmt.catch {
        resolve_catch_binding(resolver, interner, catch, errors);
    }
}

/// Check `redde` placement inside a function and resolve its optional return value.
fn resolve_redde_stmt(
    resolver: &mut Resolver,
    interner: &Interner,
    stmt: &radix_syntax::ReturnStmt,
    stmt_span: radix_lexer::Span,
    errors: &mut Vec<SemanticError>,
) {
    if !resolver.in_function() {
        errors.push(
            SemanticError::from_id(
                radix_diagnostics::DiagnosticId::ReturnOutsideFunction,
                SemanticErrorKind::ReturnOutsideFunction,
                stmt.value.as_ref().map_or(stmt_span, |value| value.span),
            )
            .with_arg("keyword", "redde")
            .with_arg("context", "function"),
        );
    }
    if let Some(value) = &stmt.value {
        resolve_expr(resolver, interner, value, errors);
    }
}

/// Check targeted control coordinates resolve in lexical scope.
///
/// Unknown names emit `TargetedControlUnknownCoordinate` (`E2033`) directly so
/// downstream passes never double-report an undefined identifier; names that do
/// resolve are forwarded to typecheck for target-group (`E2034`), boundary
/// (`E2035`), thread-break (`E0847`), and non-coordinate (`E2033`) validation.
fn resolve_targeted_control_coords(
    resolver: &Resolver,
    target: &[radix_syntax::Ident],
    errors: &mut Vec<SemanticError>,
) {
    for coord in target {
        if resolver.lookup(coord.name).is_none() {
            errors.push(
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::TargetedControlUnknownCoordinate,
                    SemanticErrorKind::TypeMismatch,
                    coord.span,
                )
                .with_arg("issue", "targeted_control_unknown_coordinate"),
            );
        }
    }
}

/// Check `rumpe` placement inside a breakable block or loop, or validate targeted coordinates.
fn resolve_rumpe_stmt(
    resolver: &Resolver,
    stmt: &radix_syntax::BreakStmt,
    errors: &mut Vec<SemanticError>,
) {
    if let Some(target) = &stmt.target {
        resolve_targeted_control_coords(resolver, target, errors);
        return;
    }
    if !resolver.in_breakable() {
        errors.push(
            SemanticError::from_id(
                radix_diagnostics::DiagnosticId::BreakOutsideBreakable,
                SemanticErrorKind::BreakOutsideBreakable,
                stmt.span,
            )
            .with_arg("keyword", "rumpe")
            .with_arg("context", "breakable block"),
        );
    }
}

/// Check `perge` placement inside a loop, or validate targeted coordinates.
fn resolve_perge_stmt(
    resolver: &Resolver,
    stmt: &radix_syntax::ContinueStmt,
    errors: &mut Vec<SemanticError>,
) {
    if let Some(target) = &stmt.target {
        resolve_targeted_control_coords(resolver, target, errors);
        return;
    }
    if !resolver.in_loop() {
        errors.push(
            SemanticError::from_id(
                radix_diagnostics::DiagnosticId::ContinueOutsideLoop,
                SemanticErrorKind::ContinueOutsideLoop,
                stmt.span,
            )
            .with_arg("keyword", "perge")
            .with_arg("context", "loop"),
        );
    }
}

/// Resolve an `incipit` entry block inside a function scope.
fn resolve_incipit_stmt(
    resolver: &mut Resolver,
    interner: &Interner,
    stmt: &radix_syntax::EntryStmt,
    errors: &mut Vec<SemanticError>,
) {
    resolver.enter_scope(ScopeKind::Function);
    if let Some(args) = &stmt.args {
        define_symbol(
            resolver,
            args.name,
            args.span,
            SymbolKind::Param,
            false,
            errors,
        );
    }
    if let Some(exitus) = &stmt.exitus {
        resolve_expr(resolver, interner, exitus, errors);
    }
    resolve_if_body(resolver, interner, &stmt.body, errors);
    resolver.exit_scope();
}

/// Resolve an `ex` destructuring statement's source and introduced locals.
fn resolve_ex_stmt(
    resolver: &mut Resolver,
    interner: &Interner,
    stmt: &radix_syntax::ExtractStmt,
    errors: &mut Vec<SemanticError>,
) {
    resolve_expr(resolver, interner, &stmt.source, errors);
    let mutable = stmt.mutability == radix_syntax::AstMutability::Mutable;
    for field in &stmt.fields {
        let binding = field.alias.as_ref().unwrap_or(&field.name);
        define_symbol(
            resolver,
            binding.name,
            binding.span,
            SymbolKind::Local,
            mutable,
            errors,
        );
    }
    if let Some(rest) = &stmt.is_rest {
        define_symbol(
            resolver,
            rest.name,
            rest.span,
            SymbolKind::Local,
            mutable,
            errors,
        );
    }
}

/// Resolve each selective import member against the imported file interface.
///
/// A selective import binds no namespace: the driver installs the target
/// interface under the import path, and each member's complete function or
/// const value type lands on the caller-owned immutable local `DefId`
/// collected for the binding. The exported spelling resolves through the
/// interface's locale/canonical projection; the local alias is caller text
/// and is never translated. Imported type members are recorded separately from
/// value symbol types. With no installed interface, every collected member
/// receives `ignotum`; no export-existence check is possible in that case.
/// Target-qualified imports are skipped here, and missing collected bindings
/// are left for collection diagnostics. Function availability gates are copied
/// to the local binding alongside the signature, not enforced here. An installed but empty
/// interface is different from an absent one: its missing members are diagnosed. Member
/// lookup tries function, const, then type payloads; the local symbol's collected kind is
/// unchanged, so the separate selective-type route is needed for type-position lookup.
pub(super) fn resolve_selective_imports(
    program: &Program,
    resolver: &mut Resolver,
    interner: &Interner,
    types: &mut TypeTable,
    errors: &mut Vec<SemanticError>,
) {
    for stmt in &program.statements {
        let StmtKind::Import(decl) = &stmt.kind else {
            continue;
        };
        if decl.target.is_some() {
            continue;
        }
        let radix_syntax::ImportKind::Selective { members } = &decl.kind else {
            continue;
        };
        if !resolver.namespace_has_file_interface(decl.path) {
            bind_unverified_selective_members(decl.path, members, resolver, types);
            continue;
        }
        for member in members {
            resolve_selective_import_member(decl.path, member, resolver, interner, types, errors);
        }
    }
}

/// Bind `ignotum` on every collected member of a selective import with no installed interface.
fn bind_unverified_selective_members(
    path: radix_lexer::Symbol,
    members: &[radix_syntax::ImportValueBinding],
    resolver: &mut Resolver,
    types: &mut TypeTable,
) {
    // No installed interface for the path: the member cannot be
    // verified (same leniency as a namespace import of an unresolved
    // library). Bind `ignotum` so use sites stay checkable instead of
    // poisoning every later expression with unknown_identifier.
    let ignotum = types.primitive(Primitive::Unknown);
    for member in members {
        let binding = member.alias.as_ref().unwrap_or(&member.name);
        let Some(def_id) = resolver.lookup(binding.name) else {
            continue;
        };
        resolver.bind_selective_function_import(def_id, path, member.name.name);
        if let Some(symbol) = resolver.get_symbol_mut(def_id) {
            symbol.ty = Some(ignotum);
        }
    }
}

/// Bind one member of a selective import against an installed file interface.
fn resolve_selective_import_member(
    path: radix_lexer::Symbol,
    member: &radix_syntax::ImportValueBinding,
    resolver: &mut Resolver,
    interner: &Interner,
    types: &mut TypeTable,
    errors: &mut Vec<SemanticError>,
) {
    let binding = member.alias.as_ref().unwrap_or(&member.name);
    let Some(def_id) = resolver.lookup(binding.name) else {
        return;
    };
    let exported = member.name.name;
    let resolved = if let Some(sig) = resolver.namespace_file_function(path, exported) {
        bind_selective_function_import(path, exported, def_id, sig.clone(), resolver, types);
        true
    } else if let Some(ty) = resolver.namespace_file_const(path, exported) {
        resolver.bind_selective_constant_import(def_id, path, exported);
        if let Some(symbol) = resolver.get_symbol_mut(def_id) {
            symbol.ty = Some(ty);
        }
        true
    } else if resolver.namespace_file_type(path, exported).is_some() {
        resolver.bind_selective_type_import(def_id, path, exported);
        true
    } else {
        errors.push(
            SemanticError::from_id(
                radix_diagnostics::DiagnosticId::SelectiveImportMissingMember,
                SemanticErrorKind::ImportAbsent,
                member.span,
            )
            .with_arg("member", interner.resolve(exported))
            .with_arg("path", interner.resolve(path)),
        );
        false
    };
    if resolved && let Some(dep) = resolver.imported_export_deprecation(path, exported) {
        errors.push(crate::locale::deprecated_spelling_semantic_error(
            resolver.edition(),
            crate::locale::DeprecatedSpellingKind::LibraryMember,
            &dep.alias,
            &dep.replacement,
            dep.retired,
            member.name.span,
        ));
    }
    if resolved && let Some(dep) = resolver.imported_api_deprecation(path, exported).cloned() {
        resolver.bind_selective_api_deprecation(def_id, dep);
    }
}

/// Install a selectively imported function's type, availability gates, and template/AIR flags.
fn bind_selective_function_import(
    path: radix_lexer::Symbol,
    exported: radix_lexer::Symbol,
    def_id: DefId,
    sig: crate::FuncSig,
    resolver: &mut Resolver,
    types: &mut TypeTable,
) {
    resolver.bind_selective_function_import(def_id, path, exported);
    resolver.bind_selective_source_helper(def_id, path, exported);
    let ty = types.function(sig);
    let gates = resolver
        .namespace_file_unavailable(path, exported)
        .map(<[_]>::to_vec);
    if let Some(symbol) = resolver.get_symbol_mut(def_id) {
        symbol.ty = Some(ty);
    }
    if let Some(gates) = gates {
        resolver.bind_unavailable_import(def_id, gates);
    }
    if resolver.namespace_file_is_field_walk_template(path, exported) {
        resolver.bind_selective_field_walk_template(def_id, path, exported);
    }
    if resolver.namespace_file_is_air(path, exported) {
        resolver.bind_selective_air_callable(def_id, path, exported);
    }
    if let Some(role) = resolver.namespace_file_shader_contract_role_canonical(path, exported) {
        resolver.bind_selective_shader_contract_role(def_id, role.to_owned());
    }
}

/// Resolve a statement sequence in a fresh block, restoring the enclosing scope.
///
/// Statements share this block's sequentially introduced bindings. Exiting removes
/// lexical visibility, not the resolver's allocated scope or symbol records.
pub(super) fn resolve_block(
    resolver: &mut Resolver,
    interner: &Interner,
    block: &BlockStmt,
    errors: &mut Vec<SemanticError>,
) {
    resolver.enter_scope(ScopeKind::Block);
    for stmt in &block.statements {
        resolve_stmt(resolver, interner, stmt, errors);
    }
    resolver.exit_scope();
}

/// A fac body is breakable, but continue targets an enclosing loop.
pub(super) fn fac_scope_kind(_stmt: &radix_syntax::DoStmt) -> ScopeKind {
    ScopeKind::Breakable
}

/// Resolve one `cape` clause with an immutable error local in a fresh enclosing block.
///
/// The handler body gets a second block through `resolve_block`. Neither frame adds a
/// function, loop, or breakable context: enclosing control targets remain available, but
/// the protected body's locals and any context owned by that body have already exited.
pub(super) fn resolve_catch_binding(
    resolver: &mut Resolver,
    interner: &Interner,
    catch: &CatchClause,
    errors: &mut Vec<SemanticError>,
) {
    resolver.enter_scope(ScopeKind::Block);
    define_symbol(
        resolver,
        catch.binding.name,
        catch.binding.span,
        SymbolKind::Local,
        false,
        errors,
    );
    resolve_block(resolver, interner, &catch.body, errors);
    resolver.exit_scope();
}

/// Give both braced and single-statement branch bodies a private lexical scope.
///
/// This matches the block introduced for an `ergo` body during HIR lowering, so
/// shadowing and duplicate checks do not depend on the authored body form.
pub(super) fn resolve_if_body(
    resolver: &mut Resolver,
    interner: &Interner,
    body: &IfBody,
    errors: &mut Vec<SemanticError>,
) {
    match body {
        IfBody::Block(block) => resolve_block(resolver, interner, block, errors),
        // `ergo` bodies lower to a one-arm block (`lower_ergo_body`), so resolve
        // them in a nested block scope too: bindings must not leak into the
        // enclosing scope and local shadowing must match lowering.
        IfBody::Then(stmt) => {
            resolver.enter_scope(ScopeKind::Block);
            resolve_stmt(resolver, interner, stmt, errors);
            resolver.exit_scope();
        }
    }
}

/// Resolve a condition outside its branch scopes, then each branch and handler.
///
/// Block bodies and handlers isolate their locals; a handler owns its error
/// binding. A bare else statement follows `resolve_secus_clause`'s scope choice.
fn resolve_si_stmt(
    resolver: &mut Resolver,
    interner: &Interner,
    stmt: &IfStmt,
    errors: &mut Vec<SemanticError>,
) {
    resolve_expr(resolver, interner, &stmt.cond, errors);
    resolve_if_body(resolver, interner, &stmt.then, errors);
    if let Some(catch) = &stmt.catch {
        resolve_catch_binding(resolver, interner, catch, errors);
    }
    if let Some(else_) = &stmt.else_ {
        resolve_secus_clause(resolver, interner, else_, errors);
    }
}

/// Resolve a test group under a module scope, recursively including nested groups.
///
/// Each setup and test body is resolved as its own block, not as a function. Setup
/// bindings therefore do not become lexical declarations in the test-case blocks.
fn resolve_probandum(
    resolver: &mut Resolver,
    interner: &Interner,
    test: &DescribeDecl,
    errors: &mut Vec<SemanticError>,
) {
    resolver.enter_scope(ScopeKind::Module);
    for setup in &test.body.setup {
        resolve_block(resolver, interner, &setup.body, errors);
    }
    for case in &test.body.tests {
        resolve_block(resolver, interner, &case.body, errors);
    }
    for nested in &test.body.nested {
        resolve_probandum(resolver, interner, nested, errors);
    }
    resolver.exit_scope();
}

/// Resolve one clause's iteration sources, admitting bare enum names outside `ab` clauses.
fn resolve_clause_sources(
    resolver: &mut Resolver,
    interner: &Interner,
    clause: &radix_syntax::ForClause,
    errors: &mut Vec<SemanticError>,
) {
    let enum_source = !matches!(clause.mode, radix_syntax::ForMode::Range);
    for source in &clause.sources {
        if enum_source && is_enum_iteration_source(resolver, source) {
            continue;
        }
        if matches!(clause.mode, radix_syntax::ForMode::From)
            && let ExprKind::Ident(ident) = &source.kind
            && resolver
                .lookup(ident.name)
                .and_then(|id| resolver.bare_space_def_id(id))
                .is_some()
        {
            continue;
        }
        resolve_expr(resolver, interner, source, errors);
    }
}

/// Define read-only coordinate locals introduced by an unlabeled `apud` clause.
fn define_apud_coordinates(
    resolver: &mut Resolver,
    coordinates: Option<&Vec<radix_syntax::Ident>>,
    errors: &mut Vec<SemanticError>,
) {
    let Some(coordinates) = coordinates else {
        return;
    };
    for ident in coordinates {
        define_apud_symbol(resolver, ident.name, ident.span, errors);
    }
}

/// Define read-only coordinate and label locals introduced by a labeled-capable
/// `apud` clause on a data traversal head (`itera` or `mapa`).
pub(super) fn define_labeled_apud_coordinates(
    resolver: &mut Resolver,
    interner: &Interner,
    coordinates: &[radix_syntax::CoordinateBinding],
    errors: &mut Vec<SemanticError>,
) {
    let mut seen: Vec<radix_lexer::Symbol> = Vec::with_capacity(coordinates.len() * 2);
    for coord in coordinates {
        if let Some(label) = &coord.label {
            if seen.contains(&label.name) {
                errors.push(
                    SemanticError::from_id(
                        radix_diagnostics::DiagnosticId::LabeledApudBindingCollision,
                        SemanticErrorKind::DefinitionDuplicate,
                        label.span,
                    )
                    .with_arg("name", interner.resolve(label.name).to_owned()),
                );
            } else {
                seen.push(label.name);
                define_apud_symbol(resolver, label.name, label.span, errors);
            }
        }
        if coord.label.is_some() && seen.contains(&coord.binding.name) {
            errors.push(
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::LabeledApudBindingCollision,
                    SemanticErrorKind::DefinitionDuplicate,
                    coord.binding.span,
                )
                .with_arg("name", interner.resolve(coord.binding.name).to_owned()),
            );
        } else {
            seen.push(coord.binding.name);
            define_apud_symbol(resolver, coord.binding.name, coord.binding.span, errors);
        }
    }
}

/// Resolve one clause per lexical loop scope, so inner sources see outer binders.
pub(super) fn resolve_carried_reducta_clauses(
    resolver: &mut Resolver,
    interner: &Interner,
    expr: &radix_syntax::CarriedReduceExpr,
    index: usize,
    errors: &mut Vec<SemanticError>,
) {
    let Some(clause) = expr.clauses.get(index) else {
        resolver.enter_scope(ScopeKind::CarriedReduce);
        // The carry binding is always read-only, independent of binder mutability.
        define_symbol(
            resolver,
            expr.carry.name,
            expr.carry.span,
            SymbolKind::Local,
            false,
            errors,
        );
        for filter in &expr.filters {
            resolve_expr(resolver, interner, filter, errors);
        }
        resolve_block(resolver, interner, &expr.body, errors);
        resolver.exit_scope();
        return;
    };
    resolve_clause_sources(resolver, interner, clause, errors);
    resolver.enter_scope(ScopeKind::Block);
    define_apud_coordinates(resolver, expr.apud.get(index), errors);
    if let Some(bindings) = expr.bindings.get(index) {
        let mutable = expr.mutability == radix_syntax::AstMutability::Mutable;
        for binding in bindings {
            define_binding_pattern(resolver, binding, mutable, errors);
        }
    }
    resolve_carried_reducta_clauses(resolver, interner, expr, index + 1, errors);
    resolver.exit_scope();
}

/// Resolve one `itera` clause group's optional conversion tails and binding patterns.
fn resolve_itera_binding_group(
    resolver: &mut Resolver,
    interner: &Interner,
    stmt: &radix_syntax::ForStmt,
    group_index: usize,
    bindings: &[BindingPattern],
    errors: &mut Vec<SemanticError>,
) {
    let mutable = stmt.mutability == radix_syntax::AstMutability::Mutable;
    for (position, binding) in bindings.iter().enumerate() {
        // A head-binder conversion tail resolves before its binder is
        // defined, so a `⊥` default sees earlier binders but not the
        // binder's own name.
        if let Some(tail) = stmt
            .conversions
            .get(group_index)
            .and_then(|tails| tails.get(position))
            .and_then(Option::as_ref)
        {
            resolve_conversio_tail(resolver, interner, tail, errors);
        }
        define_binding_pattern(resolver, binding, mutable, errors);
    }
}

/// Resolve nested `itera` clauses in sequential loop scopes before filters and body.
fn resolve_itera_clauses(
    resolver: &mut Resolver,
    interner: &Interner,
    stmt: &radix_syntax::ForStmt,
    index: usize,
    errors: &mut Vec<SemanticError>,
) {
    let Some(clause) = stmt.clauses.get(index) else {
        if let Some(guard) = &stmt.guard {
            resolve_expr(resolver, interner, &guard.cond, errors);
        }
        if let Some(filter) = &stmt.filter {
            resolve_expr(resolver, interner, filter, errors);
        }
        resolve_if_body(resolver, interner, &stmt.body, errors);
        return;
    };
    resolve_clause_sources(resolver, interner, clause, errors);
    resolver.enter_scope(ScopeKind::Loop);
    if let Some(coords) = stmt.apud.get(index) {
        define_labeled_apud_coordinates(resolver, interner, coords, errors);
    }
    if let Some(bindings) = stmt.bindings.get(index) {
        resolve_itera_binding_group(resolver, interner, stmt, index, bindings, errors);
    }
    if index + 1 < stmt.clauses.len() {
        resolve_itera_clauses(resolver, interner, stmt, index + 1, errors);
    } else {
        for (group_index, bindings) in stmt.bindings.iter().enumerate().skip(index + 1) {
            resolve_itera_binding_group(resolver, interner, stmt, group_index, bindings, errors);
        }
        if let Some(guard) = &stmt.guard {
            resolve_expr(resolver, interner, &guard.cond, errors);
        }
        if let Some(filter) = &stmt.filter {
            resolve_expr(resolver, interner, filter, errors);
        }
        resolve_if_body(resolver, interner, &stmt.body, errors);
    }
    resolver.exit_scope();
}

/// Resolve a head-binder conversion tail's target and recovery. The tail has
/// no operand of its own: the hidden loop binder is supplied at lowering.
pub(super) fn resolve_conversio_tail(
    resolver: &mut Resolver,
    interner: &Interner,
    tail: &radix_syntax::ConversionTail,
    errors: &mut Vec<SemanticError>,
) {
    let ConversionTarget::Explicit(ty) = &tail.target;
    resolve_conversion_target_type(resolver, interner, ty, errors);
    if let Some(recovery) = &tail.recovery {
        resolve_expr(resolver, interner, recovery, errors);
    }
}

/// Dispatch an else clause while preserving the scope of its actual AST form.
///
/// Blocks create a scope and chained conditions use `resolve_si_stmt`. A bare
/// statement is resolved directly in the current scope; no extra block is added
/// here. Any attached handler is resolved afterwards in an independent scope.
fn resolve_secus_clause(
    resolver: &mut Resolver,
    interner: &Interner,
    clause: &radix_syntax::ElseClause,
    errors: &mut Vec<SemanticError>,
) {
    match clause {
        radix_syntax::ElseClause::ElseIf { stmt, .. } => {
            resolve_si_stmt(resolver, interner, stmt, errors);
        }
        radix_syntax::ElseClause::Block { body, catch, .. } => {
            resolve_block(resolver, interner, body, errors);
            if let Some(catch) = catch {
                resolve_catch_binding(resolver, interner, catch, errors);
            }
        }
        radix_syntax::ElseClause::Stmt { stmt, catch, .. } => {
            resolve_stmt(resolver, interner, stmt, errors);
            if let Some(catch) = catch {
                resolve_catch_binding(resolver, interner, catch, errors);
            }
        }
    }
}

/// Resolve one `elige` `casu` value expression.
///
/// The casu value is an expression position, but HIR lowering treats it as a
/// variant pattern. A member chain with leading path segments must therefore
/// resolve the leading path as a real qualifier before the penultimate
/// segment can name a local enum/union — `casu missing.A.X { }` must never
/// silently bind the local `A.X` through the bare-name fallback. A prefix
/// that is not a real qualifier fails closed as an unknown variant;
/// two-segment paths (`casu A.X { }`) keep the existing member-resolution
/// behavior, and every other value resolves as an ordinary expression.
///
/// When the subject's annotation names a closed set, a bare name that
/// resolves to nothing is a misspelled member: it reports the set's members
/// and the nearest spelling instead of the generic unknown-identifier error.
fn resolve_elige_case_value(
    resolver: &mut Resolver,
    interner: &Interner,
    value: &Expr,
    subject_members: Option<&[String]>,
    errors: &mut Vec<SemanticError>,
) {
    if let ExprKind::Ident(ident) = &value.kind
        && let Some(members) = subject_members
        && !members.is_empty()
        && resolver.lookup(ident.name).is_none()
        && matches!(
            resolver.lookup_variant_bare(ident.name),
            BareVariantLookup::None
        )
    {
        errors.push(elige_case_not_member_error(interner, ident, members));
        return;
    }
    if let ExprKind::Member(member) = &value.kind {
        let last_span = member.member.span;
        if let Some(segments) = member_segments(member)
            && segments.len() >= 3
        {
            match resolver.qualified_variant_path(&segments) {
                QualifiedVariantPathLookup::Variant(_) => return,
                QualifiedVariantPathLookup::UnknownVariant
                | QualifiedVariantPathLookup::NotQualified => {
                    errors.push(SemanticError::from_id(
                        radix_diagnostics::DiagnosticId::UnknownVariant,
                        SemanticErrorKind::VariableUndefined,
                        last_span,
                    ));
                    return;
                }
            }
        }
    }
    resolve_expr(resolver, interner, value, errors);
}

/// Introduce a local for each binding leaf, including an optional rest name.
///
/// Wildcards create no symbol, object keys use their local aliases when written,
/// and nested arrays recurse. All introduced names inherit the declaration's
/// mutability; duplicate names are reported by `define_symbol`.
pub(super) fn define_binding_pattern(
    resolver: &mut Resolver,
    pattern: &BindingPattern,
    mutable: bool,
    errors: &mut Vec<SemanticError>,
) {
    match pattern {
        BindingPattern::Ident(ident) => {
            define_symbol(
                resolver,
                ident.name,
                ident.span,
                SymbolKind::Local,
                mutable,
                errors,
            );
        }
        BindingPattern::Wildcard(_) | BindingPattern::NameHole(_) => {}
        BindingPattern::Array {
            elements,
            is_rest: rest,
            ..
        } => {
            for element in elements {
                define_binding_pattern(resolver, element, mutable, errors);
            }
            if let Some(rest) = rest {
                define_symbol(
                    resolver,
                    rest.name,
                    rest.span,
                    SymbolKind::Local,
                    mutable,
                    errors,
                );
            }
        }
        BindingPattern::Object {
            fields,
            is_rest: rest,
            ..
        } => {
            for field in fields {
                let binding = field.alias.as_ref().unwrap_or(&field.name);
                define_symbol(
                    resolver,
                    binding.name,
                    binding.span,
                    SymbolKind::Local,
                    mutable,
                    errors,
                );
            }
            if let Some(rest) = rest {
                define_symbol(
                    resolver,
                    rest.name,
                    rest.span,
                    SymbolKind::Local,
                    mutable,
                    errors,
                );
            }
        }
    }
}

/// Attach tuple labels and closed-set hints to an already visible binding.
///
/// An absent binding is ignored for recovery. The side tables are keyed by the
/// resolved definition, not by spelling, so a later shadow does not inherit them.
pub(super) fn record_iuncta_labels_for_name(
    resolver: &mut Resolver,
    interner: &Interner,
    name: radix_lexer::Symbol,
    ty: &TypeExpr,
) {
    if let Some(def_id) = resolver.lookup(name) {
        crate::tuple_labels::record_from_type_expr(resolver, interner, def_id, ty);
        record_subject_member_set(resolver, interner, def_id, ty);
    }
}

/// Record the closed-set members a binding's annotation names, keyed by the
/// binding identity, so a later `discerne` subject lookup can spell the set
/// even when no arm names a member correctly.
fn record_subject_member_set(
    resolver: &mut Resolver,
    interner: &Interner,
    def_id: DefId,
    ty: &TypeExpr,
) {
    let members = match &ty.kind {
        TypeExprKind::Union(members) => union_annotation_member_names(interner, members),
        TypeExprKind::Named(name, params) if params.is_empty() => resolver
            .lookup_type(name.name)
            .and_then(|parent| parent_variant_names(resolver, interner, parent)),
        _ => None,
    };
    if let Some(members) = members {
        resolver.record_subject_member_set(def_id, members);
    }
}

/// Retain nameable source spellings from an explicit union annotation.
///
/// Named members contribute their head spelling, qualified members their terminal
/// spelling; other shapes are omitted. `None` means no spelling could be retained.
/// A partially nameable union still returns its partial list, without merging in the
/// arm-derived fallback. These hints do not expand aliases or construct a union type.
fn union_annotation_member_names(interner: &Interner, members: &[TypeExpr]) -> Option<Vec<String>> {
    let names: Vec<String> = members
        .iter()
        .filter_map(|member| match &member.kind {
            TypeExprKind::Named(ident, _) => Some(interner.resolve(ident.name).to_owned()),
            TypeExprKind::Qualified(path, _) => path
                .last()
                .map(|ident| interner.resolve(ident.name).to_owned()),
            _ => None,
        })
        .collect();
    (!names.is_empty()).then_some(names)
}

/// Variant spellings of one enum/discretio parent in ascending definition-ID order.
///
/// Collection allocates local variants in declaration order. `None` means a non-enum
/// parent or no registered variant children, not a verified empty semantic member set.
/// Children without symbol metadata are omitted from the returned spelling list.
pub(super) fn parent_variant_names(
    resolver: &Resolver,
    interner: &Interner,
    parent: DefId,
) -> Option<Vec<String>> {
    if resolver.get_symbol(parent).map(|symbol| symbol.kind) != Some(SymbolKind::Enum) {
        return None;
    }
    let mut variants: Vec<DefId> = resolver
        .variant_parents_all()
        .into_iter()
        .filter(|(_, owner)| *owner == parent)
        .map(|(variant, _)| variant)
        .collect();
    if variants.is_empty() {
        return None;
    }
    variants.sort_by_key(|variant| variant.0);
    Some(
        variants
            .into_iter()
            .filter_map(|variant| resolver.get_symbol(variant))
            .map(|symbol| interner.resolve(symbol.name).to_owned())
            .collect(),
    )
}

/// Member names the subject's own annotation names, when the subject is a
/// binding with a recorded closed-set annotation.
pub(super) fn subject_member_set(resolver: &Resolver, subject: &Expr) -> Option<Vec<String>> {
    let ExprKind::Ident(ident) = &subject.kind else {
        return None;
    };
    let def_id = resolver.lookup(ident.name)?;
    resolver.subject_member_set(def_id).map(<[String]>::to_vec)
}

/// Record annotation hints for a single-name variable declaration.
///
/// Explicit annotations remain authoritative for tuple labels and closed-set
/// subject hints. A whole-type hole (`_`) additionally recovers outer tuple
/// labels from a direct labeled `iuncta<…>` constructor initializer.
/// Destructuring and unannotated declarations contribute no hints.
fn record_iuncta_labels_for_var(
    resolver: &mut Resolver,
    interner: &Interner,
    decl: &radix_syntax::VarDecl,
) {
    let Some(ty) = &decl.ty else {
        return;
    };
    let BindingPattern::Ident(ident) = &decl.binding else {
        return;
    };
    if let Some(def_id) = resolver.lookup(ident.name) {
        crate::tuple_labels::record_from_var_decl(resolver, interner, def_id, decl);
        record_subject_member_set(resolver, interner, def_id, ty);
    }
}

/// Allocate an initially untyped nested symbol and bind it in the current scope.
///
/// Outer shadowing is allowed except for active enclosing `apud` coordinate spellings,
/// which report `ApudCoordinateShadowing` (`E2032`). Same-frame collisions follow
/// `Resolver::define`, including its reader-pack type-spelling replacement exception for
/// locals; a refused insertion appends a structured diagnostic and leaves the previous
/// binding in place. The fresh ID is consumed even if insertion fails. Subsequent
/// name-based hint recording can therefore still find that previous binding during recovery.
/// `ty: None` means this lexical pass has supplied no semantic value type.
#[doc(hidden)]
pub fn define_symbol(
    resolver: &mut Resolver,
    name: radix_lexer::Symbol,
    span: radix_lexer::Span,
    kind: SymbolKind,
    mutable: bool,
    errors: &mut Vec<SemanticError>,
) {
    if resolver.is_enclosing_apud_coordinate(name) {
        errors.push(
            SemanticError::from_id(
                radix_diagnostics::DiagnosticId::ApudCoordinateShadowing,
                SemanticErrorKind::TypeMismatch,
                span,
            )
            .with_arg("issue", "apud_coordinate_shadowing"),
        );
    }
    let def_id = resolver.fresh_def_id();
    let symbol = Symbol {
        def_id,
        name,
        kind,
        ty: None,
        mutable,
        span,
    };

    if resolver.define(symbol).is_err() {
        errors.push(SemanticError::from_id(
            radix_diagnostics::DiagnosticId::DuplicateDefinition,
            SemanticErrorKind::DefinitionDuplicate,
            span,
        ));
    }
}

/// Bind an `apud` coordinate local and mark its spelling active for nested scopes.
pub(super) fn define_apud_symbol(
    resolver: &mut Resolver,
    name: radix_lexer::Symbol,
    span: radix_lexer::Span,
    errors: &mut Vec<SemanticError>,
) {
    if resolver.is_enclosing_apud_coordinate(name) {
        errors.push(
            SemanticError::from_id(
                radix_diagnostics::DiagnosticId::ApudCoordinateShadowing,
                SemanticErrorKind::TypeMismatch,
                span,
            )
            .with_arg("issue", "apud_coordinate_shadowing"),
        );
    }
    let def_id = resolver.fresh_def_id();
    let symbol = Symbol {
        def_id,
        name,
        kind: SymbolKind::Local,
        ty: None,
        mutable: false,
        span,
    };
    if resolver.define(symbol).is_err() {
        errors.push(SemanticError::from_id(
            radix_diagnostics::DiagnosticId::DuplicateDefinition,
            SemanticErrorKind::DefinitionDuplicate,
            span,
        ));
    } else {
        resolver.record_apud_coordinate(name);
    }
}

/// Introduce an immutable type or index parameter with its declared generic sort.
///
/// A parameter starts untyped and follows normal same-frame duplicate checking.
/// This helper uses only its name and kind: it does not check bounds, defaults, or
/// sort compatibility. Callers walk bounds and defaults once every parameter of
/// the row is defined.
pub(super) fn define_generic_param(
    resolver: &mut Resolver,
    param: &radix_syntax::TypeParam,
    errors: &mut Vec<SemanticError>,
) {
    let kind = match (param.kind, param.space_kind) {
        (_, Some(radix_syntax::SpaceParamKind::Space)) => SymbolKind::Space,
        (radix_syntax::GenericParamKind::Type, _) => SymbolKind::TypeParam,
        (radix_syntax::GenericParamKind::Size, _) => SymbolKind::IndexParam,
        (radix_syntax::GenericParamKind::Policy, _) => SymbolKind::PolicyParam,
    };
    define_symbol(
        resolver,
        param.name.name,
        param.name.span,
        kind,
        false,
        errors,
    );
    if param.space_kind == Some(radix_syntax::SpaceParamKind::Point)
        && let Some(def_id) = resolver.lookup_type(param.name.name)
        && resolver
            .get_symbol(def_id)
            .is_some_and(|s| s.kind == SymbolKind::TypeParam && s.span == param.name.span)
    {
        resolver.mark_point_type_param(def_id);
    }
}

/// Resolve the `implet` bounds of a function or method generic row.
///
/// Runs after every parameter of the row is defined, so a bound may name a
/// later parameter (`<T implet R<U>, U>`).
fn resolve_generic_bounds(
    resolver: &mut Resolver,
    interner: &Interner,
    params: &[radix_syntax::TypeParam],
    errors: &mut Vec<SemanticError>,
) {
    for param in params {
        for bound in &param.bounds {
            resolve_contract_ref(resolver, interner, bound, errors);
            if param.kind != radix_syntax::GenericParamKind::Type {
                continue;
            }
            let Some(param_id) = resolver.lookup_type(param.name.name) else {
                continue;
            };
            if !resolver
                .get_symbol(param_id)
                .is_some_and(|s| s.kind == SymbolKind::TypeParam && s.span == param.name.span)
            {
                continue;
            }
            let binding = resolver
                .lookup_type(bound.name.name)
                .or_else(|| resolver.lookup(bound.name.name));
            let Some(binding) = binding else { continue };
            let contract = resolver
                .selective_import_nominal(binding)
                .unwrap_or(binding);
            if resolver
                .get_symbol(contract)
                .is_some_and(|s| s.kind == SymbolKind::Interface)
            {
                resolver.record_projection_bound(param_id, contract);
            }
        }
    }
}

/// Resolve the written type default of each generic parameter in a row.
///
/// Runs after every parameter of the row is defined, so a default may name a
/// later parameter. Size and policy defaults carry no type expression to check.
fn resolve_generic_type_defaults(
    resolver: &mut Resolver,
    interner: &Interner,
    params: &[radix_syntax::TypeParam],
    errors: &mut Vec<SemanticError>,
) {
    for param in params {
        if let Some(radix_syntax::GenericParamDefault::Type(ty)) = &param.default {
            resolve_type_expr(resolver, interner, ty, errors);
        }
    }
}

/// Resolve the written type of every relation-schema column.
///
/// Schema column metadata is built later by `resolve_schema_decls`; this helper
/// only runs the lexical type walk over the written column types.
fn resolve_schema_column_types(
    resolver: &mut Resolver,
    interner: &Interner,
    decl: &radix_syntax::SchemaDecl,
    errors: &mut Vec<SemanticError>,
) {
    for column in &decl.columns {
        resolve_type_expr(resolver, interner, &column.ty, errors);
    }
}

/// Resolve one contract reference: its name and each written type argument.
///
/// This checks type-name availability only, not that the head is an interface
/// or that the supplied arguments satisfy the referenced contract's bounds.
fn resolve_contract_ref(
    resolver: &mut Resolver,
    interner: &Interner,
    contract: &radix_syntax::ContractRefExpr,
    errors: &mut Vec<SemanticError>,
) {
    resolve_type_ident(resolver, interner, &contract.name, errors);
    for arg in &contract.args {
        resolve_type_expr(resolver, interner, arg, errors);
    }
}

/// Resolve a `spatium` declaration's generic parameters, derived expression, axes, constraints, and methods.
fn resolve_space_decl(
    resolver: &mut Resolver,
    interner: &Interner,
    decl: &radix_syntax::SpaceDecl,
    errors: &mut Vec<SemanticError>,
) {
    let space_def_id = resolver.lookup(decl.name.name).filter(|&def_id| {
        resolver
            .get_symbol(def_id)
            .is_some_and(|sym| sym.kind == SymbolKind::Space)
    });
    resolver.enter_scope(ScopeKind::Module);
    for param in &decl.type_params {
        define_generic_param(resolver, param, errors);
    }
    resolve_generic_bounds(resolver, interner, &decl.type_params, errors);
    resolve_generic_type_defaults(resolver, interner, &decl.type_params, errors);

    for param in &decl.value_params {
        resolve_func_param(resolver, interner, param, false, errors);
    }

    let mut seen_axes = handroll::FxHashSet::default();
    let all_axis_defs: Vec<(radix_lexer::Symbol, DefId)> = decl
        .axes
        .iter()
        .enumerate()
        .filter_map(|(_, axis)| {
            let id = space_def_id?;
            let def_id = resolver.space_axis_def_id(id, axis.name.name)?;
            Some((axis.name.name, def_id))
        })
        .collect();
    for (axis_idx, axis) in decl.axes.iter().enumerate() {
        let is_new_axis = seen_axes.insert(axis.name.name);
        if !is_new_axis {
            errors.push(
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::SpaceDuplicateAxis,
                    SemanticErrorKind::DefinitionDuplicate,
                    axis.name.span,
                )
                .with_arg("name", interner.resolve(axis.name.name)),
            );
        }
        resolve_type_expr(resolver, interner, &axis.ty, errors);
        let later_axes: handroll::FxHashMap<radix_lexer::Symbol, DefId> = all_axis_defs
            .iter()
            .skip(axis_idx)
            .filter(|(name, _)| resolver.lookup(*name).is_none())
            .copied()
            .collect();
        resolve_space_axis_domain(
            resolver,
            interner,
            &axis.ty,
            &axis.domain,
            &later_axes,
            errors,
        );
        if is_new_axis
            && let Some(id) = space_def_id
            && let Some(axis_def_id) = resolver.space_axis_def_id(id, axis.name.name)
        {
            let _ = resolver.bind_name_in_current_scope(
                axis.name.name,
                axis_def_id,
                SymbolKind::SpaceAxis,
            );
        }
    }

    if let Some(derived) = &decl.derived {
        super::type_expr::resolve_space_expr(resolver, interner, derived, errors);
    }

    if let Some(space_def_id) = space_def_id {
        for (axis_def_id, axis_name) in resolver.space_axes_for_def_id(space_def_id) {
            let _ =
                resolver.bind_name_in_current_scope(axis_name, axis_def_id, SymbolKind::SpaceAxis);
        }
        if let Some(methods) = resolver
            .space_metadata(space_def_id)
            .map(|meta| meta.methods.clone())
        {
            for (method_def_id, method_name) in methods {
                let _ = resolver.bind_name_in_current_scope(
                    method_name,
                    method_def_id,
                    SymbolKind::Method,
                );
            }
        }
    }

    for constraint in &decl.constraints {
        resolve_expr(resolver, interner, &constraint.predicate, errors);
    }

    let mut seen_methods = handroll::FxHashSet::default();
    for method in &decl.methods {
        if seen_axes.contains(&method.name.name) || !seen_methods.insert(method.name.name) {
            errors.push(
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::SpaceDuplicateMethod,
                    SemanticErrorKind::DefinitionDuplicate,
                    method.name.span,
                )
                .with_arg("name", interner.resolve(method.name.name)),
            );
        }
        resolve_type_expr(resolver, interner, &method.ret, errors);
        resolve_expr(resolver, interner, &method.body, errors);
    }

    resolver.exit_scope();
}

/// Resolve an axis domain expression, accepting named ordinary spaces for point axes
/// without triggering `name_not_value`, diagnosing absent or non-space names at
/// the authored span when the axis declares a `point<...>` coordinate type, and
/// rejecting self or forward axis references (`#4421`) at their exact spans.
fn resolve_space_axis_domain(
    resolver: &mut Resolver,
    interner: &Interner,
    axis_ty: &TypeExpr,
    domain: &Expr,
    later_axes: &handroll::FxHashMap<radix_lexer::Symbol, DefId>,
    errors: &mut Vec<SemanticError>,
) {
    if let Some(namespace) = space_operand_namespace(resolver, domain) {
        mark_space_operand(resolver, namespace);
        return;
    }
    if matches!(&axis_ty.kind, TypeExprKind::Point(_))
        && let ExprKind::Ident(ident) = &domain.kind
    {
        match resolver.lookup(ident.name) {
            None => {
                errors.push(
                    SemanticError::from_id(
                        radix_diagnostics::DiagnosticId::SpaceUnknown,
                        SemanticErrorKind::TypeUndefined,
                        ident.span,
                    )
                    .with_arg("name", interner.resolve(ident.name)),
                );
                return;
            }
            Some(def_id) => {
                if let Some(sym) = resolver.get_symbol(def_id)
                    && matches!(
                        sym.kind,
                        SymbolKind::Struct
                            | SymbolKind::Enum
                            | SymbolKind::Interface
                            | SymbolKind::TypeAlias
                            | SymbolKind::Schema
                    )
                {
                    errors.push(
                        SemanticError::from_id(
                            radix_diagnostics::DiagnosticId::SpaceNameNotSpace,
                            SemanticErrorKind::TypeMismatch,
                            ident.span,
                        )
                        .with_arg("name", interner.resolve(ident.name)),
                    );
                    return;
                }
            }
        }
    }
    if !later_axes.is_empty() {
        let mut finder = ForwardAxisRefFinder {
            later_axes,
            found: Vec::new(),
        };
        radix_syntax::Visitor::visit_expr(&mut finder, domain);
        if !finder.found.is_empty() {
            for (name, span) in finder.found {
                errors.push(
                    SemanticError::from_id(
                        radix_diagnostics::DiagnosticId::SpaceDerivedCycle,
                        SemanticErrorKind::CircularDependency,
                        span,
                    )
                    .with_arg("name", interner.resolve(name)),
                );
            }
            // Temporarily bind unresolved self/later axes so `resolve_expr` does not
            // emit redundant undefined-variable diagnostics alongside `E1999`.
            resolver.enter_scope(ScopeKind::Module);
            for (&name, &def_id) in later_axes {
                let _ = resolver.bind_name_in_current_scope(name, def_id, SymbolKind::SpaceAxis);
            }
            resolve_expr(resolver, interner, domain, errors);
            resolver.exit_scope();
            return;
        }
    }
    resolve_expr(resolver, interner, domain, errors);
}

struct ForwardAxisRefFinder<'a> {
    later_axes: &'a handroll::FxHashMap<radix_lexer::Symbol, DefId>,
    found: Vec<(radix_lexer::Symbol, radix_lexer::Span)>,
}

impl radix_syntax::Visitor for ForwardAxisRefFinder<'_> {
    fn visit_expr(&mut self, expr: &Expr) {
        if let ExprKind::Ident(ident) = &expr.kind
            && self.later_axes.contains_key(&ident.name)
        {
            self.found.push((ident.name, ident.span));
            return;
        }
        radix_syntax::walk_expr(self, expr);
    }
}
