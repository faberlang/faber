//! AST name resolution and declaration-type preparation before HIR lowering.
//!
//! After [`super::collect`] reserves top-level definitions, this module checks lexical
//! names and control placement, introduces local scopes, and prepares declaration types.
//! It has two distinct type paths: `type_expr::resolve_type_expr` checks source names and
//! markers without interning a type, while `lower_types::lower_type_expr` interns alias
//! bodies, named generic defaults, and schema columns. Neither path performs expression
//! inference, assignability, pattern compatibility/exhaustiveness, or target admission;
//! those belong to HIR lowering and later analyses.
//!
//! # Module layout
//!
//! - `stmt.rs`: statement, declaration, block, loop, and selective-import resolution.
//! - `pattern.rs`: `discerne` and closed-set pattern resolution plus member hints.
//! - `expr.rs`: value expression, member, variant, and `est` type-test target resolution.
//! - `type_expr.rs`: lexical type-expression and extent/marker checking.
//! - `lower_types.rs`: declaration-type lowering for aliases, generic defaults, and schemas.
//! - `named_types.rs`: builtin and nominal named-type lowering and applied-argument tagging.
//! - `suggestions.rs`: diagnostic-only visible-name suggestions and Unicode edit distance.
//!
//! # Boundary and ordering
//!
//! [`resolve`] borrows the AST and interner without changing them. The caller supplies the
//! matching resolver and type arena, with collected declarations, required builtins, and
//! any imported interfaces already installed and remapped into these arenas. Symbols,
//! node IDs, definition IDs, and type IDs are meaningful only with those companion inputs;
//! the current scope must be global. The AST must retain the parser's structural invariants,
//! including qualified type paths with at least two segments. Collection errors may already
//! exist: recovery diagnoses or skips missing metadata rather than inventing declarations.
//!
//! Generic kind rows and selective import bindings are installed before walking statements.
//! Alias bodies then reach a fixed point, followed by generic defaults and schema columns,
//! so those consumers can use aliases declared anywhere in the module. Nested scope entry
//! and exit are balanced on normal return, but exited scopes and allocated symbols remain
//! in the resolver. Ordinary value uses are checked, not rewritten to definition IDs here.
//! HIR lowering builds its own local environments; AST-local IDs need not become HIR-local IDs.
//!
//! Outputs live in the supplied tables: alias/import symbol types, generic kind/default
//! descriptors, ordered schema metadata, tuple labels, closed-set member names for
//! diagnostics, namespace-use marks, and node-keyed builtin-shadow decisions. Shadow decisions
//! preserve the lexical choice after scope exit; lowering looks up the corresponding binding
//! in its own environment. `Ok(())` means this pass found no errors, not that all source type
//! forms have been lowered or all holes solved. With no installed import interface, selective
//! members retain an `ignotum` value fallback; their existence is not verified.
//!
//! # Failure policy and next phase
//!
//! Diagnostics accumulate as structured [`SemanticError`] values. Mutation is not rolled
//! back on error: invalid aliases may carry `vacuum` recovery types, invalid schema columns
//! carry `Type::Error`, and unresolved cycles can leave alias types absent. These partial
//! tables must not be treated as successful analysis. This pass performs no filesystem,
//! database, or process I/O; even diagnostic suggestions only mutate an in-memory cache.
//!
//! [`crate::analyze_with_cli`] owns the stop policy: errors other than those classified by
//! [`crate::is_use_site_only_error`] stop before [`crate::lower::lower`]. Use-site-only errors
//! can accompany lowering to collect more diagnostics, but remaining errors stop typecheck
//! and later analyses. See `scope.rs` for lookup/control-context rules and `lower/types.rs`
//! for the HIR-side type lowerer.

mod expr;
#[doc(hidden)]
pub mod lower_types;
mod named_types;
mod pattern;
#[doc(hidden)]
pub mod stmt;
mod suggestions;
mod type_expr;

use crate::instant_precision::InstansPrecisionError;
use crate::numeric_width::WidthLowerIssue;
use crate::{CollectionKind, Resolver, SemanticError, SemanticErrorKind, TypeTable};
use radix_lexer::Interner;
use radix_syntax::{Program, StmtKind, TypeParam};

pub use expr::est_target_variant;
pub use lower_types::{
    field_domain_supported, field_element_supported, validate_param_bits_indices,
    validate_param_decimal_indices, validate_param_float_indices, validate_param_int_indices,
};
pub use named_types::{intervallum_step_index, is_integer_intervallum_bound};
#[doc(hidden)]
pub use suggestions::semantic_name_suggestion;

// Diagnostic issue keys are machine-readable identities, not rendered messages. Keep
// phase-specific error kinds and named arguments at the reporting sites below.
const ISSUE_EMPTY_QUALIFIED_TYPE_PATH: &str = "empty_qualified_type_path";
const ISSUE_EMPTY_UNION_TYPE: &str = "empty_union_type";
const ISSUE_EMPTY_INTERSECTION_TYPE: &str = "empty_intersection_type";
const ISSUE_INTERSECTION_PRIMITIVE_OPERAND: &str = "intersection_primitive_operand";
const ISSUE_ATOMIC_ARITY: &str = "atomic_arity";
const ISSUE_ATOMIC_ELEMENT: &str = "atomic_element";
const ISSUE_ATOMIC_INCOMPLETE: &str = "atomic_incomplete";
const ISSUE_FIGURA_UNKNOWN_INDEX: &str = "figura_unknown_index";
const ISSUE_FIGURA_TYPE_PARAM_IN_INDEX: &str = "figura_type_param_in_index";
const ISSUE_FIGURA_ARITHMETIC_INVALID: &str = "figura_arithmetic_invalid";
const ISSUE_INVALID_PRECISION_MARKER: &str = "invalid_precision_marker";
const ISSUE_INTERVALLUM_ARITY: &str = "intervallum_arity";
const ISSUE_INTERVALLUM_BOUND: &str = "intervallum_bound";
const ISSUE_INTERVALLUM_STEP_MUST_BE_CONSTANT: &str = "intervallum_step_must_be_constant";
const ISSUE_INTERVALLUM_STEP_BOUND_NOT_INTEGER: &str = "intervallum_step_bound_not_integer";
const ISSUE_MATRIX_INCOMPLETE: &str = "matrix_incomplete";
const ISSUE_MATRIX_MISSING_FIGURA: &str = "matrix_missing_figura";
const ISSUE_MATRIX_SHAPE_TWO_DIM: &str = "matrix_shape_two_dim";
const ISSUE_MISSING_TYPE_ALIAS_SYMBOL: &str = "missing_type_alias_symbol";
const ISSUE_MISSING_TYPE_SYMBOL_INFO: &str = "missing_type_symbol_info";
const ISSUE_NAME_NOT_TYPE: &str = "name_not_type";
const ISSUE_PRECISION_MARKER_PARAMS: &str = "precision_marker_params";
const ISSUE_PRECISION_MARKER_SHAPE: &str = "precision_marker_shape";
const ISSUE_PRIMITIVE_PARAMS: &str = "primitive_params";
const ISSUE_ASCII_FORMAT_HINT_NOT_CAPACITY: &str = "ascii_format_hint_not_capacity";
const ISSUE_BOUNDED_CAPACITY_NOT_NATURAL: &str = "bounded_capacity_not_natural";
const ISSUE_CAPACITY_HOLE_REQUIRES_SIZE: &str = "capacity_hole_requires_size";
const ISSUE_QUALIFIED_TYPE_NOT_EXPORTED: &str = "qualified_type_not_exported";
const ISSUE_QUALIFIED_TYPE_MIDDLE_NOT_NAMESPACE: &str = "qualified_type_middle_not_namespace";
const ISSUE_QUALIFIED_TYPE_PREFIX_NOT_NAMESPACE: &str = "qualified_type_prefix_not_namespace";
const ISSUE_FIGURA_NOT_INDEX_PARAM: &str = "figura_not_index_param";
const ISSUE_SCRINIUM_ARITY: &str = "scrinium_arity";
const ISSUE_SERMO_ARITY: &str = "sermo_arity";
const ISSUE_SERMO_MISSING_BUILTIN: &str = "sermo_missing_builtin";
const ISSUE_SCRINIUM_MISSING_BUILTIN: &str = "scrinium_missing_builtin";
const ISSUE_SERIES_PARAMS: &str = "series_params";
const ISSUE_SPARSA_ELEMENT_NON_NUMERIC: &str = "sparsa_element_non_numeric";
const ISSUE_SPARSA_INCOMPLETE: &str = "sparsa_incomplete";
const ISSUE_SPARSA_MISSING_FIGURA: &str = "sparsa_missing_figura";
const ISSUE_TENSOR_INCOMPLETE: &str = "tensor_incomplete";
const ISSUE_TENSOR_MISSING_FIGURA: &str = "tensor_missing_figura";
const ISSUE_TYPE_ALIAS_CYCLE: &str = "type_alias_cycle";
const ISSUE_TYPE_NAME_NOT_TYPE: &str = "type_name_not_type";
const ISSUE_UNION_MEMBERS_DIFFER_ONLY_IN_POLICY: &str = "union_members_differ_only_in_policy";
const ISSUE_UNION_ONLY_NIHIL: &str = "union_only_nihil";
const ISSUE_UNKNOWN_TYPE_LOWERING: &str = "unknown_type_lowering_error";
const ISSUE_OUTPUT_WORD_SHADOWED: &str = "output_word_shadowed";
const ISSUE_MATH_WORD_SHADOWED: &str = "math_word_shadowed";
const ISSUE_UNKNOWN_NAMESPACE: &str = "unknown_namespace";
const ISSUE_UNKNOWN_QUALIFIED_TYPE: &str = "unknown_qualified_type";
const ISSUE_UNKNOWN_TYPE_NAME: &str = "unknown_type_name";
const ISSUE_UNKNOWN_TYPE: &str = "unknown_type";
const ISSUE_VECTOR_INCOMPLETE: &str = "vector_incomplete";
const ISSUE_VECTOR_MISSING_WIDTH: &str = "vector_missing_width";
const ISSUE_VECTOR_WIDTH_SINGLE_DIM: &str = "vector_width_single_dim";

/// Check AST names and control contexts, then prepare declaration types and metadata.
///
/// Supply the resolver populated by [`super::collect`], in its global scope, together with
/// the same program's interner and type arena. Install required builtins and remap imported
/// interfaces into that arena before calling: this function never loads dependencies itself.
/// It tolerates partial collection state for diagnostic recovery, but does not replace
/// collection errors. An empty program is valid and returns success without adding bindings.
///
/// On `Ok(())`, this traversal found no name, binding, control-placement, or declaration-type
/// errors. Alias symbol types and named generic/schema metadata refer to `types`; builtin
/// shadow decisions are keyed by this AST's node IDs. Ordinary expression types are not
/// inferred here, and absent import interfaces are not verified. Many annotation checks
/// (including application arity and argument sorts) still belong to HIR lowering. Scope
/// nesting is restored to the entry scope on normal return; allocated scope/symbol records
/// remain available.
///
/// Both success and failure can mutate `resolver` and intern types and indices in `types`.
/// There is no rollback. In particular, recovery sentinels in failed declaration types do
/// not authorize passing the partial result to a backend. The caller owns diagnostic
/// aggregation and the decision whether to continue into HIR lowering. Diagnostics follow
/// traversal/phase order, not a global source-span sort, and may repeat a failure encountered
/// both by the lexical walk and by declaration-type lowering.
///
/// # Errors
///
/// Returns a nonempty list of structured [`SemanticError`] values for undefined or
/// wrong-namespace names, duplicate bindings, invalid return/break/continue placement,
/// invalid size/type arguments, missing imported exports, alias cycles, or schema errors.
/// Independent checks continue where possible, so more than one diagnostic may describe
/// related invalid syntax. An uninstalled selective-import interface uses `ignotum`
/// without producing a missing-member diagnostic.
///
/// # Panics
///
/// Assumes parser-shaped qualified type paths (at least two segments), valid handles for
/// the supplied interner/type arena, and sufficient resolver scope/definition ID space.
/// Violating these assumptions can panic in slicing, arena access, or resolver allocation.
/// Definition allocation has an unchecked counter increment: callers must also stay within
/// the resolver's user-ID band, rather than relying on a diagnostic for exhaustion.
pub fn resolve(
    program: &Program,
    resolver: &mut Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<(), Vec<SemanticError>> {
    let mut errors = Vec::new();

    register_generic_param_kinds(program, resolver);
    for statement in &program.statements {
        if let StmtKind::Interface(decl) = &statement.kind
            && let Some(id) = resolver.lookup(decl.name.name)
            && resolver
                .get_symbol(id)
                .is_some_and(|symbol| symbol.kind == crate::SymbolKind::Interface)
        {
            resolver.register_projection_interface(
                id,
                decl.sizes.iter().map(|size| size.name.name).collect(),
            );
        }
    }
    let aliases = collect_alias_entries(program, resolver, &mut errors);
    resolver.set_module_static_sizes(collect_module_static_sizes(program));

    // An imported type must be recognizable in annotations before statement
    // traversal, even when the selective import appears later in the source.
    stmt::resolve_selective_imports(program, resolver, interner, types, &mut errors);
    resolve_space_derived_edges_and_cycles(program, resolver, interner, &mut errors);
    for statement in &program.statements {
        stmt::resolve_stmt(resolver, interner, statement, &mut errors);
    }

    lower_types::resolve_alias_types(&aliases, resolver, interner, types, &mut errors);
    lower_types::register_named_generic_descriptors(
        program,
        resolver,
        interner,
        types,
        &mut errors,
    );
    lower_types::resolve_schema_decls(program, resolver, interner, types, &mut errors);
    lower_types::resolve_space_decls(program, resolver, types);

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

fn collect_space_expr_deps(
    resolver: &Resolver,
    expr: &radix_syntax::SpaceExpr,
    deps: &mut Vec<radix_types::DefId>,
) {
    match &expr.kind {
        radix_syntax::SpaceExprKind::Named(path) => {
            if let Some(def_id) = resolver.resolve_space_path_def_id(path) {
                deps.push(def_id);
            }
        }
        radix_syntax::SpaceExprKind::Paren(inner)
        | radix_syntax::SpaceExprKind::Apply { base: inner, .. }
        | radix_syntax::SpaceExprKind::Specialize { base: inner, .. }
        | radix_syntax::SpaceExprKind::Refine { base: inner, .. } => {
            collect_space_expr_deps(resolver, inner, deps);
        }
        radix_syntax::SpaceExprKind::Mapping {
            domain: left,
            codomain: right,
        }
        | radix_syntax::SpaceExprKind::Binder {
            domain: left,
            body: right,
            ..
        }
        | radix_syntax::SpaceExprKind::Binary { left, right, .. }
        | radix_syntax::SpaceExprKind::Relation { left, right } => {
            collect_space_expr_deps(resolver, left, deps);
            collect_space_expr_deps(resolver, right, deps);
        }
    }
}

fn resolve_space_axis_domain_dep(
    resolver: &Resolver,
    expr: &radix_syntax::Expr,
) -> Option<radix_types::DefId> {
    let def_id = match &expr.kind {
        radix_syntax::ExprKind::Ident(ident) => resolver.lookup(ident.name)?,
        radix_syntax::ExprKind::Member(member) => {
            let radix_syntax::ExprKind::Ident(base) = &member.object.kind else {
                return None;
            };
            let namespace_def = resolver.lookup(base.name)?;
            if resolver.get_symbol(namespace_def)?.kind != crate::SymbolKind::Module {
                return None;
            }
            resolver.namespace_file_type_def(base.name, member.member.name)?
        }
        _ => return None,
    };
    resolver.bare_space_def_id(def_id)
}

fn resolve_space_derived_edges_and_cycles(
    program: &Program,
    resolver: &mut Resolver,
    interner: &Interner,
    errors: &mut Vec<SemanticError>,
) {
    let mut nodes = handroll::FxHashSet::default();
    let mut edges: handroll::FxHashMap<radix_types::DefId, Vec<radix_types::DefId>> =
        handroll::FxHashMap::default();
    let mut spans: handroll::FxHashMap<
        radix_types::DefId,
        (radix_lexer::Symbol, radix_lexer::Span),
    > = handroll::FxHashMap::default();
    let mut axis_dep_spans: handroll::FxHashMap<
        radix_types::DefId,
        Vec<(radix_types::DefId, radix_lexer::Span)>,
    > = handroll::FxHashMap::default();

    for statement in &program.statements {
        let StmtKind::Space(decl) = &statement.kind else {
            continue;
        };
        let Some(def_id) = resolver.lookup(decl.name.name).filter(|&id| {
            resolver
                .get_symbol(id)
                .is_some_and(|s| s.kind == crate::SymbolKind::Space)
        }) else {
            continue;
        };
        nodes.insert(def_id);
        spans.insert(def_id, (decl.name.name, decl.name.span));
        let mut deps = Vec::new();
        if let Some(derived) = &decl.derived {
            collect_space_expr_deps(resolver, derived, &mut deps);
            resolver.register_space_derived(def_id, deps.clone());
        }
        let mut axis_deps = Vec::new();
        let mut dep_spans = Vec::new();
        for axis in &decl.axes {
            if let Some(dep_id) = resolve_space_axis_domain_dep(resolver, &axis.domain) {
                axis_deps.push(dep_id);
                dep_spans.push((dep_id, axis.domain.span));
                deps.push(dep_id);
            }
        }
        if !axis_deps.is_empty() {
            resolver.register_space_axis_domain_deps(def_id, axis_deps);
            axis_dep_spans.insert(def_id, dep_spans);
        }
        if !deps.is_empty() {
            edges.insert(def_id, deps);
        }
    }

    if nodes.is_empty() {
        return;
    }
    let sccs = radix_types::type_graph::strongly_connected_components(&nodes, &edges);
    let mut component_counts: handroll::FxHashMap<usize, usize> = handroll::FxHashMap::default();
    for &comp in sccs.values() {
        *component_counts.entry(comp).or_insert(0) += 1;
    }
    for (def_id, (name, decl_span)) in spans {
        let Some(&comp) = sccs.get(&def_id) else {
            continue;
        };
        let is_self_cycle = edges
            .get(&def_id)
            .is_some_and(|deps| deps.contains(&def_id));
        let in_multi_cycle = component_counts.get(&comp).copied().unwrap_or(0) > 1;
        if is_self_cycle || in_multi_cycle {
            let span = axis_dep_spans
                .get(&def_id)
                .and_then(|deps| {
                    deps.iter().find_map(|&(dep_id, dep_span)| {
                        let in_same_cycle =
                            (is_self_cycle && dep_id == def_id) || sccs.get(&dep_id) == Some(&comp);
                        in_same_cycle.then_some(dep_span)
                    })
                })
                .unwrap_or(decl_span);
            errors.push(
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::SpaceDerivedCycle,
                    SemanticErrorKind::CircularDependency,
                    span,
                )
                .with_arg("name", interner.resolve(name)),
            );
        }
    }
}

/// Extract the declaration name and generic parameter list of a named type declaration.
pub fn named_type_decl_params(kind: &StmtKind) -> Option<(&radix_syntax::Ident, &[TypeParam])> {
    match kind {
        StmtKind::TypeAlias(decl) => Some((&decl.name, &decl.type_params)),
        StmtKind::Class(decl) => Some((&decl.name, &decl.type_params)),
        StmtKind::Interface(decl) => Some((&decl.name, &decl.type_params)),
        StmtKind::Union(decl) => Some((&decl.name, &decl.type_params)),
        StmtKind::Space(decl) => Some((&decl.name, &decl.type_params)),
        _ => None,
    }
}

/// Register declaration-ordered generic parameter kinds for all top-level named types.
fn register_generic_param_kinds(program: &Program, resolver: &mut Resolver) {
    // Named applications need declaration-ordered kinds before bodies/defaults lower.
    // Keying the row by definition identity lets HIR lowering reuse it without
    // confusing declarations that happen to share a spelling.
    for statement in &program.statements {
        let Some((name, params)) = named_type_decl_params(&statement.kind) else {
            continue;
        };
        if let Some(def_id) = resolver.lookup(name.name) {
            resolver.register_generic_param_kinds(def_id, params.iter().map(|param| param.kind));
        }
    }
}

/// Gather top-level type alias entries before statement traversal.
fn collect_alias_entries<'a>(
    program: &'a Program,
    resolver: &Resolver,
    errors: &mut Vec<SemanticError>,
) -> Vec<lower_types::AliasEntry<'a>> {
    // Gather alias declarations before resolving bodies so later alias lowering
    // can run against the full set of collected symbols.
    let mut aliases = Vec::new();
    for statement in &program.statements {
        let StmtKind::TypeAlias(decl) = &statement.kind else {
            continue;
        };
        let Some(def_id) = resolver.lookup(decl.name.name) else {
            errors.push(lowering_error(
                ISSUE_MISSING_TYPE_ALIAS_SYMBOL,
                statement.span,
            ));
            continue;
        };
        aliases.push(lower_types::AliasEntry {
            def_id,
            type_params: &decl.type_params,
            ty: &decl.ty,
            span: statement.span,
        });
    }
    aliases
}

/// Snapshot the integer constants needed while declaration types are lowered.
pub fn collect_module_static_sizes(
    program: &Program,
) -> handroll::FxHashMap<radix_lexer::Symbol, u64> {
    use radix_syntax::{BinOp, BindingPattern, ExprKind, Literal, UnOp};
    fn eval(
        expr: &radix_syntax::Expr,
        values: &handroll::FxHashMap<radix_lexer::Symbol, i128>,
    ) -> Option<i128> {
        match &expr.kind {
            ExprKind::Literal(Literal::Int(v) | Literal::IntText { value: v, .. }) => {
                Some(i128::from(*v))
            }
            ExprKind::Ident(id) => values.get(&id.name).copied(),
            ExprKind::Paren(inner) => eval(inner, values),
            ExprKind::Call(call) if call.type_args.is_empty() && call.args.len() == 1 => {
                eval(&call.args[0].value, values)
            }
            ExprKind::Unary(u) => match u.op {
                UnOp::Neg => eval(&u.operand, values)?.checked_neg(),
                UnOp::BitNot => Some(!eval(&u.operand, values)?),
                _ => None,
            },
            ExprKind::Binary(b) => {
                let a = eval(&b.lhs, values)?;
                let c = eval(&b.rhs, values)?;
                match b.op {
                    BinOp::Add => a.checked_add(c),
                    BinOp::Sub => a.checked_sub(c),
                    BinOp::Mul => a.checked_mul(c),
                    BinOp::Div => {
                        let q = a.checked_div(c)?;
                        let r = a.checked_rem(c)?;
                        if r != 0 && (r < 0) != (c < 0) {
                            q.checked_sub(1)
                        } else {
                            Some(q)
                        }
                    }
                    BinOp::Mod => {
                        let r = a.checked_rem(c)?;
                        if r != 0 && (r < 0) != (c < 0) {
                            r.checked_add(c)
                        } else {
                            Some(r)
                        }
                    }
                    BinOp::BitAnd => Some(a & c),
                    BinOp::BitOr => Some(a | c),
                    BinOp::BitXor => Some(a ^ c),
                    BinOp::Shl => a.checked_shl(u32::try_from(c).ok()?),
                    BinOp::Shr => a.checked_shr(u32::try_from(c).ok()?),
                    _ => None,
                }
            }
            ExprKind::Conversion(c) if c.via.is_none() && c.recovery.is_none() => {
                eval(&c.expr, values)
            }
            _ => None,
        }
    }
    let mut values = handroll::FxHashMap::default();
    loop {
        let mut changed = false;
        for stmt in &program.statements {
            let pair = match &stmt.kind {
                StmtKind::SizeDecl(d) if d.is_static => Some((d.name.name, d.init.as_ref())),
                StmtKind::Var(d) if d.compile_time => match (&d.binding, &d.init) {
                    (BindingPattern::Ident(id), Some(init)) => Some((id.name, init.as_ref())),
                    _ => None,
                },
                _ => None,
            };
            if let Some((name, init)) = pair
                && !values.contains_key(&name)
                && let Some(value) = eval(init, &values)
            {
                values.insert(name, value);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    program
        .statements
        .iter()
        .filter_map(|stmt| match &stmt.kind {
            StmtKind::SizeDecl(d) if d.is_static => {
                Some((d.name.name, u64::try_from(*values.get(&d.name.name)?).ok()?))
            }
            _ => None,
        })
        .collect()
}

/// Unresolved type name: the removed `d32` spelling gets its own issue.
fn unknown_type_name_error(name: &str, span: radix_lexer::Span) -> SemanticError {
    let issue = if name == crate::numeric_width::REMOVED_D32_MARKER {
        WidthLowerIssue::REMOVED_DECIMAL_WIDTH
    } else {
        ISSUE_UNKNOWN_TYPE
    };
    undefined_type_error(issue, span)
}

/// Build a type-namespace diagnostic with its central-registry [`DiagnosticId`].
fn undefined_type_error(issue: &'static str, span: radix_lexer::Span) -> SemanticError {
    use radix_diagnostics::DiagnosticId;
    let id = match issue {
        "bounded_capacity_not_natural" => DiagnosticId::ResolveBoundedCapacityNotNatural,
        "figura_type_param_in_index" => DiagnosticId::ResolveShapeTypeParamInIndex,
        "figura_unknown_index" => DiagnosticId::SemanticShapeUnknownIndex,
        "invalid_precision_marker" => DiagnosticId::SemanticInvalidPrecisionMarker,
        "name_not_type" => DiagnosticId::NameNotType,
        "precision_marker_params" => DiagnosticId::PrecisionMarkerParams,
        "precision_marker_shape" => DiagnosticId::SemanticPrecisionMarkerShape,
        "qualified_type_middle_not_namespace" => {
            DiagnosticId::SemanticQualifiedTypeMiddleNotNamespace
        }
        "qualified_type_not_exported" => DiagnosticId::SemanticQualifiedTypeNotExported,
        "qualified_type_prefix_not_namespace" => {
            DiagnosticId::SemanticQualifiedTypePrefixNotNamespace
        }
        WidthLowerIssue::REMOVED_DECIMAL_WIDTH => DiagnosticId::SemanticRemovedDecimalWidthD32,
        "schema_unknown_type" => DiagnosticId::SchemaUnknownType,
        "unknown_namespace" => DiagnosticId::SemanticUnknownNamespace,
        "unknown_qualified_type" => DiagnosticId::UnknownQualifiedType,
        "unknown_type" => DiagnosticId::UnknownType,
        WidthLowerIssue::WIDTH_MARKER_PARAMS => DiagnosticId::SemanticWidthMarkerParams,
        _ => {
            debug_assert!(false, "unregistered resolve SEM002 issue: {issue}");
            DiagnosticId::UnknownType
        }
    };
    SemanticError::from_id(id, SemanticErrorKind::TypeUndefined, span)
}

/// Translate a precision-parser failure into this pass's type diagnostic keys.
fn instans_precision_marker_error(
    err: InstansPrecisionError,
    span: radix_lexer::Span,
) -> SemanticError {
    let issue = match err {
        InstansPrecisionError::UnknownMarker => ISSUE_INVALID_PRECISION_MARKER,
        InstansPrecisionError::TooManyParams => ISSUE_PRECISION_MARKER_PARAMS,
    };
    undefined_type_error(issue, span)
}

/// Build a shape/kind mismatch diagnostic with its central-registry [`DiagnosticId`].
fn type_mismatch_error(issue: &'static str, span: radix_lexer::Span) -> SemanticError {
    use radix_diagnostics::DiagnosticId;
    let id = match issue {
        "atomic_arity" => DiagnosticId::SemanticAtomicArity010,
        "atomic_element" => DiagnosticId::SemanticAtomicElement010,
        "atomic_incomplete" => DiagnosticId::SemanticAtomicIncomplete010,
        "figura_not_index_param" => DiagnosticId::SemanticShapeNotIndexParam010,
        "matrix_incomplete" => DiagnosticId::SemanticMatrixIncomplete010,
        "matrix_missing_figura" => DiagnosticId::SemanticMatrixMissingShape010,
        "matrix_shape_two_dim" => DiagnosticId::SemanticMatrixShapeTwoDim010,
        "sparsa_incomplete" => DiagnosticId::SemanticSparsaIncomplete010,
        "sparsa_missing_figura" => DiagnosticId::SemanticSparsaMissingShape010,
        "tensor_incomplete" => DiagnosticId::SemanticTensorIncomplete010,
        "tensor_missing_figura" => DiagnosticId::SemanticTensorMissingShape010,
        "vector_incomplete" => DiagnosticId::VectorIncomplete,
        "vector_missing_width" => DiagnosticId::VectorMissingWidth,
        _ => {
            debug_assert!(false, "unregistered resolve SEM010 issue: {issue}");
            DiagnosticId::SemanticTensorIncomplete010
        }
    };
    SemanticError::from_id(id, SemanticErrorKind::TypeMismatch, span)
}

/// Map a resolve/type-lowering SEM008 issue key onto its central-registry [`DiagnosticId`].
pub fn lowering_diagnostic_id(issue: &'static str) -> radix_diagnostics::DiagnosticId {
    use radix_diagnostics::DiagnosticId;
    match issue {
        "ascii_format_hint_not_capacity" => DiagnosticId::SemanticAsciiFormatHintNotCapacity,
        "generic_argument_kind_mismatch" => DiagnosticId::GenericArgumentKindMismatch,
        "atomic_arity" => DiagnosticId::SemanticAtomicArity,
        "atomic_element" => DiagnosticId::SemanticAtomicElement,
        "atomic_incomplete" => DiagnosticId::SemanticAtomicIncomplete,
        "bounded_capacity_not_natural" => DiagnosticId::BoundedCapacityNotNatural,
        "capacity_hole_requires_size" => DiagnosticId::CapacityHoleRequiresSize,
        WidthLowerIssue::CAPACITY_NEEDS_SIZE => DiagnosticId::CapacityNeedsSize,
        "complex_arity" => DiagnosticId::ComplexArity,
        "complex_component_exponent_only_float" => DiagnosticId::ComplexComponentExponentOnlyFloat,
        "complex_component_not_binary_float" => DiagnosticId::ComplexComponentNotBinaryFloat,
        "complex_component_policy_float" => DiagnosticId::ComplexComponentPolicyFloat,
        "complex_component_unsigned_float" => DiagnosticId::ComplexComponentUnsignedFloat,
        "copia_arity" => DiagnosticId::CopiaArity,
        "cursor_arity" => DiagnosticId::CursorArity,
        "empty_intersection_type" => DiagnosticId::EmptyIntersectionType,
        "empty_qualified_type_path" => DiagnosticId::EmptyQualifiedTypePath,
        "empty_union_type" => DiagnosticId::EmptyUnionType,
        "figura_arithmetic_invalid" => DiagnosticId::ShapeArithmeticInvalid,
        "figura_not_index_param" => DiagnosticId::SemanticShapeNotIndexParam,
        "figura_type_param_in_index" => DiagnosticId::ShapeTypeParamInIndex,
        "figura_unknown_index" => DiagnosticId::SemanticShapeUnknownIndex008,
        "generic_policy_argument_in_type_position" => {
            DiagnosticId::GenericPolicyArgumentInTypePosition
        }
        "generic_size_argument_in_type_position" => DiagnosticId::GenericSizeArgumentInTypePosition,
        "instans_precision_params" => DiagnosticId::InstansPrecisionParams,
        "intersection_primitive_operand" => DiagnosticId::IntersectionPrimitiveOperand,
        "intervallum_arity" => DiagnosticId::IntervalArity,
        "intervallum_bound" => DiagnosticId::IntervalBound,
        "intervallum_step_bound_not_integer" => DiagnosticId::IntervalStepBoundNotInteger,
        "intervallum_step_must_be_constant" => DiagnosticId::IntervalStepMustBeConstant,
        "invalid_precision_marker" => DiagnosticId::SemanticInvalidPrecisionMarker008,
        "iuncta_type_arg_shape" => DiagnosticId::TupleTypeArgShape,
        "iuncta_union_type_arg_unsupported" => DiagnosticId::TupleUnionTypeArgUnsupported,
        WidthLowerIssue::LIST_COUNT_NEEDS_SIZE => DiagnosticId::ListCountNeedsSize,
        "lista_arity" => DiagnosticId::ListArity,
        "matrix_incomplete" => DiagnosticId::SemanticMatrixIncomplete,
        "matrix_missing_figura" => DiagnosticId::SemanticMatrixMissingShape,
        "matrix_shape_two_dim" => DiagnosticId::SemanticMatrixShapeTwoDim,
        "missing_type_alias_symbol" => DiagnosticId::MissingTypeAliasSymbol,
        "missing_type_symbol_info" => DiagnosticId::MissingTypeSymbolInfo,
        WidthLowerIssue::MODULAR_WORD_UNSIGNED_WIDTH_REQUIRED => {
            DiagnosticId::ModularWordUnsignedWidthRequired
        }
        WidthLowerIssue::MODULAR_WORD_WIDTH_REQUIRED => DiagnosticId::ModularWordWidthRequired,
        WidthLowerIssue::MODULAR_WORD_WIDTH_SHAPE => DiagnosticId::ModularWordWidthShape,
        WidthLowerIssue::PARAM_FLOAT_EXTENT_NOT_STATIC => DiagnosticId::ParamFloatExtentNotStatic,
        WidthLowerIssue::PARAM_FLOAT_INVALID_FORMAT => DiagnosticId::ParamFloatInvalidFormat,
        WidthLowerIssue::PARAM_INT_EXTENT_NOT_STATIC => DiagnosticId::ParamIntExtentNotStatic,
        WidthLowerIssue::PARAM_INT_INVALID_WIDTH => DiagnosticId::ParamIntInvalidWidth,
        WidthLowerIssue::PARAM_BITS_EXTENT_NOT_STATIC => DiagnosticId::ParamBitsExtentNotStatic,
        WidthLowerIssue::PARAM_BITS_INVALID_WIDTH => DiagnosticId::ParamBitsInvalidWidth,
        WidthLowerIssue::BARE_BITS_REQUIRES_WIDTH => DiagnosticId::BareBitsRequiresWidth,
        WidthLowerIssue::PARAM_DECIMAL_EXTENT_NOT_STATIC => {
            DiagnosticId::ParamDecimalExtentNotStatic
        }
        WidthLowerIssue::PARAM_DECIMAL_INVALID_FORMAT => DiagnosticId::ParamDecimalInvalidFormat,
        WidthLowerIssue::PARAM_WORDS_EXTENT_NOT_STATIC => DiagnosticId::ParamWordsExtentNotStatic,
        WidthLowerIssue::PARAM_PAGES_EXTENT_NOT_STATIC => DiagnosticId::ParamPagesExtentNotStatic,
        "policy_hole_in_signature" => DiagnosticId::PolicyHoleInSignature,
        "precision_marker_shape" => DiagnosticId::SemanticPrecisionMarkerShape008,
        "primitive_params" => DiagnosticId::PrimitiveParams,
        "promissum_arity" => DiagnosticId::PromiseArity,
        "qualified_type_middle_not_namespace" => {
            DiagnosticId::SemanticQualifiedTypeMiddleNotNamespace008
        }
        "qualified_type_not_exported" => DiagnosticId::SemanticQualifiedTypeNotExported008,
        "qualified_type_prefix_not_namespace" => {
            DiagnosticId::SemanticQualifiedTypePrefixNotNamespace008
        }
        "heap_arity" => DiagnosticId::HeapArity,
        "heap_generic_order" => DiagnosticId::HeapGenericOrder,
        "heap_direction" => DiagnosticId::HeapDirection,
        "queue_arity" => DiagnosticId::QueueArity,
        WidthLowerIssue::RANGED_LIST_BOUND_NEGATIVE => DiagnosticId::RangedListBoundNegative,
        WidthLowerIssue::RANGED_LIST_BOUND_NOT_CONSTANT => DiagnosticId::RangedListBoundNotConstant,
        WidthLowerIssue::RANGED_LIST_POLICY_WORD => DiagnosticId::RangedListPolicyWord,
        WidthLowerIssue::RANGED_LIST_EMPTY => DiagnosticId::RangedListRangeEmpty,
        WidthLowerIssue::RANGED_ARITY => DiagnosticId::RangedPolicyArity,
        WidthLowerIssue::RANGED_BOUND_NOT_CONSTANT => DiagnosticId::RangedPolicyBoundNotConstant,
        WidthLowerIssue::RANGED_BOUND_VALUE_NAME => DiagnosticId::RangedPolicyBoundValueName,
        WidthLowerIssue::RANGED_FLOAT_BOUND_ON_INTEGER => {
            DiagnosticId::RangedPolicyFloatBoundIntegerWidth
        }
        WidthLowerIssue::RANGED_EMPTY => DiagnosticId::RangedPolicyRangeEmpty,
        WidthLowerIssue::RANGED_OUTSIDE_WIDTH => DiagnosticId::RangedPolicyRangeOutsideWidth,
        WidthLowerIssue::RANGED_UNSIGNED_NEGATIVE => {
            DiagnosticId::RangedPolicyUnsignedNegativeBound
        }
        WidthLowerIssue::RANGED_WIDTH_UNSUPPORTED => DiagnosticId::RangedPolicyWidthUnsupported,
        WidthLowerIssue::RANGED_POLICY_WORD_REQUIRED => DiagnosticId::RangedPolicyWordRequired,
        WidthLowerIssue::REMOVED_DECIMAL_WIDTH => DiagnosticId::SemanticRemovedDecimalWidthD32008,
        WidthLowerIssue::SATURATING_WORD_WIDTH_REQUIRED => {
            DiagnosticId::SaturatingWordWidthRequired
        }
        WidthLowerIssue::SATURATING_WORD_WIDTH_SHAPE => DiagnosticId::SaturatingWordWidthShape,
        crate::ISSUE_SCALAR_ACCESS_MARKER => DiagnosticId::ScalarAccessMarker,
        "schema_nested_column" => DiagnosticId::SchemaNestedColumn,
        "scrinium_arity" => DiagnosticId::ScriniumArity,
        "scrinium_missing_builtin" => DiagnosticId::ScriniumMissingBuiltin,
        "series_params" => DiagnosticId::SeriesParams,
        "sermo_arity" => DiagnosticId::StreamArity,
        "sermo_missing_builtin" => DiagnosticId::StreamMissingBuiltin,
        "size_lift_negative" => DiagnosticId::LowerSizeLiftNegative,
        "sparsa_element_non_numeric" => DiagnosticId::SparsaElementNotNumeric,
        "sparsa_incomplete" => DiagnosticId::SemanticSparsaIncomplete,
        "sparsa_missing_figura" => DiagnosticId::SemanticSparsaMissingShape,
        "stack_arity" => DiagnosticId::StackArity,
        "tabula_arity" => DiagnosticId::MapArity,
        "tabulae_arity" => DiagnosticId::TabulaeArity,
        crate::numeric_width::TENSOR_ELEMENT_UNBOUNDED_ISSUE => {
            DiagnosticId::TensorElementUnbounded
        }
        "tensor_element_never" => DiagnosticId::TensorElementNever,
        "tensor_element_rational" => DiagnosticId::TensorElementRational,
        "field_element_unsupported" => DiagnosticId::FieldElementUnsupported,
        "field_domain_invalid" => DiagnosticId::FieldDomainInvalid,
        "tensor_incomplete" => DiagnosticId::SemanticTensorIncomplete,
        "tensor_missing_figura" => DiagnosticId::SemanticTensorMissingShape,
        WidthLowerIssue::TRAPPING_WORD_WIDTH_REQUIRED => DiagnosticId::TrappingWordWidthRequired,
        WidthLowerIssue::TRAPPING_WORD_WIDTH_SHAPE => DiagnosticId::TrappingWordWidthShape,
        "type_alias_cycle" => DiagnosticId::LowerTypeAliasCycle,
        "type_name_not_type" => DiagnosticId::TypeNameNotType,
        "union_members_differ_only_in_policy" => DiagnosticId::UnionMembersDifferOnlyInPolicy,
        "union_only_nihil" => DiagnosticId::UnionOnlyNone,
        "unknown_namespace" => DiagnosticId::SemanticUnknownNamespace008,
        "unknown_type_lowering_error" => DiagnosticId::UnknownTypeLoweringError,
        "unknown_type_name" => DiagnosticId::UnknownTypeName,
        "unknown_variant" => DiagnosticId::LowerUnknownVariant,
        WidthLowerIssue::UNSUPPORTED_MODULAR_WORD_WIDTH => {
            DiagnosticId::UnsupportedModularWordWidth
        }
        WidthLowerIssue::UNSUPPORTED_SATURATING_WORD_WIDTH => {
            DiagnosticId::UnsupportedSaturatingWordWidth
        }
        WidthLowerIssue::UNSUPPORTED_TRAPPING_WORD_WIDTH => {
            DiagnosticId::UnsupportedTrappingWordWidth
        }
        WidthLowerIssue::VECTOR_WIDTH_NEEDS_SIZE => DiagnosticId::VectorWidthNeedsSize,
        "vector_width_single_dim" => DiagnosticId::VectorWidthSingleDim,
        WidthLowerIssue::WIDTH_MARKER_PARAMS => DiagnosticId::SemanticWidthMarkerParams008,
        _ => {
            debug_assert!(false, "unregistered resolve SEM008 issue: {issue}");
            DiagnosticId::UnknownTypeLoweringError
        }
    }
}

/// Build a declaration-type lowering diagnostic at the caller's source anchor.
fn lowering_error(issue: &'static str, span: radix_lexer::Span) -> SemanticError {
    SemanticError::from_id(
        lowering_diagnostic_id(issue),
        SemanticErrorKind::LoweringError,
        span,
    )
}

/// Preserve the collection-specific arity issue under the lowering-error kind.
fn lowering_collection_arity_error(
    collection: CollectionKind,
    span: radix_lexer::Span,
) -> SemanticError {
    lowering_error(collection.arity_issue(), span)
}
