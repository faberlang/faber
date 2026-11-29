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
mod lower_types;
mod named_types;
mod pattern;
mod stmt;
mod suggestions;
mod type_expr;

use crate::instans_precision::InstansPrecisionError;
use crate::numeric_width::WidthLowerIssue;
use crate::{CollectionKind, Resolver, SemanticError, SemanticErrorKind, TypeTable};
use radix_lexer::Interner;
use radix_syntax::{Program, StmtKind, TypeParam};

pub(crate) use expr::est_target_variant;
pub(crate) use lower_types::validate_param_float_indices;
pub(crate) use named_types::{intervallum_step_index, is_integer_intervallum_bound};
#[cfg(test)]
pub(super) use suggestions::semantic_name_suggestion;

// Diagnostic issue keys are machine-readable identities, not rendered messages. Keep
// phase-specific error kinds and named arguments at the reporting sites below.
const ISSUE_DUPLICATE_DEFINITION: &str = "duplicate_definition";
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
const ISSUE_NAME_NOT_VARIANT: &str = "name_not_variant";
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
const ISSUE_SCHEMA_DUPLICATE_VISIBLE: &str = "schema_duplicate_visible";
const ISSUE_SCHEMA_DUPLICATE_SOURCE: &str = "schema_duplicate_source";
const ISSUE_SCHEMA_UNKNOWN_TYPE: &str = "schema_unknown_type";
const ISSUE_SCHEMA_NESTED_COLUMN: &str = "schema_nested_column";
const ISSUE_SPARSA_ELEMENT_NON_NUMERIC: &str = "sparsa_element_non_numeric";
const ISSUE_SPARSA_INCOMPLETE: &str = "sparsa_incomplete";
const ISSUE_SPARSA_MISSING_FIGURA: &str = "sparsa_missing_figura";
const ISSUE_TENSOR_INCOMPLETE: &str = "tensor_incomplete";
const ISSUE_TENSOR_MISSING_FIGURA: &str = "tensor_missing_figura";
const ISSUE_TYPE_ALIAS_CYCLE: &str = "type_alias_cycle";
const ISSUE_TYPE_NAME_NOT_TYPE: &str = "type_name_not_type";
const ISSUE_VARIANT_AMBIGUOUS: &str = "variant_ambiguous";
const ISSUE_DISCERNE_LITERAL_ARM_NOT_IN_CLOSED_SET: &str = "discerne_literal_arm_not_in_closed_set";
const ISSUE_DISCERNE_ARM_NOT_MEMBER: &str = "discerne_arm_not_member";
const ISSUE_UNION_ONLY_NIHIL: &str = "union_only_nihil";
/// `x est V` where `V` names a value rather than a type-test target.
const ISSUE_EST_VALUE_RHS: &str = "est_value_rhs";
const ISSUE_UNKNOWN_TYPE_LOWERING: &str = "unknown_type_lowering_error";
const ISSUE_NAME_NOT_VALUE: &str = "name_not_value";
const ISSUE_MATH_WORD_SHADOWED: &str = "math_word_shadowed";
const ISSUE_NAMESPACE_MISSING_EXPORT: &str = "namespace_missing_export";
const ISSUE_SCRIBE_CALLEE: &str = "scribe_callee";
const ISSUE_SELECTIVE_IMPORT_MISSING_MEMBER: &str = "selective_import_missing_member";
const ISSUE_UNKNOWN_IDENTIFIER: &str = "unknown_identifier";
const ISSUE_UNKNOWN_NAMESPACE: &str = "unknown_namespace";
const ISSUE_UNKNOWN_QUALIFIED_TYPE: &str = "unknown_qualified_type";
const ISSUE_UNKNOWN_TYPE_NAME: &str = "unknown_type_name";
const ISSUE_UNKNOWN_TYPE: &str = "unknown_type";
const ISSUE_UNKNOWN_VARIANT: &str = "unknown_variant";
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
    let aliases = collect_alias_entries(program, resolver, &mut errors);
    resolver.set_module_static_sizes(collect_module_static_sizes(program));

    // An imported type must be recognizable in annotations before statement
    // traversal, even when the selective import appears later in the source.
    stmt::resolve_selective_imports(program, resolver, interner, types, &mut errors);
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

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

/// Extract the declaration name and generic parameter list of a named type declaration.
fn named_type_decl_params(kind: &StmtKind) -> Option<(&radix_syntax::Ident, &[TypeParam])> {
    match kind {
        StmtKind::TypeAlias(decl) => Some((&decl.name, &decl.type_params)),
        StmtKind::Class(decl) => Some((&decl.name, &decl.type_params)),
        StmtKind::Interface(decl) => Some((&decl.name, &decl.type_params)),
        StmtKind::Union(decl) => Some((&decl.name, &decl.type_params)),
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

/// Snapshot module-level literal static sizes for alias and range-bound lowering.
fn collect_module_static_sizes(program: &Program) -> handroll::FxHashMap<radix_lexer::Symbol, u64> {
    // Alias bodies lower before HIR sees their module, so a static size named
    // as a range end must be snapshotted here as well as in HIR lowering.
    program
        .statements
        .iter()
        .filter_map(|statement| match &statement.kind {
            StmtKind::SizeDecl(decl) if decl.is_static => match decl.init.kind {
                radix_syntax::ExprKind::Literal(radix_syntax::Literal::Int(value)) => {
                    Some((decl.name.name, value))
                }
                _ => None,
            },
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

/// Build a type-namespace diagnostic with a stable issue argument.
fn undefined_type_error(issue: &'static str, span: radix_lexer::Span) -> SemanticError {
    SemanticError::structured(SemanticErrorKind::TypeUndefined, span).with_arg("issue", issue)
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

/// Build a shape/kind mismatch diagnostic without rendering localized text.
fn type_mismatch_error(issue: &'static str, span: radix_lexer::Span) -> SemanticError {
    SemanticError::structured(SemanticErrorKind::TypeMismatch, span).with_arg("issue", issue)
}

/// Build a declaration-type lowering diagnostic at the caller's source anchor.
fn lowering_error(issue: &'static str, span: radix_lexer::Span) -> SemanticError {
    SemanticError::structured(SemanticErrorKind::LoweringError, span).with_arg("issue", issue)
}

/// Preserve the collection-specific arity issue under the lowering-error kind.
fn lowering_collection_arity_error(
    collection: CollectionKind,
    span: radix_lexer::Span,
) -> SemanticError {
    lowering_error(collection_arity_issue(collection), span)
}

/// Select the diagnostic issue for a collection's rejected generic arity.
fn collection_arity_issue(collection: CollectionKind) -> &'static str {
    match collection {
        CollectionKind::Lista => "lista_arity",
        CollectionKind::Tabula => "tabula_arity",
        CollectionKind::Tabulae => "tabulae_arity",
        CollectionKind::Copia => "copia_arity",
        CollectionKind::Promissum => "promissum_arity",
        CollectionKind::Cursor => "cursor_arity",
        CollectionKind::Queue => "queue_arity",
        CollectionKind::Stack => "stack_arity",
    }
}
