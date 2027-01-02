//! Declaration-type lowering for aliases, named generic defaults, and schemas.
//!
//! Unlike [`super::type_expr`], which only checks names and explicit marker forms,
//! this submodule interns semantic `TypeId` values in `TypeTable` so type aliases reach
//! a fixed point and generic descriptors and schema columns carry concrete types before
//! HIR lowering begins. Named-head dispatch lives in [`super::named_types`].

use crate::numeric_width::WidthLowerIssue;
use crate::{
    CollectionKind, FuncSig, GenericParamDescriptor, GenericParamSort, IndexExpr, ParamType,
    Primitive, Resolver, SchemaColumnDef, SchemaDef, ScopeKind, SemanticError, SemanticErrorKind,
    SemanticGenericParamDefault, SemanticParamMode, SymbolKind, Type, TypeId, TypeTable,
};
use radix_hir::DefId;
use radix_lexer::Interner;
use radix_syntax::{
    GenericArgExpr, Program, ShapeExpr, StmtKind, TypeExpr, TypeExprKind, TypeParam,
};

use super::named_types::{lower_applied_arg, lower_named_type};
use super::stmt::define_generic_param;
use super::{
    ISSUE_ATOMIC_ELEMENT, ISSUE_EMPTY_INTERSECTION_TYPE, ISSUE_EMPTY_QUALIFIED_TYPE_PATH,
    ISSUE_EMPTY_UNION_TYPE, ISSUE_FIGURA_ARITHMETIC_INVALID, ISSUE_FIGURA_NOT_INDEX_PARAM,
    ISSUE_FIGURA_TYPE_PARAM_IN_INDEX, ISSUE_FIGURA_UNKNOWN_INDEX,
    ISSUE_INTERSECTION_PRIMITIVE_OPERAND, ISSUE_INVALID_PRECISION_MARKER,
    ISSUE_MATRIX_SHAPE_TWO_DIM, ISSUE_MISSING_TYPE_ALIAS_SYMBOL, ISSUE_PRECISION_MARKER_SHAPE,
    ISSUE_QUALIFIED_TYPE_MIDDLE_NOT_NAMESPACE, ISSUE_QUALIFIED_TYPE_NOT_EXPORTED,
    ISSUE_QUALIFIED_TYPE_PREFIX_NOT_NAMESPACE, ISSUE_SPARSA_ELEMENT_NON_NUMERIC,
    ISSUE_TYPE_ALIAS_CYCLE, ISSUE_UNION_MEMBERS_DIFFER_ONLY_IN_POLICY, ISSUE_UNION_ONLY_NIHIL,
    ISSUE_UNKNOWN_NAMESPACE, ISSUE_UNKNOWN_QUALIFIED_TYPE, ISSUE_UNKNOWN_TYPE_LOWERING,
    ISSUE_VECTOR_WIDTH_SINGLE_DIM, lowering_collection_arity_error, lowering_error,
};

/// A borrowed top-level alias body paired with the definition reserved by collection.
///
/// Keeping the identity separate from the body avoids name lookup changing the target
/// when generic parameter scopes are recreated during fixed-point attempts.
pub(super) struct AliasEntry<'a> {
    /// Resolver-local alias identity whose symbol receives the lowered body type.
    pub(super) def_id: DefId,
    /// Parameters reintroduced for each attempt; an empty slice is nongeneric.
    pub(super) type_params: &'a [TypeParam],
    /// Unchanged AST body, borrowed for the duration of resolution.
    pub(super) ty: &'a TypeExpr,
    /// Declaration anchor used if the collected alias symbol is missing.
    pub(super) span: radix_lexer::Span,
}

/// Internal declaration-type failure, separated from its eventual diagnostic span.
///
/// Only `UnboundAlias` is recoverable by another fixed-point iteration. Helpers can
/// intern partial types before returning any of these errors; there is no rollback.
#[doc(hidden)]
pub enum TypeLowerError {
    /// An alias symbol exists but its `ty` is still `None`; defer its dependents.
    UnboundAlias,
    /// Terminal failure identified by a stable diagnostic issue string.
    Issue(&'static str),
    /// Terminal failure anchored to a specific nested syntax node.
    IssueAt(&'static str, radix_lexer::Span),
    /// Terminal failure needing one additional machine-readable diagnostic argument.
    IssueWithArg {
        /// Diagnostic issue identity, not localized prose.
        issue: &'static str,
        /// Argument key expected by the diagnostic catalog.
        name: &'static str,
        /// Static argument value, such as an arithmetic failure reason.
        value: &'static str,
    },
    /// Out-of-range words/pages count.
    CountRange { issue: &'static str, count: u64 },
    /// Argument-count failure whose issue depends on the collection family.
    CollectionArity(CollectionKind),
    /// A priority queue element has no supported ordering.
    HeapElementUnordered(String),
}

/// Register declaration-ordered generic sorts and defaults after alias lowering.
///
/// Each collected alias/class/interface/union identity gets a descriptor row,
/// empty for nongeneric declarations. All parameters are in scope while type
/// defaults lower; size defaults retain their literal value. `default: None`
/// means either no authored default or a failed default accompanied by an error.
/// Constraints are stored as `Any` here, not proved from the written bounds.
/// HIR lowering consumes these rows when binding explicit arguments and defaults.
pub(super) fn register_named_generic_descriptors(
    program: &Program,
    resolver: &mut Resolver,
    interner: &Interner,
    types: &mut TypeTable,
    errors: &mut Vec<SemanticError>,
) {
    for stmt in &program.statements {
        let Some((name, params)) = super::named_type_decl_params(&stmt.kind) else {
            continue;
        };
        let Some(def_id) = resolver.lookup(name.name) else {
            continue;
        };

        resolver.enter_scope(ScopeKind::Module);
        for param in params {
            define_generic_param(resolver, param, errors);
        }
        let descriptors: Vec<GenericParamDescriptor> = params
            .iter()
            .map(|param| lower_generic_param_descriptor(param, resolver, interner, types, errors))
            .collect();
        resolver.exit_scope();
        resolver.register_generic_param_descriptors(def_id, descriptors);
    }
}

/// Lower one generic parameter's sort and optional default into a descriptor row.
fn lower_generic_param_descriptor(
    param: &TypeParam,
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
    errors: &mut Vec<SemanticError>,
) -> GenericParamDescriptor {
    let default = match &param.default {
        Some(radix_syntax::GenericParamDefault::Type(ty)) => {
            match lower_type_expr(ty, resolver, interner, types) {
                Ok(default) => Some(SemanticGenericParamDefault::Type(default)),
                Err(error) => {
                    record_type_lowering_error(&error, ty.span, errors);
                    None
                }
            }
        }
        Some(radix_syntax::GenericParamDefault::Size { value, .. }) => {
            Some(SemanticGenericParamDefault::Size(*value))
        }
        Some(radix_syntax::GenericParamDefault::Policy(member, _)) => {
            Some(SemanticGenericParamDefault::PolicyName(member.name))
        }
        None => None,
    };
    let mut domain_errors = Vec::new();
    let domain = param.domain.as_ref().and_then(|written| {
        crate::lower::policy_domain::resolve_policy_domain(
            written,
            param.default.as_ref(),
            resolver,
            &mut domain_errors,
        )
    });
    errors.extend(domain_errors);
    GenericParamDescriptor {
        name: param.name.name,
        sort: match param.kind {
            radix_syntax::GenericParamKind::Type => GenericParamSort::Type,
            radix_syntax::GenericParamKind::Size => GenericParamSort::Size,
            radix_syntax::GenericParamKind::Policy => GenericParamSort::Policy,
        },
        constraint: crate::TypeParamConstraint::Any,
        default,
        domain,
    }
}

/// Report a nonrecoverable type-lowering result at its enclosing source site.
///
/// Unlike alias fixed-point lowering, callers here cannot defer dependencies, so
/// `UnboundAlias` becomes an alias-cycle issue. Extra reason arguments and
/// collection-specific arity keys are preserved.
fn record_type_lowering_error(
    error: &TypeLowerError,
    span: radix_lexer::Span,
    errors: &mut Vec<SemanticError>,
) {
    match error {
        TypeLowerError::UnboundAlias => errors.push(lowering_error(ISSUE_TYPE_ALIAS_CYCLE, span)),
        TypeLowerError::Issue(issue) => errors.push(lowering_error(issue, span)),
        TypeLowerError::IssueAt(issue, span) => errors.push(lowering_error(issue, *span)),
        TypeLowerError::IssueWithArg { issue, name, value } => errors.push(
            SemanticError::from_id(
                super::lowering_diagnostic_id(issue),
                SemanticErrorKind::LoweringError,
                span,
            )
            .with_arg(name, *value),
        ),
        TypeLowerError::CountRange { issue, count } => {
            let id = match *issue {
                "words_count_out_of_range" => radix_diagnostics::DiagnosticId::WordsCountOutOfRange,
                "pages_count_out_of_range" => radix_diagnostics::DiagnosticId::PagesCountOutOfRange,
                _ => {
                    debug_assert!(false, "unregistered count range issue: {issue}");
                    radix_diagnostics::DiagnosticId::WordsCountOutOfRange
                }
            };
            errors.push(
                SemanticError::from_id(id, SemanticErrorKind::OperandTypesInvalid, span)
                    .with_arg("count", count.to_string()),
            );
        }
        TypeLowerError::HeapElementUnordered(display) => errors.push(
            SemanticError::from_id(
                radix_diagnostics::DiagnosticId::HeapElementUnordered,
                SemanticErrorKind::LoweringError,
                span,
            )
            .with_arg("type", display.clone()),
        ),
        TypeLowerError::CollectionArity(collection) => {
            errors.push(lowering_collection_arity_error(*collection, span));
        }
    }
}

/// Lower top-level alias bodies until all are consumed or dependency progress stops.
///
/// An alias with an untyped alias dependency is retried in a fresh generic scope.
/// Other failures emit diagnostics and install `vacuum` when the symbol exists,
/// so dependent aliases do not misleadingly appear cyclic. If an entire round
/// makes no progress, every remaining body gets a circular-dependency diagnostic;
/// this can include aliases depending on a cycle, not only members of the cycle.
/// Allocated types/scopes are retained even for failed or deferred attempts.
pub(super) fn resolve_alias_types(
    aliases: &[AliasEntry<'_>],
    resolver: &mut Resolver,
    interner: &Interner,
    types: &mut TypeTable,
    errors: &mut Vec<SemanticError>,
) {
    let mut pending: Vec<&AliasEntry<'_>> = aliases.iter().collect();

    // Alias symbols must carry concrete TypeIds before HIR/typecheck consume
    // them. A simple fixed point is enough because unresolved aliases are the
    // only recoverable dependency failure from `lower_type_expr`.
    while !pending.is_empty() {
        let mut next_pending = Vec::new();
        let mut progress = false;

        for alias in pending {
            if try_lower_alias_entry(alias, resolver, interner, types, errors) {
                progress = true;
            } else {
                next_pending.push(alias);
            }
        }

        if !progress {
            for alias in next_pending {
                errors.push(SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::TypeAliasCycle,
                    SemanticErrorKind::CircularDependency,
                    alias.ty.span,
                ));
            }
            break;
        }

        pending = next_pending;
    }
}

/// Attempt to lower one alias body; returns `false` only when deferred on an unbound alias.
fn try_lower_alias_entry(
    alias: &AliasEntry<'_>,
    resolver: &mut Resolver,
    interner: &Interner,
    types: &mut TypeTable,
    errors: &mut Vec<SemanticError>,
) -> bool {
    // The AST walk's generic scope has already exited. Recreate it for
    // each attempt so body references find this alias's parameters,
    // rather than an outer declaration with the same spelling. The
    // interned Param/IndexExpr::Param retains the parameter's Symbol.
    resolver.enter_scope(ScopeKind::Module);
    for param in alias.type_params {
        define_generic_param(resolver, param, errors);
    }
    let lowered = lower_type_expr(alias.ty, resolver, interner, types);
    resolver.exit_scope();

    match lowered {
        Ok(type_id) => {
            if let Some(symbol) = resolver.get_symbol_mut(alias.def_id) {
                symbol.ty = Some(type_id);
            } else {
                errors.push(lowering_error(ISSUE_MISSING_TYPE_ALIAS_SYMBOL, alias.span));
            }
            true
        }
        Err(TypeLowerError::UnboundAlias) => false,
        Err(error) => {
            record_type_lowering_error(&error, alias.ty.span, errors);
            // Mark this alias as consumed (placeholder type) so
            // dependent aliases do not keep deferring and produce a
            // false CircularDependency error in a later iteration.
            if let Some(symbol) = resolver.get_symbol_mut(alias.def_id) {
                symbol.ty = Some(types.primitive(Primitive::Void));
            }
            true
        }
    }
}

/// Resolve relational schema declarations and build their ordered metadata.
///
/// Runs after alias lowering, using schema identities reserved by collection.
/// Rows preserve source order and contain visible/source names, a shared-arena
/// type, a required flag, and a zero-based order. The source name defaults to
/// the visible name when no column source alias is written. Duplicate visible
/// or source names are diagnosed but still included in the stored rows.
///
/// Populate `Type::Space(def_id)` on each collected local `spatium` symbol.
pub(super) fn resolve_space_decls(
    program: &Program,
    resolver: &mut Resolver,
    types: &mut TypeTable,
) {
    for stmt in &program.statements {
        let StmtKind::Space(decl) = &stmt.kind else {
            continue;
        };
        let Some(def_id) = resolver.lookup(decl.name.name) else {
            continue;
        };
        if resolver
            .get_symbol(def_id)
            .is_none_or(|sym| sym.kind != SymbolKind::Space)
        {
            continue;
        }
        let space_ty = types.space(def_id);
        if let Some(symbol) = resolver.get_symbol_mut(def_id) {
            symbol.ty = Some(space_ty);
        }
    }
}

/// Column type-lowering failures become `schema_unknown_type`, except for
/// words/pages count range errors, and use a `Type::Error` recovery row. Direct schema carriers produce
/// `schema_nested_column`; `is_schema_type` does not unwrap aliases, options,
/// or applications. `required` is false only for an outer `Type::Option`, so
/// this is a representation check, not a general nullability analysis. Missing
/// collected schema names are skipped. No database/catalog connection is made.
pub(super) fn resolve_schema_decls(
    program: &Program,
    resolver: &mut Resolver,
    interner: &Interner,
    types: &mut TypeTable,
    errors: &mut Vec<SemanticError>,
) {
    for stmt in &program.statements {
        let StmtKind::Schema(decl) = &stmt.kind else {
            continue;
        };
        let Some(def_id) = resolver.lookup(decl.name.name) else {
            // Collection normally reserves this identity. Without it, recovery
            // cannot attach schema metadata to a declaration.
            continue;
        };

        let mut seen = SeenSchemaColumnNames::default();
        let columns = decl
            .columns
            .iter()
            .enumerate()
            .map(|(order, column)| {
                resolve_schema_column(order, column, &mut seen, resolver, interner, types, errors)
            })
            .collect();

        resolver.register_schema(
            def_id,
            SchemaDef {
                name: decl.name.name,
                columns,
            },
        );
    }
}

/// Per-schema duplicate tracking for visible and source column names.
#[derive(Default)]
struct SeenSchemaColumnNames {
    visible: handroll::FxHashSet<radix_lexer::Symbol>,
    source: handroll::FxHashSet<radix_lexer::Symbol>,
}

/// Validate and lower one relational schema column into its ordered metadata row.
fn resolve_schema_column(
    order: usize,
    column: &radix_syntax::SchemaColumn,
    seen: &mut SeenSchemaColumnNames,
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
    errors: &mut Vec<SemanticError>,
) -> SchemaColumnDef {
    if !seen.visible.insert(column.name.name) {
        errors.push(
            SemanticError::from_id(
                radix_diagnostics::DiagnosticId::SchemaDuplicateVisible,
                SemanticErrorKind::DefinitionDuplicate,
                column.span,
            )
            .with_arg("column", interner.resolve(column.name.name)),
        );
    }

    // Identity mapping when no alias row: two visible names must not
    // collapse to one source name.
    let source = column
        .source_alias
        .as_ref()
        .map_or(column.name.name, |alias| alias.name);
    if !seen.source.insert(source) {
        errors.push(
            SemanticError::from_id(
                radix_diagnostics::DiagnosticId::SchemaDuplicateSource,
                SemanticErrorKind::DefinitionDuplicate,
                column.span,
            )
            .with_arg("column", interner.resolve(column.name.name))
            .with_arg("source", interner.resolve(source)),
        );
    }

    // Faber type contract: lower through the existing type resolver so
    // `T ∪ nihil` spells nullability. Every failure to establish the
    // column type in the type namespace raises the pinned
    // `schema_unknown_type` issue (or a count range / anchored signature diagnostic)
    // and interns the recovery sentinel so the ordered metadata stays complete.
    let ty = match lower_type_expr(&column.ty, resolver, interner, types) {
        Ok(ty) => ty,
        Err(
            error @ (TypeLowerError::CountRange { .. }
            | TypeLowerError::IssueAt(..)
            | TypeLowerError::HeapElementUnordered(_)),
        ) => {
            record_type_lowering_error(&error, column.ty.span, errors);
            types.intern(Type::Error)
        }
        Err(
            TypeLowerError::UnboundAlias
            | TypeLowerError::Issue(_)
            | TypeLowerError::IssueWithArg { .. }
            | TypeLowerError::CollectionArity(_),
        ) => {
            errors.push(
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::SchemaUnknownType,
                    SemanticErrorKind::TypeUndefined,
                    column.ty.span,
                )
                .with_arg("column", interner.resolve(column.name.name)),
            );
            types.intern(Type::Error)
        }
    };

    if is_schema_type(types, ty, resolver) {
        errors.push(
            SemanticError::from_id(
                radix_diagnostics::DiagnosticId::SchemaNestedColumn,
                SemanticErrorKind::LoweringError,
                column.span,
            )
            .with_arg("column", interner.resolve(column.name.name)),
        );
    }

    // Required/nullability derived from `T ∪ nihil` in the type
    // position: nullable columns lower to `Type::Option(_)`.
    let required = !matches!(types.get(ty), Type::Option(_));
    SchemaColumnDef {
        name: column.name.name,
        source,
        ty,
        required,
        order,
    }
}

/// Return whether `ty` names a relational schema (as opposed to a genus) in
/// the type arena: the schema carrier is the declared-type intern slot, and
/// the resolver symbol kind is the disambiguator. Only a direct `Type::Struct`
/// is recognized; wrapped carriers and aliases return false.
fn is_schema_type(types: &TypeTable, ty: TypeId, resolver: &Resolver) -> bool {
    if let Type::Struct(def_id) = types.get(ty) {
        return matches!(
            resolver.get_symbol(*def_id).map(|symbol| symbol.kind),
            Some(SymbolKind::Schema)
        );
    }
    false
}

/// Intern a declaration type with ordinary non-parameter access-marker rules.
///
/// Used for alias bodies, defaults, and schema columns rather than expression
/// inference. IDs belong to `types`. A failure can leave interned partial types;
/// an untyped alias dependency is distinguished so the alias driver can retry.
#[doc(hidden)]
pub fn lower_type_expr(
    ty: &TypeExpr,
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    lower_type_expr_with_context(ty, resolver, interner, types, false)
}

/// Lower a function-type parameter, permitting scalar mutable references.
///
/// The exception applies to this parameter's outer marker, not recursively to
/// nested type arguments. Its caller separately records the parameter mode.
fn lower_parameter_type_expr(
    ty: &TypeExpr,
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    lower_type_expr_with_context(ty, resolver, interner, types, true)
}

/// Lower source type structure, then its outer access marker and nullable wrapper.
///
/// `allow_scalar_ref_mut` admits only scalar `in` at the current node, as
/// needed by function-type parameters. Nested lowering normally resets that flag.
/// Inference types use the source start offset as their variable identity; this
/// routine does not solve those holes or check assignability. Empty unions and
/// intersections are errors; unions separate direct `nihil` into an option wrapper.
/// Normalization compares semantic member equality but does not recursively flatten
/// compound members here. Function types get no generic parameters, no optional/default
/// parameters, and synchronous, nongenerator flags; an absent error type stays `None`.
fn lower_type_expr_with_context(
    ty: &TypeExpr,
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
    allow_scalar_ref_mut: bool,
) -> Result<TypeId, TypeLowerError> {
    // This is intentionally narrower than full typechecking: it interns the
    // declared shape of a type expression so aliases have stable TypeIds, but
    // assignability and expression typing remain HIR-phase responsibilities.
    let base_ty = match &ty.kind {
        TypeExprKind::Infer | TypeExprKind::FieldListHole => {
            types.intern(Type::Infer(crate::InferVar(ty.span.start)))
        }
        TypeExprKind::UnionHole => types.intern(Type::InferUnion(crate::InferVar(ty.span.start))),
        TypeExprKind::Tensor(elem, figura) => {
            lower_tensor_type_expr(elem, figura, resolver, interner, types)?
        }
        TypeExprKind::Vector(elem, figura) => {
            lower_vector_type_expr(elem, figura, resolver, interner, types)?
        }
        TypeExprKind::Matrix(elem, figura) => {
            lower_matrix_type_expr(elem, figura, resolver, interner, types)?
        }
        TypeExprKind::Sparse(elem, figura) => {
            lower_sparsa_type_expr(elem, figura, resolver, interner, types)?
        }
        // Name resolution still refuses this syntax until downstream consumers are ready.
        TypeExprKind::ParamInt { signed, width } => {
            lower_param_int_type_expr(width, *signed, resolver, types)?
        }
        TypeExprKind::ParamFloat { sign, exp, mant } => {
            lower_param_float_type_expr(sign.as_deref(), exp, mant, ty.span, resolver, types)?
        }
        TypeExprKind::ParamBits { width } => lower_param_bits_type_expr(width, resolver, types)?,
        TypeExprKind::ParamDecimal { width, scale } => {
            lower_param_decimal_type_expr(width.as_deref(), scale, resolver, types)?
        }
        TypeExprKind::ParamWords { count } => lower_param_words_type_expr(count, resolver, types)?,
        TypeExprKind::ParamPages { count } => lower_param_pages_type_expr(count, resolver, types)?,
        TypeExprKind::Point(space) => {
            match lower_space_expr_to_ref(space, resolver, interner, types)? {
                Some(space_ref) => types.point(space_ref),
                None => types.intern(Type::Error),
            }
        }
        TypeExprKind::Field {
            domain,
            element,
            layout,
            ..
        } => {
            if !field_domain_supported(domain) {
                return Err(TypeLowerError::Issue("field_domain_invalid"));
            }
            let element = lower_type_expr(element, resolver, interner, types)?;
            if !field_element_supported(types, element) {
                return Err(TypeLowerError::Issue("field_element_unsupported"));
            }
            match lower_space_expr_to_ref(domain, resolver, interner, types)? {
                Some(domain) => types.intern(Type::Field {
                    domain,
                    element,
                    layout: *layout,
                }),
                None => types.intern(Type::Error),
            }
        }
        TypeExprKind::Atomic(elem) => lower_atomic_type_expr(elem, resolver, interner, types)?,
        TypeExprKind::AsyncCursor(item, alternate) => {
            let item = lower_type_expr(item, resolver, interner, types)?;
            let alternate = match alternate {
                Some(alternate) => lower_type_expr(alternate, resolver, interner, types)?,
                None => types.primitive(Primitive::Never),
            };
            types.async_cursor(item, alternate)
        }
        TypeExprKind::PromiseFailable(success, alternate) => {
            let success = lower_type_expr(success, resolver, interner, types)?;
            let alternate = lower_type_expr(alternate, resolver, interner, types)?;
            if types.inhabited_error_channel(Some(alternate)).is_none() {
                types.promissum(success)
            } else {
                types.promissum_failable(success, alternate)
            }
        }
        TypeExprKind::Named(name, params) => lower_named_type(
            name,
            ty.builtin_head
                .map(radix_types::BuiltinTypeHead::from_syntax),
            params,
            resolver,
            interner,
            types,
        )?,
        TypeExprKind::Qualified(path, params) => {
            lower_qualified_type(path, params, resolver, interner, types)?
        }
        TypeExprKind::Func(func) => lower_func_type_expr(func, resolver, interner, types)?,
        TypeExprKind::Intersection(members) => {
            lower_intersection_type_expr(members, resolver, interner, types)?
        }
        TypeExprKind::Union(members) => lower_union_type_expr(members, resolver, interner, types)?,
    };

    apply_type_modifiers(base_ty, ty, allow_scalar_ref_mut, types)
}

fn peel_alias_readonly(types: &TypeTable, mut ty: TypeId) -> TypeId {
    let mut seen = handroll::FxHashSet::default();
    while seen.insert(ty) {
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            _ => break,
        }
    }
    ty
}

fn lower_space_expr_to_ref(
    space: &radix_syntax::SpaceExpr,
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<Option<radix_types::SpaceRef>, TypeLowerError> {
    match &space.kind {
        radix_syntax::SpaceExprKind::Relation { left, right } => {
            let Some(left) = lower_space_expr_to_ref(left, resolver, interner, types)? else {
                return Ok(None);
            };
            let Some(right) = lower_space_expr_to_ref(right, resolver, interner, types)? else {
                return Ok(None);
            };
            Ok(Some(radix_types::SpaceRef::Relation {
                left: Box::new(left),
                right: Box::new(right),
            }))
        }
        radix_syntax::SpaceExprKind::Mapping { domain, codomain } => {
            let Some(domain) = lower_space_expr_to_ref(domain, resolver, interner, types)? else {
                return Ok(None);
            };
            let Some(codomain) = lower_space_expr_to_ref(codomain, resolver, interner, types)?
            else {
                return Ok(None);
            };
            Ok(Some(radix_types::SpaceRef::Mapping {
                domain: Box::new(domain),
                codomain: Box::new(codomain),
            }))
        }
        radix_syntax::SpaceExprKind::Named(path) => Ok(resolver
            .resolve_space_path_def_id(path)
            .map(radix_types::SpaceRef::Named)),
        radix_syntax::SpaceExprKind::Paren(inner) => {
            lower_space_expr_to_ref(inner, resolver, interner, types)
        }
        radix_syntax::SpaceExprKind::Apply { base, .. } => {
            let Some(base) = lower_space_expr_to_ref(base, resolver, interner, types)? else {
                return Ok(None);
            };
            Ok(Some(radix_types::SpaceRef::Apply {
                base: Box::new(base),
                span: (space.span.start, space.span.end),
            }))
        }
        radix_syntax::SpaceExprKind::Binder {
            op, domain, body, ..
        } => {
            let Some(domain) = lower_space_expr_to_ref(domain, resolver, interner, types)? else {
                return Ok(None);
            };
            let Some(body) = lower_space_expr_to_ref(body, resolver, interner, types)? else {
                return Ok(None);
            };
            Ok(Some(radix_types::SpaceRef::Binder {
                op: *op,
                domain: Box::new(domain),
                body: Box::new(body),
                span: (space.span.start, space.span.end),
            }))
        }
        radix_syntax::SpaceExprKind::Specialize { base, args } => {
            let Some(base_ref) = lower_space_expr_to_ref(base, resolver, interner, types)? else {
                return Ok(None);
            };
            let witness_kinds = match &base_ref {
                radix_types::SpaceRef::Named(def_id) => resolver.space_witness_kinds(*def_id),
                _ => None,
            };
            let lowered_args = args
                .iter()
                .enumerate()
                .map(|(index, arg)| {
                    let expected = witness_kinds.and_then(|kinds| kinds.get(index).copied().flatten());
                    match expected {
                        Some(radix_syntax::SpaceParamKind::Space) => {
                            let Some(path) = arg.bare_path() else {
                                return Err(TypeLowerError::Issue(
                                    "generic_argument_kind_mismatch",
                                ));
                            };
                            let Some(def_id) = resolver.resolve_space_path_def_id(path) else {
                                return Err(TypeLowerError::Issue(
                                    "generic_argument_kind_mismatch",
                                ));
                            };
                            Ok(radix_types::AppliedArg::Type(types.space(def_id)))
                        }
                        Some(radix_syntax::SpaceParamKind::Point) => {
                            if let Some(path) = arg.bare_path()
                                && resolver.resolve_space_path_def_id(path).is_some()
                            {
                                return Err(TypeLowerError::Issue(
                                    "generic_argument_kind_mismatch",
                                ));
                            }
                            let lowered =
                                super::named_types::lower_applied_arg(arg, resolver, interner, types)?;
                            let radix_types::AppliedArg::Type(ty) = lowered else {
                                return Err(TypeLowerError::Issue(
                                    "generic_argument_kind_mismatch",
                                ));
                            };
                            let peeled = peel_alias_readonly(types, ty);
                            let valid = matches!(types.get(peeled), Type::Point(_))
                                || matches!(types.get(peeled), Type::Param(sym)
                                    if resolver.lookup_type(*sym).is_some_and(|id| resolver.is_point_type_param(id)));
                            if !valid {
                                return Err(TypeLowerError::Issue(
                                    "generic_argument_kind_mismatch",
                                ));
                            }
                            Ok(radix_types::AppliedArg::Type(ty))
                        }
                        None => {
                            if witness_kinds.is_none()
                                && let Some(path) = arg.bare_path()
                                && let Some(def_id) = resolver.resolve_space_path_def_id(path)
                            {
                                return Ok(radix_types::AppliedArg::Type(types.space(def_id)));
                            }
                            super::named_types::lower_applied_arg(arg, resolver, interner, types)
                        }
                    }
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Some(radix_types::SpaceRef::Specialize {
                base: Box::new(base_ref),
                args: lowered_args,
            }))
        }
        radix_syntax::SpaceExprKind::Refine { base, refinement } => {
            let Some(base_ref) = lower_space_expr_to_ref(base, resolver, interner, types)? else {
                return Ok(None);
            };
            let span = refinement.0.span;
            Ok(Some(radix_types::SpaceRef::Refine {
                base: Box::new(base_ref),
                span: (span.start, span.end),
            }))
        }
        radix_syntax::SpaceExprKind::Binary { left, op, right } => {
            let Some(left_ref) = lower_space_expr_to_ref(left, resolver, interner, types)? else {
                return Ok(None);
            };
            let Some(right_ref) = lower_space_expr_to_ref(right, resolver, interner, types)? else {
                return Ok(None);
            };
            Ok(Some(radix_types::SpaceRef::Binary {
                left: Box::new(left_ref),
                op: *op,
                right: Box::new(right_ref),
            }))
        }
    }
}

/// Lower a function type signature with parameter access modes and optional error type.
fn lower_func_type_expr(
    func: &radix_syntax::FuncTypeExpr,
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    // Alias bodies are interned before HIR lowering. Refuse holes in every
    // function signature slot here, before any named-type dispatch can mask
    // the policy-hole diagnostic or persist an inference variable in an alias.
    use radix_syntax::Visitor;
    struct PolicyHole {
        span: Option<radix_lexer::Span>,
        incomplete: bool,
    }
    impl Visitor for PolicyHole {
        fn on_depth_exceeded(&mut self, _: radix_syntax::DepthExceeded) {
            self.incomplete = true;
        }

        fn visit_type_expr(&mut self, ty: &TypeExpr) {
            if self.span.is_some() || self.incomplete {
                return;
            }
            if let TypeExprKind::Named(_, args) | TypeExprKind::Qualified(_, args) = &ty.kind {
                self.span = args.iter().find_map(|arg| match arg {
                    GenericArgExpr::PolicyInfer { span } => Some(*span),
                    _ => None,
                });
            }
            if self.span.is_none() {
                radix_syntax::walk_type_expr(self, ty);
            }
        }
    }
    let mut hole = PolicyHole {
        span: None,
        incomplete: false,
    };
    for ty in func
        .params
        .iter()
        .chain(std::iter::once(func.ret.as_ref()))
        .chain(func.err.iter().map(AsRef::as_ref))
    {
        hole.visit_type_expr(ty);
    }
    if let Some(span) = hole.span {
        return Err(TypeLowerError::IssueAt("policy_hole_in_signature", span));
    }
    if hole.incomplete {
        // An incomplete walk cannot establish that the signature has no hole.
        return Err(TypeLowerError::Issue(ISSUE_UNKNOWN_TYPE_LOWERING));
    }

    let mut params = Vec::with_capacity(func.params.len());
    for param in &func.params {
        let ty = lower_parameter_type_expr(param, resolver, interner, types)?;
        let mode = param
            .mode
            .map_or(SemanticParamMode::Owned, |mode| match mode {
                radix_syntax::TypeMode::Ref => SemanticParamMode::Ref,
                radix_syntax::TypeMode::Mut => SemanticParamMode::MutRef,
                radix_syntax::TypeMode::Own | radix_syntax::TypeMode::Copy => {
                    SemanticParamMode::Owned
                }
            });
        params.push(ParamType {
            ty,
            mode,
            optional: false,
            sponte: false,
        });
    }
    let ret = lower_type_expr(&func.ret, resolver, interner, types)?;
    let err = func
        .err
        .as_ref()
        .map(|err| lower_type_expr(err, resolver, interner, types))
        .transpose()?;
    let err = types.inhabited_error_channel(err);
    Ok(types.function(FuncSig {
        type_params: Vec::new(),
        params,
        ret,
        err,
        is_async: false,
        is_generator: false,
        is_capturing: func.is_capturing,
        is_pure: func.is_pure,
        is_readonly: func.is_readonly,
        is_static: func.is_static,
    }))
}

/// Lower and canonicalize an intersection type, rejecting empty sets and primitive operands.
fn lower_intersection_type_expr(
    members: &[TypeExpr],
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    // Reject direct primitive operands, then canonicalize like the HIR
    // type lowerer: adjacent equality dedup needs a semantic sort key,
    // and a singleton must keep the member's identity rather than a wrapper.
    if members.is_empty() {
        return Err(TypeLowerError::Issue(ISSUE_EMPTY_INTERSECTION_TYPE));
    }
    let mut cleaned: Vec<TypeId> = Vec::with_capacity(members.len());
    for member in members {
        let lowered = lower_type_expr(member, resolver, interner, types)?;
        if matches!(types.get(lowered), Type::Primitive(_)) {
            return Err(TypeLowerError::Issue(ISSUE_INTERSECTION_PRIMITIVE_OPERAND));
        }
        cleaned.push(lowered);
    }
    cleaned.sort_by_key(|id| (types.union_member_sort_key(*id).0, id.0));
    cleaned.dedup_by(|a, b| types.equals(*a, *b));
    if cleaned.len() == 1 {
        Ok(cleaned[0])
    } else {
        Ok(types.intern(Type::Intersection(cleaned)))
    }
}

/// Lower and canonicalize a union type, factoring `nihil` into an outer `Type::Option`.
fn lower_union_type_expr(
    members: &[TypeExpr],
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    if members.is_empty() {
        return Err(TypeLowerError::Issue(ISSUE_EMPTY_UNION_TYPE));
    }

    // Collect → sort → adjacent dedup (O(n log n + n·equals)) instead
    // of O(n²) pairwise is_distinct_union_member scans.
    //
    // The sort key must cluster `equals`-true members
    // (union_member_sort_key): a `typus` alias and the type it resolves
    // to are distinct arena entries whose raw TypeId ordinals need not
    // be adjacent — an unrelated member listed between them survives
    // dedup_by(equals), so the union carries a redundant member and two
    // spellings of the same union no longer resolve to equal types.
    let mut cleaned: Vec<TypeId> = Vec::with_capacity(members.len());
    let mut had_nihil = false;

    for member in members {
        let lowered = lower_type_expr(member, resolver, interner, types)?;
        if let Type::Primitive(Primitive::None) = types.get(lowered) {
            had_nihil = true;
            continue;
        }
        cleaned.push(lowered);
    }

    cleaned.sort_by_key(|id| (types.union_member_sort_key(*id).0, id.0));
    cleaned.dedup_by(|a, b| types.equals(*a, *b));

    if union_has_policy_only_integer_pair(types, &cleaned) {
        return Err(TypeLowerError::Issue(
            ISSUE_UNION_MEMBERS_DIFFER_ONLY_IN_POLICY,
        ));
    }

    if cleaned.is_empty() {
        return Err(TypeLowerError::Issue(ISSUE_UNION_ONLY_NIHIL));
    }

    let base = if cleaned.len() == 1 {
        cleaned[0]
    } else {
        types.intern(Type::Union(cleaned))
    };
    Ok(if had_nihil { types.option(base) } else { base })
}

/// Carrier width of a bounded integer union member (peeling access markers and
/// nominal aliases), excluding decimals (`d64`) and unbounded `inf`.
fn union_int_carrier_width(types: &TypeTable, mut ty: TypeId) -> Option<radix_types::NumericWidth> {
    loop {
        ty = types.peel_access_marker(ty).1;
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            Type::Primitive(Primitive::Int | Primitive::Signed) => {
                return Some(radix_types::NumericWidth::I64);
            }
            Type::Primitive(Primitive::Unsigned) => return Some(radix_types::NumericWidth::U64),
            Type::SizedNumeric(Primitive::Int, width)
                if !width.is_decimal() && !width.is_unbounded() =>
            {
                return Some(*width);
            }
            Type::ModularWord(width)
            | Type::SaturatingWord(width)
            | Type::RangedInt { width, .. }
            | Type::WitnessRangedInt { width, .. } => return Some(*width),
            _ => return None,
        }
    }
}

/// Whether a deduplicated union member list contains two distinct integer
/// members with the same carrier width (differing only in store policy or
/// range).
fn union_has_policy_only_integer_pair(types: &TypeTable, cleaned: &[TypeId]) -> bool {
    let mut seen: Vec<radix_types::NumericWidth> = Vec::new();
    for &id in cleaned {
        let Some(width) = union_int_carrier_width(types, id) else {
            continue;
        };
        if seen.contains(&width) {
            return true;
        }
        seen.push(width);
    }
    false
}

/// Apply outer access-mode and nullable wrappers after lowering the inner type expression.
fn apply_type_modifiers(
    mut ty_id: TypeId,
    ty: &TypeExpr,
    allow_scalar_ref_mut: bool,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    if let Some(mode) = ty.mode {
        let marker = crate::access_marker_from_type_mode(mode);
        if types.is_scalar_for_access_marker(ty_id)
            && !(allow_scalar_ref_mut && mode == radix_syntax::TypeMode::Mut)
        {
            return Err(TypeLowerError::Issue(crate::ISSUE_SCALAR_ACCESS_MARKER));
        }
        ty_id = types.access_marker(marker, ty_id);
    }

    if ty.nullable {
        ty_id = types.option(ty_id);
    }

    Ok(ty_id)
}

/// Map residual shared-helper messages to issue identity.
///
/// Width-family helpers report typed `WidthLowerIssue` values, so this
/// handles only helpers that still cross the phase boundary as message
/// constants (figura, matrix, vector, atomic) or instans precision prose.
/// Unrecognized messages become `unknown_type_lowering_error`; their wording
/// is not copied into the diagnostic identity. Arithmetic reasons retain a
/// separate named argument rather than being flattened into localized text.
pub(super) fn type_lower_error_from_message(message: &str) -> TypeLowerError {
    if let Some(reason) = crate::shape::figura_arithmetic_reason(message) {
        return TypeLowerError::IssueWithArg {
            issue: ISSUE_FIGURA_ARITHMETIC_INVALID,
            name: "reason",
            value: reason,
        };
    }
    let issue = match message {
        crate::FIGURA_NOT_INDEX_PARAM_MSG => ISSUE_FIGURA_NOT_INDEX_PARAM,
        crate::FIGURA_TYPE_PARAM_IN_INDEX_MSG => ISSUE_FIGURA_TYPE_PARAM_IN_INDEX,
        crate::FIGURA_UNKNOWN_INDEX_MSG => ISSUE_FIGURA_UNKNOWN_INDEX,
        WidthLowerIssue::RANGED_LIST_BOUND_NOT_CONSTANT => {
            WidthLowerIssue::RANGED_LIST_BOUND_NOT_CONSTANT
        }
        WidthLowerIssue::RANGED_LIST_EMPTY => WidthLowerIssue::RANGED_LIST_EMPTY,
        WidthLowerIssue::RANGED_LIST_BOUND_NEGATIVE => WidthLowerIssue::RANGED_LIST_BOUND_NEGATIVE,
        crate::MATRIX_SHAPE_TWO_DIM_MSG => ISSUE_MATRIX_SHAPE_TWO_DIM,
        crate::ATOMIC_ELEMENT_MSG => ISSUE_ATOMIC_ELEMENT,
        crate::VECTOR_WIDTH_SINGLE_DIM_MSG => ISSUE_VECTOR_WIDTH_SINGLE_DIM,
        "instans accepts at most one precision marker" => "instans_precision_params",
        "instans accepts only ms, us, or ns as a precision marker" => {
            ISSUE_INVALID_PRECISION_MARKER
        }
        "precision marker must be a bare spelling such as ms or us" => ISSUE_PRECISION_MARKER_SHAPE,
        _ => ISSUE_UNKNOWN_TYPE_LOWERING,
    };
    TypeLowerError::Issue(issue)
}

/// Reject an unbounded integer or `never` tensor-family element.
fn reject_unbounded_element(types: &TypeTable, elem_ty: TypeId) -> Result<(), TypeLowerError> {
    let (_, resolved) = types.peel_access_marker(elem_ty);
    if matches!(types.get(resolved), Type::Primitive(Primitive::Never)) {
        return Err(TypeLowerError::Issue("tensor_element_never"));
    }
    if crate::numeric_width::contains_rational(types, elem_ty) {
        return Err(TypeLowerError::Issue("tensor_element_rational"));
    }
    if crate::numeric_width::is_unbounded_integer_type(types, elem_ty) {
        return Err(TypeLowerError::Issue(
            crate::numeric_width::TENSOR_ELEMENT_UNBOUNDED_ISSUE,
        ));
    }
    Ok(())
}

pub fn field_element_supported(types: &TypeTable, element: TypeId) -> bool {
    let (_, element) = types.peel_access_marker(element);
    match types.get(element) {
        Type::Alias(_, inner) => field_element_supported(types, *inner),
        // Nullable typed field payloads (`field<D, T ∪ none>`) are admitted for
        // absence-aware query predicates (#4962) when `T` itself is supported.
        Type::Option(inner) => field_element_supported(types, *inner),
        Type::Primitive(Primitive::Bool | Primitive::String) => true,
        Type::Bits(width) => width.bits_u16() <= 64,
        Type::SizedNumeric(
            Primitive::Int,
            radix_types::NumericWidth::SignedBits(width)
            | radix_types::NumericWidth::UnsignedBits(width),
        ) => *width <= 64,
        Type::Complex(_) => matches!(
            types.complex_float_format(element),
            Some(radix_types::FloatFormat::F32 | radix_types::FloatFormat::F64)
        ),
        Type::ModularWord(width) | Type::SaturatingWord(width) => matches!(
            width,
            radix_types::NumericWidth::I8
                | radix_types::NumericWidth::I16
                | radix_types::NumericWidth::I32
                | radix_types::NumericWidth::I64
                | radix_types::NumericWidth::U8
                | radix_types::NumericWidth::U16
                | radix_types::NumericWidth::U32
                | radix_types::NumericWidth::U64
        ),
        Type::RangedInt { width, .. } | Type::WitnessRangedInt { width, .. } => matches!(
            width,
            radix_types::NumericWidth::I32
                | radix_types::NumericWidth::I64
                | radix_types::NumericWidth::U8
                | radix_types::NumericWidth::U32
                | radix_types::NumericWidth::U64
        ),
        Type::PolicyFloat(radix_types::FloatPolicy::Trapping, radix_types::NumericWidth::F32) => {
            true
        }
        // Finite mapping specs are registered during typecheck, after type lowering;
        // bounded mapping-point admission is enforced there (`#4444`).
        Type::Point(_) => true,
        _ => crate::numeric_width::is_tensor_numeric_element(types, element),
    }
}

pub fn field_domain_supported(space: &radix_syntax::SpaceExpr) -> bool {
    match &space.kind {
        radix_syntax::SpaceExprKind::Named(_) => true,
        radix_syntax::SpaceExprKind::Paren(inner)
        | radix_syntax::SpaceExprKind::Specialize { base: inner, .. } => {
            field_domain_supported(inner)
        }
        _ => false,
    }
}

/// Whether an interned index is static enough to appear in a parameterized binary float format.
fn is_static_param_float_index(types: &TypeTable, id: radix_types::IndexId) -> bool {
    match types.get_index(id) {
        IndexExpr::Literal(_) | IndexExpr::Param(_) => true,
        IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
            is_static_param_float_index(types, *base)
        }
        IndexExpr::Divide { numerator, .. } => is_static_param_float_index(types, *numerator),
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            is_static_param_float_index(types, *lhs) && is_static_param_float_index(types, *rhs)
        }
        IndexExpr::Runtime(_)
        | IndexExpr::Tuple(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => false,
    }
}

/// Validate an integer extent and intern its concrete integer type, when known.
///
/// A static symbolic index returns `None` until the symbolic integer type is available.
/// The index must belong to `types`.
pub fn validate_param_int_indices(
    width: radix_types::IndexId,
    signed: bool,
    types: &mut TypeTable,
) -> Result<Option<TypeId>, &'static str> {
    let width = radix_types::NumericWidth::parameterized_integer_index(width, signed, types)
        .map_err(WidthLowerIssue::issue)?;
    Ok(width.map(|width| types.sized_numeric(Primitive::Int, width)))
}

/// Validate a raw-bits extent (`bits[W]`) and intern its concrete `Type::Bits`, when known.
/// A static symbolic extent returns `Ok(None)` so callers intern `Type::SymbolicBits`.
pub fn validate_param_bits_indices(
    width: radix_types::IndexId,
    types: &mut TypeTable,
) -> Result<Option<TypeId>, &'static str> {
    let width = radix_types::BitsWidth::parameterized_bits_index(width, types)
        .map_err(WidthLowerIssue::issue)?;
    Ok(width.map(|width| types.bits(width)))
}

/// Validate and lower `decimal[S]` or `decimal[W, S]` into `Some(Type::SizedNumeric)` when
/// concrete, or `None` when symbolic over `size` parameters.
pub fn validate_param_decimal_indices(
    width: radix_types::IndexId,
    scale: radix_types::IndexId,
    types: &mut TypeTable,
) -> Result<Option<TypeId>, &'static str> {
    let resolved = radix_types::NumericWidth::parameterized_decimal_indices(width, scale, types)
        .map_err(WidthLowerIssue::issue)?;
    Ok(resolved.map(|width| types.sized_numeric(Primitive::Int, width)))
}

/// Validate and lower `float[E, M]` or `float[S, E, M]` into `Type::SizedNumeric` (when
/// concrete) or `Type::SymbolicFloat` (when symbolic over `size` parameters).
pub fn validate_param_float_indices(
    sign: radix_types::IndexId,
    exp: radix_types::IndexId,
    mant: radix_types::IndexId,
    types: &mut TypeTable,
) -> Result<TypeId, &'static str> {
    if !is_static_param_float_index(types, sign)
        || !is_static_param_float_index(types, exp)
        || !is_static_param_float_index(types, mant)
    {
        return Err(WidthLowerIssue::PARAM_FLOAT_EXTENT_NOT_STATIC);
    }
    let sign_lit = match types.get_index(sign) {
        IndexExpr::Literal(v) => Some(*v),
        _ => None,
    };
    let exp_lit = match types.get_index(exp) {
        IndexExpr::Literal(v) => Some(*v),
        _ => None,
    };
    let mant_lit = match types.get_index(mant) {
        IndexExpr::Literal(v) => Some(*v),
        _ => None,
    };
    if let Some(s) = sign_lit
        && s > 1
    {
        return Err(WidthLowerIssue::PARAM_FLOAT_INVALID_FORMAT);
    }
    if let Some(e) = exp_lit
        && (e < 1 || e > u64::from(radix_types::FloatFormat::MAX_EXP_BITS))
    {
        return Err(WidthLowerIssue::PARAM_FLOAT_INVALID_FORMAT);
    }
    if let Some(m) = mant_lit
        && m > u64::from(radix_types::FloatFormat::MAX_MANT_BITS)
    {
        return Err(WidthLowerIssue::PARAM_FLOAT_INVALID_FORMAT);
    }
    if let (Some(s), Some(e), Some(m)) = (sign_lit, exp_lit, mant_lit) {
        let signed = s == 1;
        let (Ok(exp_bits), Ok(mant_bits)) = (u8::try_from(e), u8::try_from(m)) else {
            return Err(WidthLowerIssue::PARAM_FLOAT_INVALID_FORMAT);
        };
        let width = radix_types::NumericWidth::float_bits(signed, exp_bits, mant_bits)
            .ok_or(WidthLowerIssue::PARAM_FLOAT_INVALID_FORMAT)?;
        return Ok(types.sized_numeric(Primitive::Float, width));
    }
    if let (Some(e), Some(m)) = (exp_lit, mant_lit)
        && m >= 1
        && e < 2
    {
        return Err(WidthLowerIssue::PARAM_FLOAT_INVALID_FORMAT);
    }
    Ok(types.symbolic_float(sign, exp, mant))
}

/// Lower and validate an integer extent without admitting the type expression yet.
#[doc(hidden)]
pub fn lower_param_int_type_expr(
    width: &ShapeExpr,
    signed: bool,
    resolver: &Resolver,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    let width =
        crate::lower_figura_expr(width, resolver, types).map_err(type_lower_error_from_message)?;
    match validate_param_int_indices(width, signed, types).map_err(TypeLowerError::Issue)? {
        Some(ty) => Ok(ty),
        None if signed => Ok(types.symbolic_signed(width)),
        None => Ok(types.symbolic_unsigned(width)),
    }
}

/// Lower and validate a parameterized raw-bits extent (`bits[W]`).
fn lower_param_bits_type_expr(
    width: &ShapeExpr,
    resolver: &Resolver,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    let width =
        crate::lower_figura_expr(width, resolver, types).map_err(type_lower_error_from_message)?;
    match validate_param_bits_indices(width, types).map_err(TypeLowerError::Issue)? {
        Some(ty) => Ok(ty),
        None => Ok(types.symbolic_bits(width)),
    }
}

/// Lower `words[N]` (`verba[N]`) into `bits[32 * N]` (concrete or symbolic).
fn lower_param_words_type_expr(
    count: &ShapeExpr,
    resolver: &Resolver,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    let count =
        crate::lower_figura_expr(count, resolver, types).map_err(type_lower_error_from_message)?;
    if !radix_types::numeric_width::is_static_extent_index(count, types) {
        return Err(TypeLowerError::Issue(
            WidthLowerIssue::PARAM_WORDS_EXTENT_NOT_STATIC,
        ));
    }
    match radix_types::evaluate_index_dimension(count, types) {
        Ok(Some(n)) => {
            let Some(width) = radix_types::BitsWidth::from_word_count(n) else {
                return Err(TypeLowerError::CountRange {
                    issue: "words_count_out_of_range",
                    count: n,
                });
            };
            Ok(types.bits(width))
        }
        Ok(None) => {
            let scaled = radix_types::scale_index(types, count, 32).map_err(|_| {
                TypeLowerError::CountRange {
                    issue: "words_count_out_of_range",
                    count: 0,
                }
            })?;
            Ok(types.symbolic_bits(scaled))
        }
        Err(_) => Err(TypeLowerError::CountRange {
            issue: "words_count_out_of_range",
            count: 0,
        }),
    }
}

/// Lower `pages[N]` (`paginae[N]`) into `Type::Pages` (`1..=65535` or symbolic).
fn lower_param_pages_type_expr(
    count: &ShapeExpr,
    resolver: &Resolver,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    let count =
        crate::lower_figura_expr(count, resolver, types).map_err(type_lower_error_from_message)?;
    if !radix_types::numeric_width::is_static_extent_index(count, types) {
        return Err(TypeLowerError::Issue(
            WidthLowerIssue::PARAM_PAGES_EXTENT_NOT_STATIC,
        ));
    }
    match radix_types::evaluate_index_dimension(count, types) {
        Ok(Some(n)) => {
            if n == 0 || n > radix_types::numeric_width::MAX_PAGES_COUNT {
                return Err(TypeLowerError::CountRange {
                    issue: "pages_count_out_of_range",
                    count: n,
                });
            }
            let lit = types.intern_index(IndexExpr::Literal(n));
            Ok(types.pages(lit))
        }
        Ok(None) => Ok(types.pages(count)),
        Err(_) => Err(TypeLowerError::CountRange {
            issue: "pages_count_out_of_range",
            count: 0,
        }),
    }
}

fn lower_param_float_type_expr(
    sign: Option<&radix_syntax::ShapeExpr>,
    exp: &radix_syntax::ShapeExpr,
    mant: &radix_syntax::ShapeExpr,
    _span: radix_lexer::Span,
    resolver: &Resolver,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    let sign_id = match sign {
        Some(dim) => {
            crate::lower_figura_expr(dim, resolver, types).map_err(type_lower_error_from_message)?
        }
        None => types.intern_index(IndexExpr::Literal(1)),
    };
    let exp_id =
        crate::lower_figura_expr(exp, resolver, types).map_err(type_lower_error_from_message)?;
    let mant_id =
        crate::lower_figura_expr(mant, resolver, types).map_err(type_lower_error_from_message)?;
    validate_param_float_indices(sign_id, exp_id, mant_id, types).map_err(TypeLowerError::Issue)
}

fn lower_param_decimal_type_expr(
    width: Option<&ShapeExpr>,
    scale: &ShapeExpr,
    resolver: &Resolver,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    let width_id = match width {
        Some(dim) => {
            crate::lower_figura_expr(dim, resolver, types).map_err(type_lower_error_from_message)?
        }
        None => types.intern_index(IndexExpr::Literal(64)),
    };
    let scale_id =
        crate::lower_figura_expr(scale, resolver, types).map_err(type_lower_error_from_message)?;
    match validate_param_decimal_indices(width_id, scale_id, types)
        .map_err(TypeLowerError::Issue)?
    {
        Some(ty) => Ok(ty),
        None => Ok(types.symbolic_decimal(width_id, scale_id)),
    }
}

/// Lower a tensor's element and extent into the shared type/index arenas.
///
/// Unbounded integer elements are rejected before shape lowering. Shape errors
/// retain their structured issue/reason through the shared-message adapter.
fn lower_tensor_type_expr(
    elem: &TypeExpr,
    figura: &radix_syntax::ShapeExpr,
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    let elem_ty = lower_type_expr(elem, resolver, interner, types)?;
    reject_unbounded_element(types, elem_ty)?;
    let shape =
        crate::lower_figura_expr(figura, resolver, types).map_err(type_lower_error_from_message)?;
    Ok(types.tensor_with_shape(elem_ty, shape))
}

/// Lower a vector element and a single lane-count extent.
///
/// Rejects unbounded integers and delegates width-form validation to the shared
/// vector helper; this does not independently prove target-specific vector support.
fn lower_vector_type_expr(
    elem: &TypeExpr,
    width: &ShapeExpr,
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    let elem_ty = lower_type_expr(elem, resolver, interner, types)?;
    reject_unbounded_element(types, elem_ty)?;
    let width_id = crate::lower_vector_width_expr(width, resolver, types)
        .map_err(|error| type_lower_error_from_message(error.message))?;
    Ok(types.vector_with_width(elem_ty, width_id))
}

/// Lower a matrix element and its two-dimensional shape through the shared helper.
///
/// Unbounded integer elements and invalid shape forms are reported as type-lowering
/// errors; partial element/index internings are not rolled back.
fn lower_matrix_type_expr(
    elem: &TypeExpr,
    shape: &ShapeExpr,
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    let elem_ty = lower_type_expr(elem, resolver, interner, types)?;
    reject_unbounded_element(types, elem_ty)?;
    let shape_id = crate::lower_matrix_shape_expr(shape, resolver, types)
        .map_err(type_lower_error_from_message)?;
    Ok(types.matrix_with_shape(elem_ty, shape_id))
}

/// Lower a sparse tensor with a fixed-width numeric element and a resolved extent.
///
/// Unlike the general tensor helper, this path explicitly checks numeric element
/// membership in addition to rejecting unbounded integers.
fn lower_sparsa_type_expr(
    elem: &TypeExpr,
    figura: &radix_syntax::ShapeExpr,
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    let elem_ty = lower_type_expr(elem, resolver, interner, types)?;
    reject_unbounded_element(types, elem_ty)?;
    if !crate::numeric_width::is_tensor_numeric_element(types, elem_ty) {
        return Err(TypeLowerError::Issue(ISSUE_SPARSA_ELEMENT_NON_NUMERIC));
    }
    let shape =
        crate::lower_figura_expr(figura, resolver, types).map_err(type_lower_error_from_message)?;
    Ok(types.sparsa_with_shape(elem_ty, shape))
}

/// Intern an atomic only when the lowered element passes the shared atomic predicate.
///
/// An element lowering failure propagates unchanged; a disallowed element gets
/// the atomic-element issue rather than a generic unknown-type error.
fn lower_atomic_type_expr(
    elem: &TypeExpr,
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    let elem_ty = lower_type_expr(elem, resolver, interner, types)?;
    if !crate::is_atomic_element_type(types, elem_ty) {
        return Err(TypeLowerError::Issue(ISSUE_ATOMIC_ELEMENT));
    }
    Ok(types.atomic(elem_ty))
}

/// Lower an exported imported type, optionally retaining written applied arguments.
///
/// Requires a parser-shaped path with at least two segments; an empty path returns
/// an issue, while a singleton violates the middle-segment slicing precondition.
/// As in the lexical checker, middle names are checked as module bindings and the
/// first/last pair selects the imported type. No external module is loaded, and
/// this immutable-resolver helper does not itself mark the namespace used.
fn lower_qualified_type(
    path: &[radix_syntax::Ident],
    params: &[GenericArgExpr],
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    let Some((namespace, type_name)) = path.first().zip(path.last()) else {
        return Err(TypeLowerError::Issue(ISSUE_EMPTY_QUALIFIED_TYPE_PATH));
    };
    // Middle segments (indices 1..len-1) must be Module-kind bindings, not
    // just successful lookups.
    for segment in &path[1..path.len().saturating_sub(1)] {
        let Some(def_id) = resolver.lookup(segment.name) else {
            return Err(TypeLowerError::Issue(ISSUE_UNKNOWN_NAMESPACE));
        };
        if !matches!(
            resolver.get_symbol(def_id).map(|symbol| symbol.kind),
            Some(SymbolKind::Module)
        ) {
            return Err(TypeLowerError::Issue(
                ISSUE_QUALIFIED_TYPE_MIDDLE_NOT_NAMESPACE,
            ));
        }
    }
    let Some(namespace_def_id) = resolver.lookup(namespace.name) else {
        return Err(TypeLowerError::Issue(ISSUE_UNKNOWN_NAMESPACE));
    };
    if !matches!(
        resolver
            .get_symbol(namespace_def_id)
            .map(|symbol| symbol.kind),
        Some(SymbolKind::Module)
    ) {
        return Err(TypeLowerError::Issue(
            ISSUE_QUALIFIED_TYPE_PREFIX_NOT_NAMESPACE,
        ));
    }
    if !resolver.namespace_exports_member(namespace.name, type_name.name) {
        if let Some(issue) =
            resolver.namespace_member_rejection_issue(namespace.name, type_name.name)
        {
            return Err(TypeLowerError::Issue(issue));
        }
        return Err(TypeLowerError::Issue(ISSUE_QUALIFIED_TYPE_NOT_EXPORTED));
    }
    if let Some(type_id) = resolver.namespace_file_type(namespace.name, type_name.name) {
        if params.is_empty() {
            return Ok(type_id);
        }
        let args = params
            .iter()
            .map(|param| lower_applied_arg(param, resolver, interner, types))
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(types.intern(Type::Applied(type_id, args)));
    }
    Err(TypeLowerError::Issue(ISSUE_UNKNOWN_QUALIFIED_TYPE))
}
