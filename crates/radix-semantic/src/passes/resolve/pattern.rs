//! `discerne` and closed-set pattern resolution before HIR lowering.
//!
//! This submodule checks pattern heads, variant paths, closed-set literal refusals,
//! and explicit arm bindings while assembling closed-set member hints for diagnostics.
//! Exhaustiveness, type compatibility, and common-binding checks across `or`
//! alternatives remain in HIR lowering and later semantic passes.

use crate::{
    BareVariantLookup, QualifiedVariantPathLookup, Resolver, ScopeKind, SemanticError,
    SemanticErrorKind, SymbolKind,
};
use radix_hir::DefId;
use radix_lexer::Interner;
use radix_syntax::{MatchStmt, Pattern, PatternBind, TypeExprKind};

use super::expr::{resolve_expr, resolve_variant_ident};
use super::stmt::{define_symbol, parent_variant_names, resolve_if_body, subject_member_set};
use super::suggestions::{edit_distance, name_suggestion_distance_threshold, name_suggestion_key};

/// Resolve subjects before creating the match and per-arm binding scopes.
///
/// Member sets are diagnostic hints derived before arm bindings can shadow subject
/// names. Each arm owns its bindings; the default has no pattern bindings. Subject
/// and pattern type compatibility is deferred to HIR lowering/typecheck.
pub(super) fn resolve_discerne(
    resolver: &mut Resolver,
    interner: &Interner,
    stmt: &MatchStmt,
    errors: &mut Vec<SemanticError>,
) {
    // Compile-time policy dispatch (`discerne P { casu a { ... } }`): bare `via`
    // policy parameter subject and bare domain-member patterns are validated by
    // lowering, typecheck, and exhaustiveness rather than runtime value/variant
    // lookup. Arm bodies still resolve in isolated block scopes.
    let is_policy_dispatch = matches!(
        stmt.subjects.as_slice(),
        [subject]
            if matches!(
                &subject.kind,
                radix_syntax::ExprKind::Ident(ident)
                    if resolver
                        .lookup(ident.name)
                        .and_then(|def_id| resolver.get_symbol(def_id))
                        .is_some_and(|symbol| symbol.kind == SymbolKind::PolicyParam)
            )
    );
    if is_policy_dispatch {
        resolver.enter_scope(ScopeKind::Match);
        for arm in &stmt.arms {
            resolver.enter_scope(ScopeKind::Block);
            resolve_if_body(resolver, interner, &arm.body, errors);
            resolver.exit_scope();
        }
        if let Some(default) = &stmt.default {
            resolve_if_body(resolver, interner, &default.body, errors);
        }
        resolver.exit_scope();
        return;
    }

    for subject in &stmt.subjects {
        resolve_expr(resolver, interner, subject, errors);
    }

    let member_sets = discerne_member_sets(resolver, interner, stmt);
    resolver.enter_scope(ScopeKind::Match);
    for arm in &stmt.arms {
        resolver.enter_scope(ScopeKind::Block);
        for (position, pattern) in arm.patterns.iter().enumerate() {
            let members = member_sets.get(position).map_or(&[][..], Vec::as_slice);
            resolve_pattern(resolver, interner, pattern, members, errors);
        }
        resolve_if_body(resolver, interner, &arm.body, errors);
        resolver.exit_scope();
    }
    if let Some(default) = &stmt.default {
        resolve_if_body(resolver, interner, &default.body, errors);
    }
    resolver.exit_scope();
}

/// Report an open-set literal pattern where `discerne` expects closed-set matching.
///
/// The structured issue identifies the literal-pattern category without embedding
/// localized prose; boolean and absent literals are handled separately by the caller.
fn push_closed_set_refusal(span: radix_lexer::Span, errors: &mut Vec<SemanticError>) {
    errors.push(
        SemanticError::from_id(
            radix_diagnostics::DiagnosticId::MatchLiteralArmNotInClosedSet,
            SemanticErrorKind::TypeMismatch,
            span,
        )
        .with_arg("pattern", "literal"),
    );
}

/// Parent definition of the closed set one arm pattern names a member of.
///
/// Bare names must resolve unambiguously to a variant. For a path, an existing
/// enum parent is enough even if the terminal spelling is wrong; otherwise the
/// terminal name is tried as a bare variant. The first informative alternative
/// supplies the parent for an `Or` pattern. This is diagnostic context, not a
/// proof that the pattern belongs to the subject's eventual analyzed type.
fn pattern_member_parent(
    resolver: &Resolver,
    pattern: &Pattern,
    parents: &handroll::FxHashMap<DefId, DefId>,
) -> Option<DefId> {
    let bare_parent = |name: radix_lexer::Symbol| match resolver.lookup_variant_bare(name) {
        BareVariantLookup::Single(variant) => parents.get(&variant).copied(),
        BareVariantLookup::Ambiguous { .. } | BareVariantLookup::None => None,
    };
    match pattern {
        Pattern::Ident(ident, _) => bare_parent(ident.name),
        Pattern::Type(ty, _) => match &ty.kind {
            TypeExprKind::Named(ident, params) if params.is_empty() => bare_parent(ident.name),
            _ => None,
        },
        Pattern::Path(path) => match path.segments.as_slice() {
            [.., parent, _] => resolver
                .lookup(parent.name)
                .filter(|def| {
                    resolver
                        .get_symbol(*def)
                        .is_some_and(|symbol| symbol.kind == SymbolKind::Enum)
                })
                .or_else(|| bare_parent(path.segments.last()?.name)),
            _ => None,
        },
        Pattern::Or(alternatives) => alternatives
            .iter()
            .find_map(|alternative| pattern_member_parent(resolver, alternative, parents)),
        Pattern::Wildcard(_) | Pattern::Literal(..) | Pattern::NegatedLiteral(..) => None,
    }
}

/// Member names used for diagnostics at each subject position of a `discerne`.
///
/// Resolution runs before value types are known. A binding with a recorded union or
/// enum/discretio annotation supplies the set (see [`Resolver::subject_member_set`]);
/// otherwise the first variant parent inferable from that position's arm patterns wins.
/// Annotation spellings retain source order; parent variants are ordered by definition ID.
/// A position with neither source yields an empty list. This is not membership validation:
/// different arms can still name incompatible parents, which later phases must diagnose.
fn discerne_member_sets(
    resolver: &Resolver,
    interner: &Interner,
    stmt: &MatchStmt,
) -> Vec<Vec<String>> {
    let parents: handroll::FxHashMap<DefId, DefId> =
        resolver.variant_parents_all().into_iter().collect();
    (0..stmt.subjects.len())
        .map(|position| {
            if let Some(members) = stmt
                .subjects
                .get(position)
                .and_then(|subject| subject_member_set(resolver, subject))
            {
                return members;
            }
            let parent = stmt
                .arms
                .iter()
                .filter_map(|arm| arm.patterns.get(position))
                .find_map(|pattern| pattern_member_parent(resolver, pattern, &parents));
            let Some(parent) = parent else {
                return Vec::new();
            };
            parent_variant_names(resolver, interner, parent).unwrap_or_default()
        })
        .collect()
}

/// Borrow the nearest sufficiently close member spelling, or `None` for no match.
///
/// Comparison uses the same diagnostic-only Unicode fold and candidate-length threshold
/// as value-name suggestions. Ties use the original spelling, not declaration order;
/// the chosen name remains advisory and is never installed in the arm scope.
fn nearest_member<'a>(spelling: &str, members: &'a [String]) -> Option<&'a str> {
    let folded = name_suggestion_key(spelling);
    members
        .iter()
        .filter_map(|member| {
            let candidate = name_suggestion_key(member);
            let distance = edit_distance(&folded, &candidate);
            (distance <= name_suggestion_distance_threshold(&candidate))
                .then_some((distance, member.as_str()))
        })
        .min()
        .map(|(_, member)| member)
}

/// Attach the matched set's members and the nearest member spelling to a
/// member-miss diagnostic; a set with no spellable members stays bare.
fn with_member_suggestion(
    mut error: SemanticError,
    interner: &Interner,
    ident: &radix_syntax::Ident,
    members: &[String],
) -> SemanticError {
    if !members.is_empty() {
        error = error.with_arg("members", members.join(", "));
        let spelling = interner.resolve(ident.name);
        if let Some(suggestion) = nearest_member(spelling, members) {
            error = error.with_arg("suggestion", suggestion.to_owned());
        }
    }
    error
}

/// An arm name that is not a member of the matched set.
///
/// `discerne` discriminates a closed set, so a bare arm name is a member or an
/// error; it never binds. `_` and the default arm are the only catch-alls.
fn arm_not_member_error(
    interner: &Interner,
    ident: &radix_syntax::Ident,
    members: &[String],
) -> SemanticError {
    let spelling = interner.resolve(ident.name);
    let error = SemanticError::from_id(
        radix_diagnostics::DiagnosticId::MatchArmNotMember,
        SemanticErrorKind::TypeMismatch,
        ident.span,
    )
    .with_arg("name", spelling.to_owned());
    with_member_suggestion(error, interner, ident, members)
}

/// An `elige` case name that resolves to nothing while the subject's
/// annotation names a closed set.
///
/// `elige` cases are value expressions; over a known enum or union annotation
/// an unresolved bare name is a misspelled member rather than an open-set
/// value, so the diagnostic carries the member list and nearest spelling.
pub(super) fn elige_case_not_member_error(
    interner: &Interner,
    ident: &radix_syntax::Ident,
    members: &[String],
) -> SemanticError {
    let error = SemanticError::from_id(
        radix_diagnostics::DiagnosticId::UnknownVariant,
        SemanticErrorKind::VariableUndefined,
        ident.span,
    );
    with_member_suggestion(error, interner, ident, members)
}

/// Check one arm pattern and introduce only its explicit value bindings.
///
/// `members` supplies diagnostic spellings; an empty slice means no known set, not
/// an empty subject type. Bare member names never become implicit catch-all locals.
/// Type patterns only contribute their optional binding here; their type syntax is
/// left to lowering. Alternative patterns isolate noncanonical bindings in child
/// scopes so duplicate checks do not mistake equivalent alternatives for redeclarations.
fn resolve_pattern(
    resolver: &mut Resolver,
    interner: &Interner,
    pattern: &Pattern,
    members: &[String],
    errors: &mut Vec<SemanticError>,
) {
    match pattern {
        Pattern::Wildcard(_) => {}
        // `discerne` matches a closed set (union members, enum variants). The
        // two-valued `bivalens` literals and the absent literal discriminate a
        // closed set; any other literal is a value test over an open set and
        // belongs to `elige`. `elige` has its own
        // statement and never reaches this resolver arm.
        Pattern::Literal(literal, span) => {
            if !matches!(
                literal,
                radix_syntax::Literal::Bool(_) | radix_syntax::Literal::Nil
            ) {
                push_closed_set_refusal(*span, errors);
            }
        }
        Pattern::NegatedLiteral(_, span) => push_closed_set_refusal(*span, errors),
        Pattern::Type(_ty, bind) => {
            // The type pattern is classified before resolution. Only its
            // optional value binding enters the arm scope; the type name and
            // its width/shape arguments are not locals and therefore must not
            // be shadowed into one.
            resolve_pattern_bind(resolver, interner, bind.as_ref(), errors);
        }
        Pattern::Ident(ident, bind) => {
            resolve_ident_pattern(resolver, interner, ident, bind.as_ref(), members, errors);
        }
        Pattern::Or(alternatives) => {
            resolve_or_pattern(resolver, interner, alternatives, members, errors);
        }
        Pattern::Path(path) => resolve_path_pattern(resolver, interner, path, errors),
    }
}

/// Resolve a bare identifier pattern as a variant or type member and install its binding.
fn resolve_ident_pattern(
    resolver: &mut Resolver,
    interner: &Interner,
    ident: &radix_syntax::Ident,
    bind: Option<&PatternBind>,
    members: &[String],
    errors: &mut Vec<SemanticError>,
) {
    // A bare arm name is a member of the matched set, never a
    // binding. A name that two or more unions define is an ambiguous
    // variant pattern. A name that exactly one union defines is a
    // variant constructor pattern (lowering owns the variant shape),
    // so it defines no local: the same variant may appear in several
    // subject positions of one multi-subject arm without a duplicate
    // definition. A name that resolves as a type is classified at
    // lowering as a type pattern. Anything else is not a member and
    // is an error; `_` and the default arm are the only catch-alls.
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
            let names_type = resolver.lookup_type(ident.name).is_some()
                || resolver.lookup_selective_import_type(ident.name).is_some();
            let names_variant = resolver.lookup(ident.name).is_some_and(|def| {
                resolver
                    .get_symbol(def)
                    .is_some_and(|symbol| symbol.kind == SymbolKind::Variant)
            });
            if !names_type && !names_variant {
                errors.push(arm_not_member_error(interner, ident, members));
            }
        }
    }
    resolve_pattern_bind(resolver, interner, bind, errors);
}

/// Resolve an `or` pattern, isolating non-first alternatives in child scopes.
fn resolve_or_pattern(
    resolver: &mut Resolver,
    interner: &Interner,
    alternatives: &[Pattern],
    members: &[String],
    errors: &mut Vec<SemanticError>,
) {
    let Some((first, rest)) = alternatives.split_first() else {
        return;
    };
    resolve_pattern(resolver, interner, first, members, errors);
    for alternative in rest {
        // Alternative-only bindings must not collide with the arm's
        // canonical first-alternative bindings. Lowering/typecheck
        // compare the alternatives and expose the common environment.
        resolver.enter_scope(ScopeKind::Match);
        resolve_pattern(resolver, interner, alternative, members, errors);
        resolver.exit_scope();
    }
}

/// Resolve a path pattern's qualifier/variant segments and optional payload binding.
fn resolve_path_pattern(
    resolver: &mut Resolver,
    interner: &Interner,
    path: &radix_syntax::PathPattern,
    errors: &mut Vec<SemanticError>,
) {
    let segments = path.segments.as_slice();
    match segments {
        [.., _, last] if segments.len() >= 3 => {
            resolve_deep_qualified_variant_path(resolver, segments, last, errors);
        }
        [.., parent, last] => {
            resolve_two_segment_variant_path(resolver, segments, parent, last, errors);
        }
        [last] => resolve_variant_ident(resolver, last, errors),
        [] => {}
    }
    resolve_pattern_bind(resolver, interner, path.bind.as_ref(), errors);
}

/// Resolve a three-or-more segment qualified variant path without falling back to local enums.
pub(super) fn resolve_deep_qualified_variant_path(
    resolver: &Resolver,
    segments: &[radix_syntax::Ident],
    last: &radix_syntax::Ident,
    errors: &mut Vec<SemanticError>,
) {
    // A path with leading path segments must resolve the leading path as a real
    // qualifier before the penultimate segment can name the parent enum/union —
    // a pattern like `casu missing.A.X { }` must never silently bind local `A.X`.
    let symbols: Vec<radix_lexer::Symbol> = segments.iter().map(|ident| ident.name).collect();
    match resolver.qualified_variant_path(&symbols) {
        QualifiedVariantPathLookup::Variant(_) => {}
        QualifiedVariantPathLookup::UnknownVariant | QualifiedVariantPathLookup::NotQualified => {
            errors.push(SemanticError::from_id(
                radix_diagnostics::DiagnosticId::UnknownVariant,
                SemanticErrorKind::VariableUndefined,
                last.span,
            ));
        }
    }
}

/// Resolve a two-segment `Parent.Member` variant path against a local enum or imported parent.
pub(super) fn resolve_two_segment_variant_path(
    resolver: &mut Resolver,
    segments: &[radix_syntax::Ident],
    parent: &radix_syntax::Ident,
    last: &radix_syntax::Ident,
    errors: &mut Vec<SemanticError>,
) {
    let parent_enum = resolver.lookup(parent.name).and_then(|parent_def| {
        resolver
            .get_symbol(parent_def)
            .filter(|symbol| symbol.kind == SymbolKind::Enum)
            .map(|_| parent_def)
    });
    if let Some(parent_enum) = parent_enum {
        if resolver.variant_child(parent_enum, last.name).is_none() {
            report_non_variant_suffix(resolver, last, errors);
        }
    } else {
        resolve_variant_path_without_enum_parent(resolver, segments, last, errors);
    }
}

/// Resolve a qualified variant path whose penultimate segment is not an enum binding.
///
/// A recognized imported parent takes precedence over bare-variant lookup: imported unions
/// may share a terminal spelling without making a qualified reference ambiguous. A miss
/// beneath a recognized parent fails closed rather than selecting another union's variant.
/// For an unrecognized qualification, a two-segment imported type is accepted as a type
/// pattern; otherwise only the terminal name is checked by `resolve_variant_ident`. The
/// callers reject unrecognized paths of three or more segments before reaching this helper.
pub(super) fn resolve_variant_path_without_enum_parent(
    resolver: &mut Resolver,
    segments: &[radix_syntax::Ident],
    last: &radix_syntax::Ident,
    errors: &mut Vec<SemanticError>,
) {
    let symbols: Vec<radix_lexer::Symbol> = segments.iter().map(|ident| ident.name).collect();
    match resolver.qualified_variant_path(&symbols) {
        QualifiedVariantPathLookup::Variant(_) => {}
        QualifiedVariantPathLookup::UnknownVariant => {
            errors.push(SemanticError::from_id(
                radix_diagnostics::DiagnosticId::UnknownVariant,
                SemanticErrorKind::VariableUndefined,
                last.span,
            ));
        }
        QualifiedVariantPathLookup::NotQualified => {
            // A two-segment path naming an imported type (`geo.Circle`) is a
            // type pattern, not a variant reference: skip the
            // bare-variant resolution exactly as an authored type pattern
            // resolves. A namespace member that is not a type keeps the
            // bare-variant resolution, so unknown members still fail closed.
            if segments.len() == 2
                && resolver
                    .namespace_file_type(segments[0].name, last.name)
                    .is_some()
            {
                return;
            }
            resolve_variant_ident(resolver, last, errors);
        }
    }
}

/// Report the diagnostic for a suffix that names no variant of its known
/// enum/union parent.
///
/// A known non-variant name is `name_not_variant`; a multi-union bare name is
/// an explicit ambiguity; anything else is an unknown variant.
pub(super) fn report_non_variant_suffix(
    resolver: &Resolver,
    suffix: &radix_syntax::Ident,
    errors: &mut Vec<SemanticError>,
) {
    match resolver.lookup(suffix.name) {
        Some(_) => {
            errors.push(SemanticError::from_id(
                radix_diagnostics::DiagnosticId::NameNotVariant,
                SemanticErrorKind::VariableUndefined,
                suffix.span,
            ));
        }
        None => match resolver.lookup_variant_bare(suffix.name) {
            BareVariantLookup::Ambiguous { .. } => {
                errors.push(SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::VariantAmbiguous,
                    SemanticErrorKind::VariableUndefined,
                    suffix.span,
                ));
            }
            BareVariantLookup::Single(_) | BareVariantLookup::None => {
                errors.push(SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::UnknownVariant,
                    SemanticErrorKind::VariableUndefined,
                    suffix.span,
                ));
            }
        },
    }
}

/// Introduce an optional whole-value alias or explicit payload bindings.
///
/// `None` introduces no names. A whole-value alias is immutable; payload bindings
/// share their written mutability, using a local alias rather than the field name
/// when present. Payload field existence and shape are not checked here.
fn resolve_pattern_bind(
    resolver: &mut Resolver,
    interner: &Interner,
    bind: Option<&PatternBind>,
    errors: &mut Vec<SemanticError>,
) {
    let Some(bind) = bind else {
        return;
    };
    match bind {
        PatternBind::Alias(alias) => {
            define_symbol(
                resolver,
                alias.name,
                alias.span,
                SymbolKind::Local,
                false,
                errors,
            );
        }
        PatternBind::Bindings {
            mutability,
            bindings,
        } => {
            for binding in bindings {
                let name = binding.alias.as_ref().unwrap_or(&binding.name);
                // A `?` payload slot binds nothing and may repeat.
                if interner.resolve(name.name) == "?" {
                    continue;
                }
                define_symbol(
                    resolver,
                    name.name,
                    name.span,
                    SymbolKind::Local,
                    *mutability == radix_syntax::AstMutability::Mutable,
                    errors,
                );
            }
        }
    }
}
