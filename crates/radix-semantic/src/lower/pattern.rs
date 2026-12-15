//! Pattern classification and binding allocation during AST-to-HIR lowering.
//!
//! `stmt.rs` supplies parser patterns for `discerne` arms and literal case values
//! for `elige`. The caller owns arm scopes: binding patterns allocate synthetic
//! `DefId`s and immediately enter names in the lowerer's current scope. Resolver
//! definitions, type handles, and symbols must share the lowerer's arenas. This
//! module does not decide exhaustiveness, scrutinee compatibility, or constructor
//! payload arity; those checks belong to typecheck and later HIR analyses.
//!
//! Bare names are classified as variants, types, or fresh recovery bindings;
//! qualified patterns consult namespace/parent identity before applicable bare
//! fallbacks. The resolver, not this fallback, decides source-name admission.
//! Outputs are `HirPattern` trees, updated local bindings, interned pattern types,
//! and qualified-path presentation witnesses. Matching or-pattern alternatives
//! share the first alternative's binding IDs when their ordered names agree.
//! Type-test candidates remain unresolved until typecheck sees the scrutinee.
//!
//! Invalid shapes append lowering diagnostics and retain a recoverable pattern:
//! for example, refused literals become `Literal(Nil)` and rejected qualified
//! paths become wildcards. Mutable payload bindings are diagnosed but still
//! allocated. Neither a returned pattern nor a placeholder proves validity;
//! the semantic coordinator stops before typecheck on lowering errors. No files
//! are read, no tools run, and no pattern is executed here. Shared literal
//! representation mapping is owned by `literal.rs`, not this policy layer.

use super::Lowerer;
use crate::{IndexExpr, TensorFamilyKind, Type};
use radix_hir::{HirLiteral, HirPattern, HirPatternFamily};
use radix_lexer::Span;
use radix_syntax::{
    AstMutability, Literal, PathPattern, Pattern, PatternBind, TypeExpr, TypeExprKind,
    TypeFormLevel,
};
use radix_types::BuiltinTypeHead;

/// Lower one parser pattern and make its introduced names visible to the arm body.
///
/// The caller must open the arm's local scope before calling and close it after
/// lowering the body; this function does not isolate bindings itself. Variant
/// references retain resolver IDs, while locals use the lowerer's synthetic-ID
/// range. Type-test types are interned in the shared type table. Constructor
/// payload types, arity, and exhaustiveness are not validated here. An empty
/// or-pattern remains `Or([])` for later analysis to reject.
///
/// # Errors
///
/// Appends diagnostics for unsupported binding mutability, invalid type bindings,
/// bad literals, and rejected qualified references, retaining recovery patterns.
/// A returned tree can also defer unresolved variant metadata or or-pattern
/// binding disagreements to typecheck; it is not evidence of successful analysis.
pub fn lower_pattern(lowerer: &mut Lowerer, pattern: &Pattern) -> HirPattern {
    match pattern {
        Pattern::Wildcard(span) => {
            lowerer.current_span = *span;
            HirPattern::Wildcard
        }
        Pattern::Ident(ident, bind) => lower_ident_pattern(lowerer, ident, bind.as_ref()),
        Pattern::Type(ty, bind) => lower_type_pattern(lowerer, ty, bind.as_ref()),
        Pattern::Literal(lit, span) => lower_literal(lowerer, lit, *span),
        Pattern::NegatedLiteral(lit, span) => lower_negated_literal(lowerer, lit, *span),
        Pattern::Or(alternatives) => lower_or_pattern(lowerer, alternatives),
        Pattern::Path(path) => lower_path_pattern(lowerer, path),
    }
}

/// Record the diagnostic for a mutable payload binding.
///
/// Records `mutable_pattern_binding` without discarding names, so lowering the
/// rest of the arm can still resolve them. The diagnostic makes this recovery
/// tree ineligible to continue through the normal analysis pipeline.
fn reject_mutable_pattern_binding(lowerer: &mut Lowerer, mutability: AstMutability) {
    if mutability == AstMutability::Mutable {
        lowerer.error(radix_diagnostics::DiagnosticId::MutablePatternBinding);
    }
}

/// Lower an or-pattern whose alternatives must agree on their bindings.
///
/// When every alternative binds the same names in the same order, all are
/// rewritten onto the first alternative's `DefId`s and that canonical set is
/// bound once, so the arm body sees one identity per name no matter which
/// alternative matched. When they disagree, each alternative keeps its own
/// bindings — all of which were already entered into scope while lowering —
/// and the disagreement itself is left to later analysis to report.
fn lower_or_pattern(lowerer: &mut Lowerer, alternatives: &[Pattern]) -> HirPattern {
    let mut lowered_patterns: Vec<_> = alternatives
        .iter()
        .map(|alternative| lower_pattern(lowerer, alternative))
        .collect();
    let Some(first) = lowered_patterns.first() else {
        return HirPattern::Or(Vec::new());
    };
    // Lowering alternatives eagerly creates different IDs for the same arm-visible
    // names. Reconcile identities only after their ordered binding lists agree;
    // otherwise a positional rewrite could silently join unrelated bindings.
    let canonical = pattern_bindings(first);
    let same_names = lowered_patterns.iter().skip(1).all(|alternative| {
        pattern_bindings(alternative)
            .iter()
            .map(|(_, name)| *name)
            .eq(canonical.iter().map(|(_, name)| *name))
    });
    if same_names {
        for alternative in lowered_patterns.iter_mut().skip(1) {
            for ((from, _), (to, _)) in pattern_bindings(alternative).iter().zip(&canonical) {
                lowerer.resolver.merge_payload_binding_modes(*from, *to);
            }
            rewrite_pattern_bindings(alternative, &canonical);
        }
        // Mutable binders are still rejected during lowering. Report the
        // alternative mismatch here as well, before that rejection stops
        // the pipeline and prevents type checking from observing it.
        if canonical
            .iter()
            .any(|(def_id, _)| lowerer.resolver.payload_binding_modes(*def_id) == (true, true))
        {
            lowerer.error(radix_diagnostics::DiagnosticId::OrPatternBindingMismatch);
        }
        for (def_id, name) in canonical {
            lowerer.bind_local(name, def_id);
        }
    } else if lowered_patterns.iter().any(|alternative| {
        pattern_bindings(alternative)
            .iter()
            .any(|(def_id, _)| lowerer.resolver.mutable_payload_binds().contains(def_id))
    }) {
        // A mutable binding stops the pipeline before the normal name mismatch check.
        lowerer.error(radix_diagnostics::DiagnosticId::OrPatternBindingMismatch);
    }
    HirPattern::Or(lowered_patterns)
}

/// The `(DefId, name)` pairs a pattern binds, in binding order.
fn pattern_bindings(pattern: &HirPattern) -> Vec<(radix_hir::DefId, radix_lexer::Symbol)> {
    let mut bindings = Vec::new();
    collect_pattern_bindings(pattern, &mut bindings);
    bindings
}

/// Pre-order accumulation of every binding position: direct bindings,
/// aliases (the alias first, then the wrapped pattern), type-test bindings,
/// and the children of variant and or-patterns. Names are not deduplicated:
/// positional agreement, including repeated names, drives ID reconciliation.
fn collect_pattern_bindings(
    pattern: &HirPattern,
    bindings: &mut Vec<(radix_hir::DefId, radix_lexer::Symbol)>,
) {
    match pattern {
        HirPattern::Binding(def_id, name) => bindings.push((*def_id, *name)),
        HirPattern::Alias(def_id, name, inner) => {
            bindings.push((*def_id, *name));
            collect_pattern_bindings(inner, bindings);
        }
        HirPattern::TypeTest { binding, .. } | HirPattern::Family { binding, .. } => {
            if let Some((def_id, name)) = binding {
                bindings.push((*def_id, *name));
            }
        }
        HirPattern::Variant(_, patterns) | HirPattern::Or(patterns) => {
            for pattern in patterns {
                collect_pattern_bindings(pattern, bindings);
            }
        }
        HirPattern::Wildcard | HirPattern::Literal(_) | HirPattern::NegatedLiteral(_) => {}
    }
}

/// Replace binding IDs with canonical IDs at the same traversal positions.
///
/// The caller must first establish equal ordered binding-name lists, which also
/// proves that the canonical list has the required length. Names are unchanged.
fn rewrite_pattern_bindings(
    pattern: &mut HirPattern,
    canonical: &[(radix_hir::DefId, radix_lexer::Symbol)],
) {
    let mut index = 0;
    rewrite_pattern_bindings_at(pattern, canonical, &mut index);
}

/// Positional rewrite engine for `rewrite_pattern_bindings`. `index`
/// walks the same pre-order that `collect_pattern_bindings` produces, so
/// the canonical list and the walker agree on binding order by construction.
fn rewrite_pattern_bindings_at(
    pattern: &mut HirPattern,
    canonical: &[(radix_hir::DefId, radix_lexer::Symbol)],
    index: &mut usize,
) {
    match pattern {
        HirPattern::Binding(def_id, _) => {
            *def_id = canonical[*index].0;
            *index += 1;
        }
        HirPattern::Alias(def_id, _, inner) => {
            *def_id = canonical[*index].0;
            *index += 1;
            rewrite_pattern_bindings_at(inner, canonical, index);
        }
        HirPattern::TypeTest { binding, .. } | HirPattern::Family { binding, .. } => {
            if let Some((def_id, _)) = binding {
                *def_id = canonical[*index].0;
                *index += 1;
            }
        }
        HirPattern::Variant(_, patterns) | HirPattern::Or(patterns) => {
            for pattern in patterns {
                rewrite_pattern_bindings_at(pattern, canonical, index);
            }
        }
        HirPattern::Wildcard | HirPattern::Literal(_) | HirPattern::NegatedLiteral(_) => {}
    }
}

/// Lower a type-test pattern: `ty`, `ty as alias`, or `ty { bindings }`.
///
/// The type expression lowers through the ordinary type path, then any
/// top-level capacity hole is normalized by `normalize_pattern_width_hole`.
/// A bare named type that also resolves to exactly one variant carries that
/// variant as `candidate`; typecheck lets the scrutinee decide — a candidate
/// that is a member of the scrutinee's union wins over the named type, and
/// otherwise the named type stays the predicate target. An ambiguous or
/// absent variant lookup leaves the candidate empty.
///
/// Bindings: `as alias` binds the whole matched value under the alias name;
/// a binding list accepts exactly one name (an empty list is refused, extras
/// are refused beyond the first) and binds it to the tested value. For a list,
/// the first field's alias wins over its label. `binding: None` means no value
/// name was requested, or an empty binding list was diagnosed; `candidate: None`
/// means no unambiguous bare variant was found, not a failed type check.
fn lower_type_pattern(
    lowerer: &mut Lowerer,
    ty_expr: &TypeExpr,
    bind: Option<&PatternBind>,
) -> HirPattern {
    lowerer.current_span = ty_expr.span;
    if let TypeExprKind::Named(_, params) = &ty_expr.kind
        && params.is_empty()
    {
        let family = match ty_expr.builtin_head.map(BuiltinTypeHead::from_syntax) {
            Some(BuiltinTypeHead::Record) => Some(HirPatternFamily::Record),
            Some(BuiltinTypeHead::TensorFamily(TensorFamilyKind::Tensor)) => {
                Some(HirPatternFamily::Tensor)
            }
            _ => None,
        };
        if let Some(family) = family {
            return lower_family_pattern(lowerer, family, bind);
        }
    }
    let lowered_ty = lowerer.lower_type(ty_expr);
    let ty = normalize_pattern_width_hole(lowerer, lowered_ty);
    let candidate = match &ty_expr.kind {
        TypeExprKind::Named(ident, params) if params.is_empty() => {
            match lowerer.resolver.lookup_variant_bare(ident.name) {
                crate::BareVariantLookup::Single(def_id) => Some(def_id),
                crate::BareVariantLookup::Ambiguous { .. } | crate::BareVariantLookup::None => None,
            }
        }
        _ => None,
    };
    let binding = match bind {
        None => None,
        Some(PatternBind::Alias(alias)) => {
            let def_id = lowerer.next_def_id();
            lowerer.bind_local(alias.name, def_id);
            lowerer.resolver.record_payload_binding(def_id, false);
            Some((def_id, alias.name))
        }
        Some(PatternBind::Bindings {
            mutability,
            bindings,
        }) => {
            reject_mutable_pattern_binding(lowerer, *mutability);
            let Some(field) = bindings.first() else {
                lowerer.error(radix_diagnostics::DiagnosticId::TypePatternBindingRequired);
                return HirPattern::TypeTest {
                    ty,
                    candidate,
                    binding: None,
                };
            };
            if bindings.len() > 1 {
                lowerer.error(radix_diagnostics::DiagnosticId::TypePatternBindingArity);
            }
            let name = field.alias.as_ref().unwrap_or(&field.name);
            if lowerer.interner.resolve(name.name) == "?" {
                // A `?` slot tests the type and binds nothing.
                None
            } else {
                let def_id = lowerer.next_def_id();
                lowerer.bind_local(name.name, def_id);
                lowerer
                    .resolver
                    .record_payload_binding(def_id, *mutability == AstMutability::Mutable);
                Some((def_id, name.name))
            }
        }
    };
    HirPattern::TypeTest {
        ty,
        candidate,
        binding,
    }
}

/// Lower a bare family pattern without asking ordinary type lowering to instantiate it.
fn lower_family_pattern(
    lowerer: &mut Lowerer,
    family: HirPatternFamily,
    bind: Option<&PatternBind>,
) -> HirPattern {
    let binding = match bind {
        None => None,
        Some(PatternBind::Alias(alias)) => {
            let def_id = lowerer.next_def_id();
            lowerer.bind_local(alias.name, def_id);
            Some((def_id, alias.name))
        }
        Some(PatternBind::Bindings {
            mutability,
            bindings,
        }) => {
            reject_mutable_pattern_binding(lowerer, *mutability);
            let Some(field) = bindings.first() else {
                lowerer.error(radix_diagnostics::DiagnosticId::TypePatternBindingRequired);
                return HirPattern::Family {
                    family,
                    binding: None,
                    resolved: None,
                };
            };
            if bindings.len() > 1 {
                lowerer.error(radix_diagnostics::DiagnosticId::TypePatternBindingArity);
            }
            let name = field.alias.as_ref().unwrap_or(&field.name);
            if lowerer.interner.resolve(name.name) == "?" {
                None
            } else {
                let def_id = lowerer.next_def_id();
                lowerer.bind_local(name.name, def_id);
                Some((def_id, name.name))
            }
        }
    };
    HirPattern::Family {
        family,
        binding,
        resolved: None,
    }
}

/// A capacity hole in a pattern means "any member of this family", not an
/// unresolved type that must be solved by a value witness. Lowering it to the
/// unbounded family keeps the pattern checkable and prevents finalization from
/// reporting an unrelated unsolved-capacity error. Only the outer array, text,
/// ASCII, or byte capacity is widened; nested types and concrete capacities are
/// unchanged. Any replacement type is interned in the lowerer's type table.
fn normalize_pattern_width_hole(lowerer: &mut Lowerer, ty: crate::TypeId) -> crate::TypeId {
    let width_hole =
        |capacity: crate::IndexId| matches!(lowerer.types.get_index(capacity), IndexExpr::Infer(_));
    match lowerer.types.get(ty).clone() {
        Type::BoundedArray { element, capacity } if width_hole(capacity) => {
            lowerer.types.array(element)
        }
        Type::BoundedString { capacity } if width_hole(capacity) => {
            lowerer.types.primitive(crate::Primitive::String)
        }
        Type::BoundedAscii { capacity } if width_hole(capacity) => {
            lowerer.types.primitive(crate::Primitive::Ascii)
        }
        Type::BoundedBytes { capacity } if width_hole(capacity) => {
            lowerer.types.primitive(crate::Primitive::Bytes)
        }
        _ => ty,
    }
}

/// Lower a bare identifier pattern by classification.
///
/// A name the resolver knows as a variant is a constructor pattern; a name
/// that resolves as a type lowers as a type-test pattern (the body comments
/// give the exact lookup order); anything else introduces a fresh binding.
/// The optional bind suffix then wraps that core: `as alias` binds the whole
/// value, and a binding list supplies variant-payload names. An unknown name
/// with a binding list still becomes a `Variant` carrying the new synthetic ID;
/// this helper does not establish that constructor metadata exists. Typecheck
/// diagnoses missing variant metadata. The normal resolver rejects bare names
/// that are not members or types; the fresh-binding fallback is not a separate
/// source-language catch-all rule.
fn lower_ident_pattern(
    lowerer: &mut Lowerer,
    ident: &radix_syntax::Ident,
    bind: Option<&PatternBind>,
) -> HirPattern {
    lowerer.current_span = ident.span;
    // Resolver-level variants take precedence over type tests and new locals.
    // Per-union lookup is needed because variant names are not necessarily in
    // the ordinary scope table. An ambiguous result supplies no candidate here;
    // the normal pipeline relies on resolution to diagnose that ambiguity.
    let known_variant = lowerer
        .resolver
        .lookup(ident.name)
        .filter(|def_id| {
            matches!(
                lowerer
                    .resolver
                    .get_symbol(*def_id)
                    .map(|symbol| symbol.kind),
                Some(crate::SymbolKind::Variant)
            )
        })
        .or_else(|| match lowerer.resolver.lookup_variant_bare(ident.name) {
            crate::BareVariantLookup::Single(def_id) => Some(def_id),
            crate::BareVariantLookup::Ambiguous { .. } | crate::BareVariantLookup::None => None,
        });
    if let Some(def_id) = known_variant {
        return match bind {
            None => HirPattern::Variant(def_id, Vec::new()),
            Some(PatternBind::Alias(alias)) => {
                lower_alias_pattern(lowerer, alias, HirPattern::Variant(def_id, Vec::new()))
            }
            Some(PatternBind::Bindings {
                mutability,
                bindings,
            }) => {
                reject_mutable_pattern_binding(lowerer, *mutability);
                HirPattern::Variant(
                    def_id,
                    lower_pattern_bindings(lowerer, bindings, *mutability),
                )
            }
        };
    }

    // Not a variant: a name that resolves as a type (declared here or
    // selectively imported) lowers as a type pattern — the same
    // classification the parser's file-local prescan applies to local names,
    // so an imported class is matchable exactly like a local one. Genuinely
    // unknown names keep the binding fallthrough.
    if lowerer.resolver.lookup_type(ident.name).is_some()
        || lowerer
            .resolver
            .lookup_selective_import_type(ident.name)
            .is_some()
    {
        let ty_expr = TypeExpr {
            nullable: false,
            mode: None,
            kind: TypeExprKind::Named(ident.clone(), Vec::new()),
            builtin_head: None,
            span: ident.span,
            form: TypeFormLevel::LONG,
            iuncta_label: None,
        };
        return lower_type_pattern(lowerer, &ty_expr, bind);
    }

    let def_id = lowerer.next_def_id();
    lowerer.bind_local(ident.name, def_id);

    match bind {
        None => HirPattern::Binding(def_id, ident.name),
        Some(PatternBind::Alias(alias)) => {
            lower_alias_pattern(lowerer, alias, HirPattern::Binding(def_id, ident.name))
        }
        Some(PatternBind::Bindings {
            mutability,
            bindings,
        }) => {
            reject_mutable_pattern_binding(lowerer, *mutability);
            HirPattern::Variant(
                def_id,
                lower_pattern_bindings(lowerer, bindings, *mutability),
            )
        }
    }
}

/// Resolve a path pattern as a variant reference or a qualified imported type.
///
/// No terminal name enters the local scope merely by appearing in the path.
/// Three or more segments require `qualified_variant_path` to identify a variant;
/// failure records `unknown_variant` and returns a wildcard, without a bare-name
/// fallback. For two segments, a visible enum child wins. Otherwise the shared
/// qualified lookup is consulted, but currently returns `NotQualified` for paths
/// this short; the namespace's imported-type lookup can then select a type test.
/// That path lowers through `lower_type_pattern`, including any binding suffix.
///
/// When no child or imported type is selected, or the path has one segment,
/// ordinary terminal lookup and unambiguous bare-variant lookup are tried.
/// A miss allocates an unregistered synthetic ID rather than a local
/// binding; this is recovery metadata for typecheck, not a resolved constructor.
/// Empty paths record `empty_path_pattern` and become wildcards. Resolved or
/// fallback variant paths with at least two segments are offered to the
/// presentation recorder, which keeps only recognized module/enum prefixes.
/// Payload bindings and whole-value aliases use the caller's current scope.
/// Earlier resolution owns diagnostics for a two-segment reference missing a
/// child of a known parent; lowering's terminal fallback does not redo that check.
fn lower_path_pattern(lowerer: &mut Lowerer, path: &PathPattern) -> HirPattern {
    lowerer.current_span = path.span;
    let Some(last) = path.segments.last() else {
        lowerer.error(radix_diagnostics::DiagnosticId::EmptyPathPattern);
        return HirPattern::Wildcard;
    };
    let def_id = if path.segments.len() >= 3 {
        // A path with leading path segments must resolve the leading path as
        // a real qualifier before the penultimate segment can name the parent
        // union — `casu missing.A.X { }` must never bind the local `A.X`, and
        // a shadowing local enum must never capture a qualified imported
        // pattern.
        let symbols: Vec<radix_lexer::Symbol> =
            path.segments.iter().map(|ident| ident.name).collect();
        match lowerer.resolver.qualified_variant_path(&symbols) {
            crate::QualifiedVariantPathLookup::Variant(def_id) => def_id,
            crate::QualifiedVariantPathLookup::UnknownVariant
            | crate::QualifiedVariantPathLookup::NotQualified => {
                lowerer.error(radix_diagnostics::DiagnosticId::LowerUnknownVariant);
                return HirPattern::Wildcard;
            }
        }
    } else if path.segments.len() >= 2 {
        let parent = &path.segments[path.segments.len() - 2];
        if let Some(Some(variant_def)) =
            lowerer.resolver.lookup(parent.name).and_then(|parent_def| {
                lowerer
                    .resolver
                    .get_symbol(parent_def)
                    .filter(|symbol| symbol.kind == crate::SymbolKind::Enum)
                    .map(|_| lowerer.resolver.variant_child(parent_def, last.name))
            })
        {
            variant_def
        } else {
            // Keep the shared lookup before imported-type classification. It returns
            // NotQualified for two segments, leaving the type/terminal fallbacks
            // below; earlier resolution diagnoses missing children of known enums.
            let symbols: Vec<radix_lexer::Symbol> =
                path.segments.iter().map(|ident| ident.name).collect();
            match lowerer.resolver.qualified_variant_path(&symbols) {
                crate::QualifiedVariantPathLookup::Variant(def_id) => def_id,
                crate::QualifiedVariantPathLookup::UnknownVariant => {
                    lowerer.error(radix_diagnostics::DiagnosticId::LowerUnknownVariant);
                    return HirPattern::Wildcard;
                }
                crate::QualifiedVariantPathLookup::NotQualified => {
                    // A two-segment path naming an imported type (`geo.Circle`)
                    // lowers as a type pattern — the qualified twin of the bare
                    // imported-name classification. A namespace member that is
                    // not a type keeps the bare-terminal fallback below, so
                    // unknown members still fail closed at typecheck.
                    if lowerer
                        .resolver
                        .namespace_file_type(parent.name, last.name)
                        .is_some()
                    {
                        let ty_expr = TypeExpr {
                            nullable: false,
                            mode: None,
                            kind: TypeExprKind::Qualified(path.segments.clone(), Vec::new()),
                            builtin_head: None,
                            span: path.span,
                            form: TypeFormLevel::LONG,
                            iuncta_label: None,
                        };
                        return lower_type_pattern(lowerer, &ty_expr, path.bind.as_ref());
                    }
                    lowerer
                        .resolver
                        .lookup(last.name)
                        .or_else(|| match lowerer.resolver.lookup_variant_bare(last.name) {
                            crate::BareVariantLookup::Single(def_id) => Some(def_id),
                            crate::BareVariantLookup::Ambiguous { .. }
                            | crate::BareVariantLookup::None => None,
                        })
                        .unwrap_or_else(|| lowerer.next_def_id())
                }
            }
        }
    } else {
        lowerer
            .resolver
            .lookup(last.name)
            .or_else(|| match lowerer.resolver.lookup_variant_bare(last.name) {
                crate::BareVariantLookup::Single(def_id) => Some(def_id),
                crate::BareVariantLookup::Ambiguous { .. } | crate::BareVariantLookup::None => None,
            })
            .unwrap_or_else(|| lowerer.next_def_id())
    };

    if path.segments.len() >= 2 {
        let symbols: Vec<radix_lexer::Symbol> =
            path.segments.iter().map(|ident| ident.name).collect();
        lowerer.record_variant_path(def_id, &symbols);
    }

    match path.bind.as_ref() {
        None => HirPattern::Variant(def_id, Vec::new()),
        Some(PatternBind::Alias(alias)) => {
            lower_alias_pattern(lowerer, alias, HirPattern::Variant(def_id, Vec::new()))
        }
        Some(PatternBind::Bindings {
            mutability,
            bindings,
        }) => {
            reject_mutable_pattern_binding(lowerer, *mutability);
            HirPattern::Variant(
                def_id,
                lower_pattern_bindings(lowerer, bindings, *mutability),
            )
        }
    }
}

/// Allocate fresh local bindings for a variant payload list.
///
/// A `?` slot is a wildcard and binds nothing. A plain field name binds directly and enters scope. An aliased field
/// (`label: alias`) lowers as an alias pattern around a binding for the field
/// label; only the alias enters scope there, so the label itself is not
/// addressable in the arm body.
fn lower_pattern_bindings(
    lowerer: &mut Lowerer,
    bindings: &[radix_syntax::ExtractField],
    mutability: AstMutability,
) -> Vec<HirPattern> {
    bindings
        .iter()
        .map(|binding| {
            if lowerer.interner.resolve(binding.name.name) == "?" {
                // A `?` payload slot matches anything and binds nothing.
                HirPattern::Wildcard
            } else if let Some(alias) = &binding.alias {
                let label_def = lowerer.next_def_id();
                let pattern = lower_alias_pattern(
                    lowerer,
                    alias,
                    HirPattern::Binding(label_def, binding.name.name),
                );
                if let HirPattern::Alias(def_id, _, _) = &pattern {
                    lowerer
                        .resolver
                        .record_payload_binding(*def_id, mutability == AstMutability::Mutable);
                }
                pattern
            } else {
                let def_id = lowerer.next_def_id();
                lowerer.bind_local(binding.name.name, def_id);
                lowerer
                    .resolver
                    .record_payload_binding(def_id, mutability == AstMutability::Mutable);
                HirPattern::Binding(def_id, binding.name.name)
            }
        })
        .collect()
}

/// Bind an alias name to the whole lowered pattern shape.
///
/// The alias is a fresh local even when the wrapped pattern resolves to a
/// variant. The wrapper preserves a whole-value binding alongside any nested
/// payload bindings; typecheck assigns it the scrutinee's expected type.
fn lower_alias_pattern(
    lowerer: &mut Lowerer,
    alias: &radix_syntax::Ident,
    pattern: HirPattern,
) -> HirPattern {
    lowerer.current_span = alias.span;
    let alias_def_id = lowerer.next_def_id();
    lowerer.bind_local(alias.name, alias_def_id);
    HirPattern::Alias(alias_def_id, alias.name, Box::new(pattern))
}

/// Lower a literal case value, applying pattern-specific refusals first.
///
/// `lit` must use the lowerer's interner; `span` becomes the diagnostic location.
/// This function changes no bindings and assigns no type. It is used by parser
/// literal patterns and by `elige` case-value lowering, not by expression
/// lowering. Successful representation mapping is shared through `literal_to_hir`.
///
/// # Errors
///
/// JSON, regex, and forma payloads record `json_value_pattern`,
/// `regex_literal_pattern`, and `forma_literal_pattern`, respectively. A
/// `Literal::NaN` records `nan_pattern` because NaN cannot equal itself;
/// `FloatText` is mapped without that guard. Mapping failures go through the
/// lowerer's message-to-issue conversion. Every refusal returns `Literal(Nil)`
/// so the enclosing arm can keep lowering; that placeholder must not be treated
/// as an accepted nil case when diagnostics are present.
pub fn lower_literal(lowerer: &mut Lowerer, lit: &Literal, span: Span) -> HirPattern {
    lowerer.current_span = span;
    let literal = match lit {
        Literal::JsonValue(_) => {
            lowerer.error(radix_diagnostics::DiagnosticId::JsonValorPattern);
            HirLiteral::Nil
        }
        Literal::Regex(_) => {
            lowerer.error(radix_diagnostics::DiagnosticId::RegexLiteralPattern);
            HirLiteral::Nil
        }
        Literal::Template(_) => {
            lowerer.error(radix_diagnostics::DiagnosticId::ShapeLiteralPattern);
            HirLiteral::Nil
        }
        // NaN never equals itself, so a NaN pattern could never match.
        Literal::NaN => {
            lowerer.error(radix_diagnostics::DiagnosticId::NanPattern);
            HirLiteral::Nil
        }
        // Keep non-plain integer spellings on the pattern payload so Faber can
        // re-emit `casu 0xFF` / `casu -0b1`. Expression lowering still collapses
        // `IntText` to `HirLiteral::Int` and records spelling in presentation.
        Literal::IntText { value, text } => HirLiteral::IntText {
            value: *value,
            text: *text,
        },
        _ => match super::literal::literal_to_hir(lit, lowerer.interner) {
            Ok(literal) => literal,
            Err(message) => {
                lowerer.error_from_message(message);
                HirLiteral::Nil
            }
        },
    };

    HirPattern::Literal(literal)
}

/// Lower a negated literal case value while keeping its sign outside the payload.
///
/// The caller supplies the unsigned operand and the whole pattern's diagnostic
/// span. Numeric `Int`, `BigInt`, `Float`, and `FloatText` payloads become
/// `NegatedLiteral` so integer magnitudes need not fit a signed representation.
/// No scope is opened and no bindings are created.
///
/// # Errors
///
/// First applies `lower_literal`, preserving its diagnostics. A resulting
/// `Literal(Nil)` is forwarded unchanged, whether it came from an authored nil
/// or diagnostic recovery. Other nonnumeric literals record
/// `elige_case_value_shape` and become wildcards. Scrutinee compatibility and
/// whether this dispatch form permits literal arms remain later checks.
pub fn lower_negated_literal(lowerer: &mut Lowerer, lit: &Literal, span: Span) -> HirPattern {
    match lower_literal(lowerer, lit, span) {
        HirPattern::Literal(
            literal @ (HirLiteral::Int(_)
            | HirLiteral::IntText { .. }
            | HirLiteral::BigInt(_)
            | HirLiteral::Infinity
            | HirLiteral::Float(_)
            | HirLiteral::FloatText { .. }),
        ) => HirPattern::NegatedLiteral(literal),
        HirPattern::Literal(HirLiteral::Nil) => HirPattern::Literal(HirLiteral::Nil),
        _ => {
            lowerer.current_span = span;
            lowerer.error(radix_diagnostics::DiagnosticId::SwitchCaseValueShape);
            HirPattern::Wildcard
        }
    }
}
