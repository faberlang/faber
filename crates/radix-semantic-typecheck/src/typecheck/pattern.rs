//! Pattern compatibility, type-test target selection, and arm-local bindings for `discerne`.
//!
//! `control.rs` checks the scrutinees, opens each arm scope, settles direct type-test targets
//! with `resolve_type_test_target`, and calls `check_pattern` with the matching scrutinee type.
//! This module consumes resolved HIR patterns and the checker's variant-parent, variant-field,
//! and generic-parameter tables; all definition, type, and symbol identities must come from
//! that analysis. Patterns constrain the supplied type rather than synthesize a separate result.
//!
//! Successful checks install immutable bindings in the current scope. Payload types substitute
//! the applied enum's type arguments; aliases retain the whole matched value. `Or` alternatives
//! use temporary scopes and expose the first alternative's bindings only if their ordered names
//! and types agree. Candidate selection can rewrite a type-test pattern and intern a type;
//! compatibility checking can also update inference state and allocate substituted field types.
//!
//! Mismatches append structured diagnostics, without rolling back bindings or inference changes.
//! Missing variant metadata stops that pattern's descent; arity errors still check paired fields.
//! The caller must not treat a recovered binding environment as successful analysis. No files are
//! read and no processes are launched. Arm result merging and scrutinee refinement live in
//! `control.rs`; exhaustiveness is checked later by `passes::exhaustive`, not here.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;

/// Select the effective member for a direct type-test pattern, returning its narrowing type.
///
/// Lowering preserves a same-spelled variant candidate alongside the named type. If that
/// candidate belongs to the expected scrutinee's union-like set (including enum variants and
/// option members), this replaces the pattern's `ty` with its nominal struct type and retains
/// the candidate. Otherwise the named type wins and the candidate is cleared. With no candidate,
/// returns the resolved named type unchanged.
///
/// `expected` and the pattern's IDs must belong to the checker's arenas and resolver. `Or`
/// alternatives are settled recursively but return `None`, because they do not identify one
/// narrowing type. All other patterns, including aliases, return `None` without descent.
/// This selection can intern a type but does not diagnose compatibility; `check_pattern` must
/// still run. `control.rs` uses a returned type to refine a bare-path scrutinee in the arm body.
pub fn resolve_type_test_target(
    checker: &mut TypeChecker<'_>,
    pattern: &mut HirPattern,
    expected: TypeId,
    span: radix_lexer::Span,
) -> Option<TypeId> {
    if let HirPattern::Or(alternatives) = pattern {
        for alternative in alternatives {
            resolve_type_test_target(checker, alternative, expected, span);
        }
        return None;
    }

    if let HirPattern::Family {
        family,
        binding: _,
        resolved,
    } = pattern
    {
        let resolved_expected = checker.resolve_inferred_type(expected);
        let matching: Vec<_> = match checker.union_members_of(resolved_expected) {
            Some(members) => members
                .into_iter()
                .filter(|member| family_matches_type(checker.types, *member, *family))
                .collect(),
            None if family_matches_type(checker.types, resolved_expected, *family) => {
                vec![resolved_expected]
            }
            None => Vec::new(),
        };
        match matching.as_slice() {
            [member] => {
                *resolved = Some(*member);
                return Some(*member);
            }
            [] => {
                let pattern = family_pattern_name(*family).to_owned();
                let scrutinee = checker.format_type_for_diagnostic(expected);
                checker.error_id_with_args(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::MatchPatternNotInClosedSet,
                    span,
                    &[("pattern", pattern), ("scrutinee", scrutinee)],
                );
            }
            _ => {
                let family_name = family_pattern_name(*family).to_owned();
                let scrutinee = checker.format_type_for_diagnostic(expected);
                checker.error_id_with_args(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::MatchFamilyPatternAmbiguous,
                    span,
                    &[("family", family_name), ("scrutinee", scrutinee)],
                );
            }
        }
        return None;
    }

    let HirPattern::TypeTest {
        ty,
        candidate,
        binding: _,
    } = pattern
    else {
        return None;
    };

    let named_ty = checker.resolve_inferred_type(*ty);
    let Some(candidate_def) = *candidate else {
        return Some(named_ty);
    };
    let candidate_ty = checker.types.intern(Type::Struct(candidate_def));
    let candidate_is_member = checker.union_members_of(expected).is_some_and(|members| {
        members
            .iter()
            .copied()
            .any(|member| checker.member_type_equals(member, candidate_ty))
    });
    if candidate_is_member {
        *ty = candidate_ty;
        return Some(candidate_ty);
    }

    // The named type wins when the candidate belongs to another union. Clear
    // the candidate so every emitter sees one settled HIR representation.
    *candidate = None;
    Some(named_ty)
}

fn family_pattern_name(family: HirPatternFamily) -> &'static str {
    match family {
        HirPatternFamily::Record => "record",
        HirPatternFamily::Tensor => "tensor",
    }
}

pub(super) fn family_matches_type(types: &TypeTable, ty: TypeId, family: HirPatternFamily) -> bool {
    match types.get(ty) {
        Type::Record(_) => family == HirPatternFamily::Record,
        Type::Tensor(_, _) => family == HirPatternFamily::Tensor,
        Type::Alias(_, inner) | Type::Ref(_, inner) | Type::Applied(inner, _) => {
            family_matches_type(types, *inner, family)
        }
        _ => false,
    }
}

impl TypeChecker<'_> {
    /// Substitute an applied scrutinee's generic witnesses into a variant's
    /// declared payload field types.
    ///
    /// `fields` are the definition's field types, which may mention the
    /// parent's `Type::Param` slots. When `expected` is an application of the
    /// same parent, each param is replaced by the corresponding applied
    /// argument. A non-applied scrutinee, a different parent, missing parameter metadata, or
    /// no type-argument witnesses returns the fields unchanged. Index arguments are not
    /// substituted here; once a type substitution map exists, unmatched type parameters
    /// become shared fresh inference holes through `substitute_type_params`. May intern types.
    fn applied_variant_field_types(
        &mut self,
        parent: DefId,
        expected: TypeId,
        fields: Vec<TypeId>,
    ) -> Vec<TypeId> {
        let resolved = self.resolve_inferred_type(expected);
        let Type::Applied(base, args) = self.types.get(resolved).clone() else {
            return fields;
        };
        if !matches!(self.types.get(base), Type::Enum(found) if *found == parent) {
            return fields;
        }
        let Some(params) = self.nominals.type_params_by_def.get(&parent).cloned() else {
            return fields;
        };
        let mut vars = FxHashMap::default();
        for (param, arg) in params.iter().zip(args.iter()) {
            if let radix_types::AppliedArg::Type(witness) = arg {
                vars.insert(*param, *witness);
            }
        }
        if vars.is_empty() {
            return fields;
        }
        // `substitute_type_params` maps each declared param to its applied
        // witness (a param without a witness degrades to a fresh hole, never
        // a rigid binding), so the arm's payload bindings carry the
        // application's field types.
        fields
            .into_iter()
            .map(|field| self.substitute_type_params(field, &mut vars, None))
            .collect()
    }

    /// Whether a type-pattern target belongs to the scrutinee's closed set:
    /// a member of its union (looking through option and alias), or the
    /// scrutinee's own type when it is not a union.
    pub(super) fn type_pattern_in_closed_set(&mut self, expected: TypeId, target: TypeId) -> bool {
        match self.union_members_of(expected) {
            Some(members) => members
                .into_iter()
                .any(|member| self.member_type_equals(member, target)),
            None => self.member_type_equals(expected, target),
        }
    }

    /// Check a pattern against a scrutinee or payload type and install its immutable bindings.
    ///
    /// The caller must open the destination scope and supply IDs and variant metadata from
    /// this analysis. Settle direct type-test candidates with `resolve_type_test_target` first.
    /// Ordinary bindings and aliases receive `expected`; a type-test binding receives its
    /// resolved target even after a mismatch. Generic variant payloads use the applied parent's
    /// type witnesses. Literal compatibility can constrain the checker's inference state.
    ///
    /// # Diagnostics
    ///
    /// Appends type, closed-set, unknown-variant, and arity diagnostics. Missing parent or field
    /// metadata stops descent into that variant. An arity mismatch still checks the paired
    /// prefix of patterns and fields, so excess patterns introduce no bindings here. Other
    /// recovery bindings and inference changes persist; this method returns no success token.
    pub fn check_pattern(
        &mut self,
        pattern: &HirPattern,
        expected: TypeId,
        span: radix_lexer::Span,
    ) {
        match pattern {
            HirPattern::Wildcard => {}
            HirPattern::Binding(def_id, _name) => {
                self.insert_binding(*def_id, expected);
            }
            HirPattern::Or(alternatives) => self.check_or_pattern(alternatives, expected, span),
            HirPattern::Family {
                resolved: Some(target),
                binding,
                ..
            } => {
                if let Some((def_id, _name)) = binding {
                    self.insert_binding(*def_id, *target);
                }
            }
            HirPattern::Family { resolved: None, .. } => {}
            HirPattern::TypeTest { ty, binding, .. } => {
                let target = self.resolve_inferred_type(*ty);
                let constrained = self.constrain_type_pattern(
                    expected,
                    target,
                    span,
                    radix_diagnostics::DiagnosticId::PatternTypeMismatch,
                );
                if !constrained && !self.type_pattern_in_closed_set(expected, target) {
                    // `discerne` discriminates a closed set: a union's members,
                    // an enum's variants, or the one type of a non-union
                    // scrutinee. Any other target type (a numeric width, a
                    // length-shaped collection) is not a member of that set.
                    let pattern = self.format_type_for_diagnostic(target);
                    let scrutinee = self.format_type_for_diagnostic(expected);
                    self.error_id_with_args(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::MatchPatternNotInClosedSet,
                        span,
                        &[("pattern", pattern), ("scrutinee", scrutinee)],
                    );
                }
                if let Some((def_id, _name)) = binding {
                    self.insert_binding(*def_id, target);
                }
            }
            HirPattern::Alias(def_id, _name, pattern) => {
                self.insert_binding(*def_id, expected);
                if let HirPattern::Variant(variant_def, patterns) = pattern.as_ref()
                    && patterns.is_empty()
                {
                    // Unit-variant aliases can validate the enum parent
                    // without recursing into an empty destructuring shape.
                    let Some(parent) = self.variants.variant_parent.get(variant_def).copied()
                    else {
                        self.error_id(
                            SemanticErrorKind::VariableUndefined,
                            radix_diagnostics::DiagnosticId::UnknownVariant,
                            span,
                        );
                        return;
                    };
                    if let Some(expected_parent) = self.enum_def_from_type(expected)
                        && expected_parent != parent
                    {
                        self.error_id(
                            SemanticErrorKind::TypeMismatch,
                            radix_diagnostics::DiagnosticId::VariantPatternScrutineeMismatch,
                            span,
                        );
                    }
                    return;
                }
                self.check_pattern(pattern, expected, span);
            }
            // A negated pattern types as the literal it negates; the parser
            // admits only number literals under the sign.
            HirPattern::Literal(lit) | HirPattern::NegatedLiteral(lit) => {
                // Integer case labels are comparisons, not stores: a wide subject may
                // be compared with an exact magnitude outside its own range.
                if matches!(lit, HirLiteral::BigInt(_))
                    && self.expected_number_literal_type(Some(expected)).is_some_and(|slot| {
                        matches!(self.types.get(self.resolve_inferred_type(slot)),
                            Type::SizedNumeric(Primitive::Int, width) | Type::ModularWord(width) | Type::SaturatingWord(width)
                                if width.is_wide_int())
                    })
                {
                    return;
                }
                let lit_ty = self.literal_type(lit, span, Some(expected));
                self.unify_assign_issue(
                    lit_ty,
                    expected,
                    span,
                    radix_diagnostics::DiagnosticId::PatternTypeMismatch,
                );
            }
            HirPattern::Variant(variant_def, patterns) => {
                let Some(parent) = self.variants.variant_parent.get(variant_def).copied() else {
                    self.error_id(
                        SemanticErrorKind::VariableUndefined,
                        radix_diagnostics::DiagnosticId::UnknownVariant,
                        span,
                    );
                    return;
                };

                if let Some(expected_parent) = self.enum_def_from_type(expected)
                    && expected_parent != parent
                {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::VariantPatternScrutineeMismatch,
                        span,
                    );
                }

                let Some(fields) = self.variants.variant_fields.get(variant_def).cloned() else {
                    self.error_id(
                        SemanticErrorKind::VariableUndefined,
                        radix_diagnostics::DiagnosticId::UnknownVariantFields,
                        span,
                    );
                    return;
                };
                if fields.len() != patterns.len() {
                    self.wrong_arity(
                        radix_diagnostics::DiagnosticId::VariantPatternArityMismatch,
                        span,
                    );
                }
                // Substitute before descending so payload bindings carry the application's
                // field types, rather than rigid parameters from the enum definition.
                let fields = self.applied_variant_field_types(parent, expected, fields);
                for (sub, field_ty) in patterns.iter().zip(fields.iter()) {
                    self.check_pattern(sub, *field_ty, span);
                }
            }
        }
    }
    /// Check `aut` alternatives in temporary scopes and publish their common binding sequence.
    ///
    /// Agreement is positional: equal symbol names and `TypeTable::equals` types, not matching
    /// definition IDs or unifiable types. Lowering canonicalizes shared binding IDs before this
    /// check. Empty alternatives diagnose a mismatch; alternatives with no bindings can agree.
    /// On disagreement no bindings are copied into the enclosing scope. Temporary scopes do
    /// not roll back inference changes or diagnostics produced while checking alternatives.
    fn check_or_pattern(
        &mut self,
        alternatives: &[HirPattern],
        expected: TypeId,
        span: radix_lexer::Span,
    ) {
        // Each alternative is checked in a scope of its own and then thrown
        // away: only the bindings (name and type) survive, and the arm body
        // sees them only when every alternative agrees.
        let mut first_bindings: Option<Vec<(DefId, radix_lexer::Symbol, TypeId)>> = None;
        let mut agrees = !alternatives.is_empty();

        for alternative in alternatives {
            self.push_scope();
            self.check_pattern(alternative, expected, span);
            let authored_bindings = or_pattern_bindings(alternative);
            if authored_bindings
                .iter()
                .any(|(def_id, _)| self.resolver.payload_binding_modes(*def_id) == (true, true))
            {
                agrees = false;
            }
            let bindings = authored_bindings
                .into_iter()
                .filter_map(|(def_id, name)| {
                    self.scopes
                        .lookup_in_innermost(&def_id)
                        .map(|info| (def_id, name, info.ty))
                })
                .collect::<Vec<_>>();
            self.pop_scope();

            if let Some(first) = &first_bindings {
                agrees &= first.len() == bindings.len()
                    && first.iter().zip(&bindings).all(|(left, right)| {
                        left.1 == right.1 && self.types.equals(left.2, right.2)
                    });
            } else {
                first_bindings = Some(bindings);
            }
        }

        if !agrees {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::OrPatternBindingMismatch,
                span,
            );
            return;
        }
        // The first alternative's bindings stand for the whole pattern: the
        // agreement check above proved the others bind the same names at the
        // same types.
        for (def_id, _, ty) in first_bindings.unwrap_or_default() {
            self.insert_binding(def_id, ty);
        }
    }
}

/// Return the source-ordered binding sequence used to compare `aut` alternatives.
///
/// This is not a set: order and duplicates are preserved. Nested `Or` nodes contribute no
/// entries, so this helper does not merge their alternatives' environments.
fn or_pattern_bindings(pattern: &HirPattern) -> Vec<(DefId, radix_lexer::Symbol)> {
    let mut bindings = Vec::new();
    collect_or_pattern_bindings(pattern, &mut bindings);
    bindings
}

/// Collect those bindings recursively, through alias targets, type-test
/// bindings and variant payloads; wildcards, literals and nested `Or`
/// alternatives contribute none.
fn collect_or_pattern_bindings(
    pattern: &HirPattern,
    bindings: &mut Vec<(DefId, radix_lexer::Symbol)>,
) {
    match pattern {
        HirPattern::Binding(def_id, name) => bindings.push((*def_id, *name)),
        HirPattern::Alias(def_id, name, inner) => {
            bindings.push((*def_id, *name));
            collect_or_pattern_bindings(inner, bindings);
        }
        HirPattern::TypeTest { binding, .. } | HirPattern::Family { binding, .. } => {
            if let Some((def_id, name)) = binding {
                bindings.push((*def_id, *name));
            }
        }
        HirPattern::Variant(_, patterns) => {
            for pattern in patterns {
                collect_or_pattern_bindings(pattern, bindings);
            }
        }
        HirPattern::Or(_)
        | HirPattern::Wildcard
        | HirPattern::Literal(_)
        | HirPattern::NegatedLiteral(_) => {}
    }
}
