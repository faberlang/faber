//! Match admission and diagnostic rendering for typed HIR `discerne` expressions.
//!
//! Lowering supplies nonempty scrutinee lists, resolved pattern identities, and presentation IDs
//! distinguishing authored `elige` switches. Typechecking owns pattern compatibility and arity;
//! this pass checks `omnia`, single-subject duplicate/reachability rules, and missing coverage.
//! The pattern-matrix algorithm lives in `coverage.rs`, not here. No guards are represented in
//! `HirCasuArm`, so every arm contributes coverage without a separate guard condition.
//!
//! Inputs are read-only HIR and its matching type arena, enum-definition-to-variant lists, and
//! optional resolver/interner/reader-locale data for witnesses. The collectors below combine local
//! enum declarations with the resolver's exposed imported and builtin variants. No side table or
//! HIR annotation is written; all findings leave through the returned diagnostic list.
//!
//! The coordinator in `crate::analyze_with_cli` enables this check through `PassConfig` after
//! definite assignment, then runs `return_path`. Missing cases, duplicate patterns, invalid `omnia`
//! forms, and arms after a catchall are errors. Unsupported coverage shapes and catchalls absorbing
//! null produce warnings. Coverage may skip upstream-owned failures; success is not a certificate
//! that every recovered match was analyzed. `elige` permits an implicit miss on open value spaces,
//! but still checks closed spaces. Warnings do not themselves fail semantic analysis.
//!
//! `discerne_definitely_covered` exposes the same coverage question to return-path analysis and
//! HIR-to-MIR control-flow lowering without emitting diagnostics. These queries do no file I/O,
//! launch no processes, and do not execute the source program.

use super::coverage::{Coverage, Ctor, Space, Witness, coverage, space_for};
use crate::locale::{LocalePack, TypeBindingKind};
use crate::{
    Primitive, Resolver, SemanticError, SemanticErrorKind, Type, TypeId, TypeTable, WarningKind,
};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    DefId, HirCasuArm, HirExpression, HirExpressionKind, HirId, HirItemKind, HirModule, HirPattern,
};
use radix_lexer::Interner;

/// Borrowed name sources for coverage witnesses and spelling-based literal duplicate keys.
///
/// The resolver and interner must belong to the same analysis as the HIR and type arena passed to
/// `check`. They affect spelling, not which constructors cover a value.
pub struct CoverageNames<'a> {
    /// Resolves symbols in witness names and interned-literal duplicate keys.
    pub interner: &'a Interner,
    /// Looks up definition names; missing names render as `Def` followed by the numeric ID.
    pub resolver: &'a Resolver,
    /// Reader-language spellings for boolean keywords and the null type, not diagnostic locale.
    /// `None` uses canonical Latin spellings while retaining resolver-based definition names.
    pub locale_pack: Option<&'a LocalePack>,
}

/// Check match admission, coverage, and single-subject pattern reachability throughout `hir`.
///
/// The caller chooses whether this target-neutral check is enabled. Supply the HIR's own type
/// arena and enum variant map, normally from `collect_all_enum_variants`. Map keys are enum
/// definitions and values are variant definitions in witness-selection order. An absent key means
/// unknown enum coverage, not an enum with no variants; a present empty list is a closed empty set.
/// Known enum lists must be complete for the analyzed module: this pass trusts their membership
/// rather than validating it against declarations. `elige_ids` contains expression IDs authored
/// as value switches in this HIR's presentation sidecar; an empty set applies ordinary `discerne`
/// coverage policy everywhere.
///
/// `names == None` uses canonical boolean/null spellings and numeric definition/type labels for
/// witnesses. It also disables duplicate keys for interned literal spellings, such as strings.
/// Inputs are not mutated. `Ok(())` means no findings were emitted, not that skipped upstream
/// errors or unsupported coverage were proved absent.
///
/// # Errors
///
/// Returns all findings in traversal order, including warnings even when there are no hard errors.
/// Errors include missing cases, duplicate patterns, arms after a catchall, invalid `omnia` usage,
/// and open value subjects in a multi-subject `discerne`. Warnings report uncomputable coverage or
/// null absorbed by a catchall. Callers must inspect severity rather than treating every `Err` as
/// fatal; the semantic coordinator appends the list to its diagnostic stream.
///
/// # Panics
///
/// May panic if a referenced type ID is outside `types`. An `omnia` match must have at least one
/// scrutinee, as lowering ensures; an empty list currently panics while constructing its error.
pub fn check(
    hir: &HirModule,
    types: &TypeTable,
    enum_variants: &FxHashMap<DefId, Vec<DefId>>,
    elige_ids: &FxHashSet<HirId>,
    names: Option<&CoverageNames<'_>>,
) -> Result<(), Vec<SemanticError>> {
    let mut checker = ExhaustiveChecker {
        types,
        enum_variants,
        elige_ids,
        names,
        errors: Vec::new(),
    };
    checker.visit_program(hir);

    if checker.errors.is_empty() {
        Ok(())
    } else {
        Err(checker.errors)
    }
}

/// Collect local enum variants and supplement them with the resolver's non-local lists.
///
/// `hir` and `resolver` must share definition identities. Local entries win if both sources name
/// the same enum. Imported variants with unresolved payloads are filtered by the resolver; this
/// function does not reconstruct them. Vector order is preserved and can select the first missing
/// witness; hash-map iteration order has no coverage meaning. An empty map means neither source
/// supplied an enum, while an empty value remains a known enum list with no exposed variants.
#[must_use]
pub fn collect_all_enum_variants(
    hir: &HirModule,
    resolver: &Resolver,
) -> FxHashMap<DefId, Vec<DefId>> {
    let mut map = collect_enum_variants(hir);
    for (enum_def, variants) in resolver.non_local_enum_variants() {
        map.entry(enum_def).or_insert(variants);
    }
    map
}

/// Collect variant definitions from top-level enum items in this HIR module.
///
/// Keys are enum `DefId`s, not names or type IDs; each value retains declaration order. Imported
/// enums are not added here. An empty map means there were no local enum items; an empty value is
/// retained for an enum with no variants. The HIR is not modified or typechecked.
#[must_use]
pub fn collect_enum_variants(hir: &HirModule) -> FxHashMap<DefId, Vec<DefId>> {
    let mut map = FxHashMap::default();
    for item in &hir.items {
        if let HirItemKind::Enum(enum_item) = &item.kind {
            let variants = enum_item.variants.iter().map(|v| v.def_id).collect();
            map.insert(item.def_id, variants);
        }
    }
    map
}

/// Read-only analysis inputs and the ordered diagnostic accumulator for one traversal.
///
/// Keeping variant lists outside the visitor avoids rediscovering declarations for each match.
/// The visitor still walks arm bodies and scrutinees after checking the enclosing match, so a
/// failed outer check does not hide diagnostics in nested expressions.
struct ExhaustiveChecker<'a> {
    types: &'a TypeTable,
    enum_variants: &'a FxHashMap<DefId, Vec<DefId>>,
    elige_ids: &'a FxHashSet<HirId>,
    names: Option<&'a CoverageNames<'a>>,
    errors: Vec<SemanticError>,
}

impl HirVisitor for ExhaustiveChecker<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Discerne {
            scrutinees,
            arms,
            exhaustive,
        } = &expr.kind
        {
            check_match(
                scrutinees,
                arms,
                *exhaustive,
                self.types,
                self.names,
                &mut self.errors,
            );
            let is_elige = self.elige_ids.contains(&expr.id);
            if !is_elige {
                check_multi_subject_closed_sets(scrutinees, self.types, &mut self.errors);
            }
            check_coverage(
                scrutinees,
                arms,
                is_elige,
                self.types,
                self.enum_variants,
                self.names,
                &mut self.errors,
            );
        }
        walk_expr(self, expr);
    }
}

/// Reject known open value subjects in a multi-subject `discerne`, even with a catchall.
///
/// Value dispatch belongs to `elige`, whose presentation IDs bypass this check. This is a
/// negative classification, not proof that every remaining type is closed: unknown, generic,
/// product, and interface subjects remain the coverage engine's responsibility. Diagnostic
/// positions are one-based; missing types remain upstream-owned.
fn check_multi_subject_closed_sets(
    scrutinees: &[HirExpression],
    types: &TypeTable,
    errors: &mut Vec<SemanticError>,
) {
    if scrutinees.len() < 2 {
        return;
    }
    for (position, subject) in scrutinees.iter().enumerate() {
        if subject.ty.is_some_and(|ty| is_value_subject(ty, types)) {
            errors.push(
                SemanticError::structured(SemanticErrorKind::TypeMismatch, subject.span)
                    .with_arg("issue", "discerne_subject_not_in_closed_set")
                    .with_arg("position", (position + 1).to_string()),
            );
        }
    }
}

/// A value type (numeric, text, bytes, collection): an open set with no
/// closed-set constructors. Generic, inferred, unknown, product (struct,
/// tuple) and interface subjects are left to coverage.
fn is_value_subject(ty: TypeId, types: &TypeTable) -> bool {
    match types.get(ty) {
        Type::Alias(_, inner) | Type::Ref(_, inner) => is_value_subject(*inner, types),
        Type::Primitive(primitive) => matches!(
            primitive,
            Primitive::Ascii
                | Primitive::Textus
                | Primitive::Numerus
                | Primitive::Fractus
                | Primitive::Octeti
                | Primitive::Regex
                | Primitive::Json
                | Primitive::Valor
                | Primitive::Instans
        ),
        Type::SizedNumeric(..)
        | Type::ModularWord(_)
        | Type::SaturatingWord(_)
        | Type::RangedInt { .. }
        | Type::PolicyFloat(..)
        | Type::SizedInstans(_)
        | Type::BoundedTextus { .. }
        | Type::BoundedAscii { .. }
        | Type::BoundedOcteti { .. }
        | Type::Array(_)
        | Type::BoundedArray { .. }
        | Type::RangedArray { .. }
        | Type::Queue(_)
        | Type::BoundedQueue { .. }
        | Type::Stack(_)
        | Type::BoundedStack { .. }
        | Type::Map(..)
        | Type::Set(_)
        | Type::Tensor(..)
        | Type::Vector(..)
        | Type::Matrix(..) => true,
        _ => false,
    }
}

/// Apply `omnia` admission and the arm-order checks that only track one scrutinee.
///
/// Variant IDs, semantic type equality, and kind-prefixed literal spellings use separate duplicate
/// sets. Catchalls only make later arms unreachable; alternatives within the same arm are examined
/// together. These checks do not attempt general pattern usefulness or payload overlap.
fn check_match(
    scrutinees: &[HirExpression],
    arms: &[HirCasuArm],
    exhaustive: bool,
    types: &TypeTable,
    names: Option<&CoverageNames<'_>>,
    errors: &mut Vec<SemanticError>,
) {
    if exhaustive && check_omnia_contract(scrutinees, arms, types, errors) {
        return;
    }

    if scrutinees.len() != 1 {
        return;
    }

    let Some(scrutinee_ty) = scrutinees[0].ty else {
        return;
    };

    let mut covered = FxHashSet::default();
    let mut covered_members = Vec::new();
    let mut covered_literals = FxHashSet::default();
    let mut has_catchall = false;
    let mut catchall_span = None;
    let mut explicit_null_arm = false;

    for arm in arms {
        if has_catchall {
            errors.push(
                SemanticError::structured(SemanticErrorKind::UnreachablePattern, arm.span)
                    .with_arg("issue", "after_catchall"),
            );
            continue;
        }

        if arm.patterns.is_empty() {
            continue;
        }

        for pattern in arm.patterns.iter().flat_map(pattern_alternatives) {
            if let Some(def_id) = pattern_variant_id(pattern) {
                if !covered.insert(def_id) {
                    errors.push(
                        SemanticError::structured(SemanticErrorKind::PatternDuplicate, arm.span)
                            .with_arg("issue", "duplicate_variant"),
                    );
                }
            } else if let Some(member) = pattern_type_id(pattern) {
                if covered_members
                    .iter()
                    .copied()
                    .any(|covered| types.equals(covered, member))
                {
                    errors.push(
                        SemanticError::structured(SemanticErrorKind::PatternDuplicate, arm.span)
                            .with_arg("issue", "duplicate_type_pattern"),
                    );
                } else {
                    covered_members.push(member);
                }
                if type_is_nil(member, types) {
                    explicit_null_arm = true;
                }
            } else if is_null_literal_pattern(pattern) {
                explicit_null_arm = true;
            } else if let Some((key, spelling)) = literal_pattern_value(pattern, names) {
                if !covered_literals.insert(key) {
                    errors.push(
                        SemanticError::structured(SemanticErrorKind::PatternDuplicate, arm.span)
                            .with_arg("issue", "duplicate_literal")
                            .with_arg("value", spelling),
                    );
                }
            } else if is_catchall_pattern(pattern) {
                has_catchall = true;
                catchall_span = Some(arm.span);
            }
        }
    }

    // A catchall on a nullable subject can hide accidental null handling. Warn rather than
    // reject it, unless a literal-null or null-type head in a reachable arm makes null handling
    // explicit. This includes alternatives in the catchall's own arm, but a later unreachable
    // null arm cannot suppress the warning.
    if has_catchall
        && !explicit_null_arm
        && scrutinee_has_null_constituent(scrutinee_ty, types)
        && let Some(span) = catchall_span
    {
        errors.push(
            SemanticError::structured(
                SemanticErrorKind::Warning(WarningKind::WildcardAbsorbsNull),
                span,
            )
            .with_arg("issue", "wildcard_absorbs_null")
            .with_arg("casu", "casu"),
        );
    }
}

/// Enforce the explicit-enumeration promise before ordinary duplicate checks.
///
/// Returns `true` when the subject shape is unsuitable and `check_match` must stop, including an
/// untyped subject whose diagnostic belongs upstream. Catchall errors accumulate but return
/// `false`, allowing the caller to report duplicates as well. Coverage is checked separately even
/// after this helper rejects a shape. The caller must provide a nonempty scrutinee list.
fn check_omnia_contract(
    scrutinees: &[HirExpression],
    arms: &[HirCasuArm],
    types: &TypeTable,
    errors: &mut Vec<SemanticError>,
) -> bool {
    if scrutinees.len() != 1 {
        errors.push(
            SemanticError::structured(SemanticErrorKind::OmniaRequiresEnum, scrutinees[0].span)
                .with_arg("issue", "single_enum_scrutinee")
                .with_arg("keyword", "omnia"),
        );
        return true;
    }
    if scrutinees[0]
        .ty
        .and_then(|ty| enum_def_from_type(ty, types))
        .is_none()
    {
        // If the scrutinee is untyped, upstream typecheck owns the
        // diagnostic; otherwise the type exists but is not an enum.
        if scrutinees[0].ty.is_some() {
            errors.push(
                SemanticError::structured(SemanticErrorKind::OmniaRequiresEnum, scrutinees[0].span)
                    .with_arg("issue", "enum_scrutinee")
                    .with_arg("keyword", "omnia"),
            );
        }
        return true;
    }
    // Every arm must name explicit variants only — no `casu _`, no bare
    // binding, no `ceterum` (which lowers to a wildcard arm), and no mixed
    // arm like `casu A, _` whose wildcard silently absorbs the remaining
    // variants. `any` (not `all`) catches a catchall hiding alongside named
    // variants in the same arm; `all` would let `casu A, _` slip through and
    // defeat the omnia invariant.
    for arm in arms {
        if !arm.patterns.is_empty() && arm.patterns.iter().any(is_catchall_pattern) {
            errors.push(
                SemanticError::structured(SemanticErrorKind::OmniaForbidsCatchall, arm.span)
                    .with_arg("issue", "catchall_arm")
                    .with_arg("keyword", "omnia"),
            );
        }
    }
    false
}

/// Extract the closed union space used by coverage, peeling aliases, references, and applications.
///
/// `Option(inner)` contributes the inner union's members (or `inner` itself) followed by the
/// arena's primitive null type. Order and duplicates are retained. `None` means the peeled type
/// has no union/option shape; `Some([])` is a represented empty union, not unknown coverage.
/// IDs must be valid in `types`, and wrapper chains must terminate.
pub(crate) fn union_members_from_type(ty: TypeId, types: &TypeTable) -> Option<Vec<TypeId>> {
    match types.get(ty) {
        Type::Union(members) => Some(members.clone()),
        Type::Option(inner) => {
            let mut members =
                union_members_from_type(*inner, types).unwrap_or_else(|| vec![*inner]);
            members.push(types.primitive(Primitive::Nihil));
            Some(members)
        }
        Type::Alias(_, inner) | Type::Ref(_, inner) | Type::Applied(inner, _) => {
            union_members_from_type(*inner, types)
        }
        _ => None,
    }
}

/// Extract a pure type-test head through aliases; a variant candidate is handled as a variant.
/// `None` includes disjunctions: callers expand top-level alternatives before asking for a head.
fn pattern_type_id(pattern: &HirPattern) -> Option<TypeId> {
    match pattern {
        HirPattern::TypeTest {
            ty,
            candidate: None,
            ..
        } => Some(*ty),
        HirPattern::Alias(_, _, inner) => pattern_type_id(inner),
        _ => None,
    }
}

/// Recognize only the primitive null type; callers supply normalized member IDs where needed.
fn type_is_nil(ty: TypeId, types: &TypeTable) -> bool {
    matches!(types.get(ty), Type::Primitive(Primitive::Nihil))
}

/// Find an enum definition through applied types, aliases, and references in `types`.
///
/// Returns `None` for all other shapes, including an option or union containing an enum. Generic
/// arguments do not change the enum definition identity. This does not look up variant lists or
/// validate that the definition is visible. Type IDs must belong to this arena and wrapper chains
/// must terminate.
///
/// # Panics
///
/// Panics if a visited type ID is outside `types`.
pub fn enum_def_from_type(ty: TypeId, types: &TypeTable) -> Option<DefId> {
    match types.get(ty) {
        Type::Enum(def_id) => Some(*def_id),
        Type::Applied(base, _) => enum_def_from_type(*base, types),
        Type::Alias(_, resolved) => enum_def_from_type(*resolved, types),
        Type::Ref(_, inner) => enum_def_from_type(*inner, types),
        _ => None,
    }
}

/// Whether the coverage engine proves that no scrutinee value can miss every arm.
///
/// Supply resolved, arity-correct patterns, the matching type arena, and enum variant lists as for
/// `check`. Only computed total coverage returns `true`, including an all-catchall row. Missing,
/// uncomputable, and upstream-skipped coverage return `false`. No diagnostics or rewrites occur.
/// This query does not check duplicates, `omnia`, or the admission rules for multi-subject matches.
///
/// The return-path pass combines this fact with termination of each reachable arm; coverage alone
/// does not mean the match returns. HIR-to-MIR lowering also uses it to determine fallthrough.
/// Unlike diagnostic admission of an open-space `elige`, an implicit miss is not total coverage.
///
/// # Panics
///
/// May panic if a referenced type ID is outside `types`; recursive type wrappers must terminate.
pub fn discerne_definitely_covered(
    scrutinees: &[HirExpression],
    arms: &[HirCasuArm],
    types: &TypeTable,
    enum_variants: &FxHashMap<DefId, Vec<DefId>>,
) -> bool {
    matches!(
        coverage(scrutinees, arms, types, enum_variants),
        Coverage::Covered
    )
}

/// Report missing or uncomputable coverage for one match.
///
/// `elige` is a value switch: without `ceterum`, a value outside its cases
/// runs no arm. Over an open space —
/// numbers, text — that implicit default is the construct's meaning, not a
/// gap, so an `elige` whose only witness is "any other value" is accepted.
/// Closed spaces (enum variants, `verum`/`falsum`, union members) are checked
/// for `elige` exactly as for `discerne`.
fn check_coverage(
    scrutinees: &[HirExpression],
    arms: &[HirCasuArm],
    is_elige: bool,
    types: &TypeTable,
    enum_variants: &FxHashMap<DefId, Vec<DefId>>,
    names: Option<&CoverageNames<'_>>,
    errors: &mut Vec<SemanticError>,
) {
    let Some(first) = scrutinees.first() else {
        return;
    };
    match coverage(scrutinees, arms, types, enum_variants) {
        Coverage::Covered | Coverage::Skipped => {}
        Coverage::Unchecked => errors.push(
            SemanticError::structured(
                SemanticErrorKind::Warning(WarningKind::CoverageUnchecked),
                first.span,
            )
            .with_arg("issue", "coverage_unchecked"),
        ),
        Coverage::Missing(witness) if is_elige && witness.iter().all(Option::is_none) => {}
        Coverage::Missing(witness) => {
            let issue = match (scrutinees, witness.first()) {
                ([only], _) => match only.ty.map(|ty| space_for(ty, types, enum_variants)) {
                    Some(Space::Enum(_)) => "missing_variants",
                    Some(Space::Union(_)) => "missing_union_members",
                    _ => "missing_cases",
                },
                _ => "missing_cases",
            };
            errors.push(
                SemanticError::structured(SemanticErrorKind::NonExhaustiveMatch, first.span)
                    .with_arg("issue", issue)
                    .with_arg("missing", render_witness(&witness, types, names)),
            );
        }
    }
}

/// Spell a witness: one value for a single scrutinee, `(a, b)` for several.
fn render_witness(
    witness: &Witness,
    types: &TypeTable,
    names: Option<&CoverageNames<'_>>,
) -> String {
    let parts: Vec<String> = witness
        .iter()
        .map(|ctor| render_ctor(*ctor, types, names))
        .collect();
    match parts.as_slice() {
        [only] => only.clone(),
        _ => format!("({})", parts.join(", ")),
    }
}

/// Spell the null type using the reader pack (`none` in English, `nihil` in Latin).
/// Without a pack, use the canonical Latin type spelling rather than a diagnostic translation.
fn nil_type_surface(names: Option<&CoverageNames<'_>>) -> String {
    names.and_then(|names| names.locale_pack).map_or_else(
        || "nihil".to_owned(),
        |pack| {
            pack.type_surface(TypeBindingKind::Primitive(Primitive::Nihil))
                .to_owned()
        },
    )
}

/// Render one witness component; `None` is the open-space remainder, spelled `_`.
/// Definition/type number fallbacks keep diagnostics available without optional name sources.
fn render_ctor(ctor: Option<Ctor>, types: &TypeTable, names: Option<&CoverageNames<'_>>) -> String {
    let keyword = |latin: &'static str| -> String {
        names
            .and_then(|names| names.locale_pack)
            .map_or(latin, |pack| pack.contextual_keyword_surface(latin))
            .to_owned()
    };
    let def_name = |def_id: DefId| -> String {
        names
            .and_then(|names| {
                let symbol = names.resolver.get_symbol(def_id)?;
                Some(names.interner.resolve(symbol.name).to_owned())
            })
            .unwrap_or_else(|| format!("Def{}", def_id.0))
    };
    match ctor {
        None => "_".to_owned(),
        Some(Ctor::Bool(true)) => keyword("verum"),
        Some(Ctor::Bool(false)) => keyword("falsum"),
        Some(Ctor::Variant(def_id)) => def_name(def_id),
        Some(Ctor::Member(member)) if type_is_nil(member, types) => nil_type_surface(names),
        Some(Ctor::Member(member)) => match names {
            Some(names) => crate::format_faber_type(member, types, names.interner, &def_name),
            None => format!("Type{}", member.0),
        },
    }
}

/// Extract the variant definition carried by a variant head or a type-test candidate.
///
/// Alias wrappers are transparent. Payload subpatterns are not inspected, and this helper does
/// not check that the candidate belongs to a scrutinee's enum. `None` means no single variant head
/// is represented here, including `Or` alternatives, which callers must expand themselves.
#[must_use]
pub fn pattern_variant_id(pattern: &HirPattern) -> Option<DefId> {
    match pattern {
        HirPattern::Variant(def_id, _)
        | HirPattern::TypeTest {
            candidate: Some(def_id),
            ..
        } => Some(*def_id),
        HirPattern::Alias(_, _, inner) => pattern_variant_id(inner),
        _ => None,
    }
}

/// Whether a pattern can accept every value: a wildcard, bare binding, transparent alias, or
/// disjunction containing such a pattern. A type-test head is not treated as a catchall here even
/// if typechecking can show that its type equals the subject's type.
fn is_catchall_pattern(pattern: &HirPattern) -> bool {
    match pattern {
        HirPattern::Wildcard | HirPattern::Binding(_, _) => true,
        HirPattern::Alias(_, _, inner) => is_catchall_pattern(inner),
        HirPattern::Or(alternatives) => alternatives.iter().any(is_catchall_pattern),
        HirPattern::Variant(_, _)
        | HirPattern::TypeTest { .. }
        | HirPattern::Literal(_)
        | HirPattern::NegatedLiteral(_) => false,
    }
}

/// `casu nihil` lowers to a literal-nil pattern; an occurrence
/// counts as an explicit null arm and suppresses the wildcard-absorb warning.
fn is_null_literal_pattern(pattern: &HirPattern) -> bool {
    match pattern {
        HirPattern::Literal(radix_hir::HirLiteral::Nil) => true,
        HirPattern::Alias(_, _, inner) => is_null_literal_pattern(inner),
        _ => false,
    }
}

/// Whether a scrutinee type carries a null possibility that a
/// catchall would silently absorb. Nullable is written `T ∪ nihil` in Faber
/// and modeled as `Option(_)` or any `Union` containing `nihil`, possibly
/// wrapped in aliases, references, or applied generic arguments.
fn scrutinee_has_null_constituent(ty: TypeId, types: &TypeTable) -> bool {
    match types.get(ty) {
        Type::Option(_) => true,
        Type::Union(members) => {
            let nihil = types.primitive(Primitive::Nihil);
            members.contains(&nihil)
        }
        Type::Alias(_, resolved) => scrutinee_has_null_constituent(*resolved, types),
        Type::Ref(_, inner) => scrutinee_has_null_constituent(*inner, types),
        Type::Applied(base, _) => scrutinee_has_null_constituent(*base, types),
        _ => false,
    }
}

/// Identity key and source spelling of a value-literal pattern, so a repeated
/// `case` value is rejected at check instead of reaching MIR switch lowering.
///
/// Numeric and text-like kinds have distinct prefixes, so equal spellings of different kinds do
/// not collide. This is spelling comparison, not numeric constant equivalence. Interned literals
/// require `names`; unsupported kinds and alias-wrapped literals return `None`. Boolean and null
/// patterns participate in coverage but do not receive duplicate keys here.
fn literal_pattern_value(
    pattern: &HirPattern,
    names: Option<&CoverageNames<'_>>,
) -> Option<(String, String)> {
    use radix_hir::HirLiteral;
    let (negated, literal) = match pattern {
        HirPattern::Literal(literal) => (false, literal),
        HirPattern::NegatedLiteral(literal) => (true, literal),
        _ => return None,
    };
    let sign = if negated { "-" } else { "" };
    let (kind, spelling) = match literal {
        HirLiteral::Int(value) => ("int", value.to_string()),
        HirLiteral::BigInt(digits) => ("int", digits.to_string()),
        HirLiteral::Float(value) => ("float", value.to_string()),
        HirLiteral::FloatText { text, .. } => ("float", names?.interner.resolve(*text).to_owned()),
        HirLiteral::String(symbol) => ("string", format!("{:?}", names?.interner.resolve(*symbol))),
        HirLiteral::Ascii(symbol) => ("ascii", format!("{:?}", names?.interner.resolve(*symbol))),
        _ => return None,
    };
    let spelling = format!("{sign}{spelling}");
    Some((format!("{kind}:{spelling}"), spelling))
}

/// Expand only the immediate `Or` head for arm-local duplicate checks, preserving source order.
/// Alias wrappers and nested disjunctions are not recursively distributed by this helper.
fn pattern_alternatives(pattern: &HirPattern) -> Vec<&HirPattern> {
    match pattern {
        HirPattern::Or(alternatives) => alternatives.iter().collect(),
        _ => vec![pattern],
    }
}
