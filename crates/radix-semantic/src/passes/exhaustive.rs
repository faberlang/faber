//! Match admission and diagnostic rendering for typed HIR `discerne` expressions.
//!
//! Lowering supplies nonempty scrutinee lists, resolved pattern identities, and presentation IDs
//! distinguishing authored `elige` switches. The HIR, `TypeTable`, enum variant map, and optional
//! name sources must come from the same analysis. Typechecking owns pattern compatibility and
//! arity; this pass checks `omnia`, single-subject duplicate/reachability rules, and missing
//! coverage. `HirMatchArm` has no guards. The pattern-matrix computation lives in `coverage.rs`;
//! this module owns admission policy, diagnostic severity, and witness spelling.
//!
//! `collect_all_enum_variants` combines local declarations with resolver-owned imported and builtin
//! lists. A missing enum entry leaves its constructor space unknown, rather than empty. The pass
//! borrows its inputs without rewriting HIR or exporting analysis tables: `check` returns findings,
//! including warnings. Unsupported coverage shapes and catchalls absorbing null warn; missing
//! cases, duplicates, invalid `omnia` forms, and arms after a catchall are errors. Upstream-owned
//! failures can skip coverage, so even `Ok(())` does not certify every recovered match. Open-space
//! `elige` permits an implicit miss; closed spaces still require coverage.
//!
//! The coordinator in `crate::analyze_with_cli` enables this check through `PassConfig` after
//! definite assignment and then runs `return_path`, even if earlier checks have findings.
//! `discerne_definitely_covered` supplies the stricter, diagnostic-free total-coverage query to
//! return-path analysis and HIR-to-MIR control-flow lowering in
//! `radix-mir-lower/src/lower/discerne.rs`. It does not equate an admitted implicit miss with total
//! coverage. No file I/O, process launch, or source-program execution occurs here.

use super::coverage::{Coverage, Ctor, Space, Witness, coverage, policy_coverage, space_for};
use crate::locale::{LocalePack, TypeBindingKind};
use crate::{
    Primitive, Resolver, SemanticError, SemanticErrorKind, Type, TypeId, TypeTable, WarningKind,
};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr, walk_function, walk_item};
use radix_hir::{
    DefId, HirExpression, HirExpressionKind, HirId, HirItemKind, HirMatchArm, HirModule,
    HirPattern, HirPolicyDispatchArm, HirPolicyPattern, HirTypeParam, HirTypeParamDomain,
};
use radix_lexer::{Interner, Span, Symbol};

/// Borrowed name sources for coverage witnesses and spelling-based literal duplicate keys.
///
/// The resolver and interner must belong to the same analysis as the HIR and type arena passed to
/// `check`. They affect spelling, not which constructors cover a value. In particular, omitting
/// these sources also omits duplicate keys for interned literals; it is not only a display choice.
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
/// Supply resolved, arity-correct patterns and valid type IDs from `types`. `enum_variants` maps
/// enum definitions to complete visible variant lists, in declaration order; a missing entry
/// leaves that enum's space unknown, whereas an empty vector represents a known empty space.
/// These are definition IDs, not scrutinee type IDs.
///
/// `elige_ids` contains the HIR expression IDs recorded by lowering's `elige_expr_ids`
/// presentation witness. An empty set treats every match as authored `discerne`. Marked matches
/// bypass the multi-subject open-value restriction and allow an unnamed open-space miss, but
/// still undergo duplicate, `omnia`, and closed-space coverage checks.
///
/// `names` supplies witness spellings and duplicate keys for interned literals. `None` falls back
/// to Latin keywords and numeric definition/type labels, and disables duplicate detection for
/// literal kinds that need an interner. Inputs are not modified and no side table is produced.
/// `Ok(())` means no findings were emitted, not that coverage was computable for every match.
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
        policy_domains: Vec::new(),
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
/// function does not reconstruct them or certify the producer's complete enum. No names or files
/// are loaded. Vector order is preserved and can select the first missing witness; hash-map
/// iteration order has no coverage meaning. An empty map means neither source supplied an enum,
/// while an empty value remains a known enum list with no exposed variants.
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
    /// Arena for scrutinee classification and semantic equality of type-test heads.
    types: &'a TypeTable,
    /// Enum definition to visible variant definitions; missing entries must remain unknown.
    enum_variants: &'a FxHashMap<DefId, Vec<DefId>>,
    /// Authored switch identities, which cannot be recovered from `Discerne` structure alone.
    elige_ids: &'a FxHashSet<HirId>,
    /// Optional spelling inputs; also needed for interned-literal duplicate keys.
    names: Option<&'a CoverageNames<'a>>,
    /// Lexical stack of enclosing bounded `via` policy parameter domains (struct then function).
    policy_domains: Vec<FxHashMap<Symbol, Vec<Symbol>>>,
    /// Findings in match visitation order, including warnings rather than only hard errors.
    errors: Vec<SemanticError>,
}

/// Extract bounded `via` policy domains from an enclosing generic parameter row.
pub(crate) fn policy_domains_from_params(
    params: &[HirTypeParam],
) -> FxHashMap<Symbol, Vec<Symbol>> {
    params
        .iter()
        .filter_map(|param| {
            let members = match param.domain.as_ref()? {
                HirTypeParamDomain::Named { members, .. }
                | HirTypeParamDomain::Members(members) => members.clone(),
            };
            Some((param.name, members))
        })
        .collect()
}

/// Combine enclosing struct and function policy domains (function params shadow struct params).
pub(crate) fn combined_policy_domains(
    struct_params: &[HirTypeParam],
    func_params: &[HirTypeParam],
) -> FxHashMap<Symbol, Vec<Symbol>> {
    let mut map = policy_domains_from_params(struct_params);
    map.extend(policy_domains_from_params(func_params));
    map
}

impl ExhaustiveChecker<'_> {
    fn lookup_policy_domain(&self, param: Symbol) -> Option<Vec<Symbol>> {
        self.policy_domains
            .iter()
            .rev()
            .find_map(|layer| layer.get(&param).cloned())
    }
}

impl HirVisitor for ExhaustiveChecker<'_> {
    fn visit_item(&mut self, item: &radix_hir::HirItem) {
        if let HirItemKind::Struct(strukt) = &item.kind {
            self.policy_domains
                .push(policy_domains_from_params(&strukt.type_params));
            walk_item(self, item);
            self.policy_domains.pop();
        } else {
            walk_item(self, item);
        }
    }

    fn visit_function(&mut self, func: &radix_hir::HirFunction) {
        if func.field_walk_template {
            return;
        }
        self.policy_domains
            .push(policy_domains_from_params(&func.type_params));
        walk_function(self, func);
        self.policy_domains.pop();
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Match {
                scrutinees,
                arms,
                exhaustive,
            } => {
                // Admission and coverage are independent: a refused `omnia` shape must not hide a
                // missing-case finding. Keep their diagnostic order stable within each match.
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
            HirExpressionKind::PolicyDispatch {
                param,
                param_span,
                arms,
                exhaustive,
            } => {
                if let Some(domain_members) = self.lookup_policy_domain(*param) {
                    check_policy_dispatch(
                        &domain_members,
                        *param_span,
                        arms,
                        *exhaustive,
                        self.types,
                        self.names,
                        &mut self.errors,
                    );
                }
            }
            _ => {}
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
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::MatchSubjectNotInClosedSet,
                    SemanticErrorKind::TypeMismatch,
                    subject.span,
                )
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
                | Primitive::String
                | Primitive::Int
                | Primitive::Float
                | Primitive::Bytes
                | Primitive::Regex
                | Primitive::Json
                | Primitive::Value
                | Primitive::Instant
        ),
        Type::SizedNumeric(..)
        | Type::ModularWord(_)
        | Type::SaturatingWord(_)
        | Type::RangedInt { .. }
        | Type::PolicyFloat(..)
        | Type::SizedInstant(_)
        | Type::BoundedString { .. }
        | Type::BoundedAscii { .. }
        | Type::BoundedBytes { .. }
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
/// together. Variant payloads are deliberately ignored by the duplicate key, so two heads naming
/// the same variant are duplicates even if their payload patterns differ. These checks do not
/// attempt general pattern usefulness or payload overlap, and run only for a typed single subject.
fn check_match(
    scrutinees: &[HirExpression],
    arms: &[HirMatchArm],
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
            errors.push(SemanticError::from_id(
                radix_diagnostics::DiagnosticId::AfterCatchall,
                SemanticErrorKind::UnreachablePattern,
                arm.span,
            ));
            continue;
        }

        if arm.patterns.is_empty() {
            continue;
        }

        // Reachability here is arm-granular: a catchall's siblings are checked, but no pattern
        // in a later arm can add coverage or make null handling explicit for this warning.
        for pattern in arm.patterns.iter().flat_map(pattern_alternatives) {
            if let Some(def_id) = pattern_variant_id(pattern) {
                if !covered.insert(def_id) {
                    errors.push(SemanticError::from_id(
                        radix_diagnostics::DiagnosticId::DuplicateVariant,
                        SemanticErrorKind::PatternDuplicate,
                        arm.span,
                    ));
                }
            } else if let Some(member) = pattern_type_id(pattern) {
                if covered_members
                    .iter()
                    .copied()
                    .any(|covered| types.equals(covered, member))
                {
                    errors.push(SemanticError::from_id(
                        radix_diagnostics::DiagnosticId::DuplicateTypePattern,
                        SemanticErrorKind::PatternDuplicate,
                        arm.span,
                    ));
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
                        SemanticError::from_id(
                            radix_diagnostics::DiagnosticId::DuplicateLiteral,
                            SemanticErrorKind::PatternDuplicate,
                            arm.span,
                        )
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
            SemanticError::from_id(
                radix_diagnostics::DiagnosticId::WildcardAbsorbsNull,
                SemanticErrorKind::Warning(WarningKind::WildcardAbsorbsNull),
                span,
            )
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
    arms: &[HirMatchArm],
    types: &TypeTable,
    errors: &mut Vec<SemanticError>,
) -> bool {
    if scrutinees.len() != 1 {
        errors.push(
            SemanticError::from_id(
                radix_diagnostics::DiagnosticId::SingleEnumScrutinee,
                SemanticErrorKind::OmniaRequiresEnum,
                scrutinees[0].span,
            )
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
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::EnumScrutinee,
                    SemanticErrorKind::OmniaRequiresEnum,
                    scrutinees[0].span,
                )
                .with_arg("keyword", "omnia"),
            );
        }
        return true;
    }
    // Reject any catchall, including one hidden in aliases or disjunctions alongside named
    // variants. Looking only for an all-catchall arm would break the explicit-enumeration
    // promise. Other invalid pattern heads remain typechecking's responsibility; this helper
    // does not establish independently that every non-catchall head names a variant.
    for arm in arms {
        if !arm.patterns.is_empty() && arm.patterns.iter().any(is_catchall_pattern) {
            errors.push(
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::CatchallArm,
                    SemanticErrorKind::OmniaForbidsCatchall,
                    arm.span,
                )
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
/// Members of an existing union are cloned as stored, not recursively flattened or deduplicated.
/// IDs must be valid in `types`, and wrapper chains must terminate.
pub(crate) fn union_members_from_type(ty: TypeId, types: &TypeTable) -> Option<Vec<TypeId>> {
    match types.get(ty) {
        Type::Union(members) => Some(members.clone()),
        Type::Option(inner) => {
            let mut members =
                union_members_from_type(*inner, types).unwrap_or_else(|| vec![*inner]);
            members.push(types.primitive(Primitive::None));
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
        HirPattern::Family {
            resolved: Some(ty), ..
        } => Some(*ty),
        HirPattern::Alias(_, _, inner) => pattern_type_id(inner),
        _ => None,
    }
}

/// Recognize only the primitive null type; callers supply normalized member IDs where needed.
fn type_is_nil(ty: TypeId, types: &TypeTable) -> bool {
    matches!(types.get(ty), Type::Primitive(Primitive::None))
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
/// This query does not check duplicates, `omnia`, or admission rules for multi-subject matches. A
/// missing enum-map entry is not an empty enum: without a catchall, the engine may be unable to
/// establish total coverage.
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
    arms: &[HirMatchArm],
    types: &TypeTable,
    enum_variants: &FxHashMap<DefId, Vec<DefId>>,
) -> bool {
    matches!(
        coverage(scrutinees, arms, types, enum_variants),
        Coverage::Covered
    )
}

/// Whether `arms` exhaustively cover every member of `param`'s bounded policy domain.
pub(crate) fn policy_dispatch_definitely_covered(
    param: Symbol,
    arms: &[HirPolicyDispatchArm],
    policy_domains: &FxHashMap<Symbol, Vec<Symbol>>,
    types: &TypeTable,
) -> bool {
    if arms.iter().any(|arm| arm.pattern.is_catchall()) {
        return true;
    }
    let Some(domain_members) = policy_domains.get(&param) else {
        return false;
    };
    matches!(
        policy_coverage(domain_members, arms, types),
        Coverage::Covered
    )
}

/// Check `omnia`, duplicate members, arm reachability, and domain coverage on `discerne P`.
fn check_policy_dispatch(
    domain_members: &[Symbol],
    param_span: Span,
    arms: &[HirPolicyDispatchArm],
    exhaustive: bool,
    types: &TypeTable,
    names: Option<&CoverageNames<'_>>,
    errors: &mut Vec<SemanticError>,
) {
    fn check_pattern_duplicates(
        pattern: &HirPolicyPattern,
        arm_span: Span,
        covered: &mut FxHashSet<Symbol>,
        has_catchall: &mut bool,
        errors: &mut Vec<SemanticError>,
    ) {
        match pattern {
            HirPolicyPattern::Member(member) => {
                if !covered.insert(*member) {
                    errors.push(SemanticError::from_id(
                        radix_diagnostics::DiagnosticId::DuplicateVariant,
                        SemanticErrorKind::PatternDuplicate,
                        arm_span,
                    ));
                }
            }
            HirPolicyPattern::Wildcard => {
                *has_catchall = true;
            }
            HirPolicyPattern::Or(alternatives) => {
                for alternative in alternatives {
                    check_pattern_duplicates(alternative, arm_span, covered, has_catchall, errors);
                }
            }
        }
    }

    if exhaustive {
        for arm in arms {
            if arm.pattern.is_catchall() {
                errors.push(
                    SemanticError::from_id(
                        radix_diagnostics::DiagnosticId::CatchallArm,
                        SemanticErrorKind::OmniaForbidsCatchall,
                        arm.span,
                    )
                    .with_arg("keyword", radix_lexer::KeywordId::Omnia.canonical_key()),
                );
            }
        }
    }

    let mut covered = FxHashSet::default();
    let mut has_catchall = false;
    for arm in arms {
        if has_catchall {
            errors.push(SemanticError::from_id(
                radix_diagnostics::DiagnosticId::AfterCatchall,
                SemanticErrorKind::UnreachablePattern,
                arm.span,
            ));
            continue;
        }
        check_pattern_duplicates(
            &arm.pattern,
            arm.span,
            &mut covered,
            &mut has_catchall,
            errors,
        );
    }

    if let Coverage::Missing(witness) = policy_coverage(domain_members, arms, types) {
        errors.push(
            SemanticError::from_id(
                radix_diagnostics::DiagnosticId::MissingCases,
                SemanticErrorKind::NonExhaustiveMatch,
                param_span,
            )
            .with_arg("missing", render_witness(&witness, types, names)),
        );
    }
}

/// Report missing or uncomputable coverage for one match.
///
/// `elige` is a value switch: without `ceterum`, a value outside its cases runs no arm. Over an
/// open space such as numbers or text, that implicit default is the construct's meaning, not a
/// gap, so an `elige` whose only witness is "any other value" is accepted. Closed spaces (enum
/// variants, `verum`/`falsum`, union members) are checked for `elige` exactly as for `discerne`.
///
/// `Skipped` remains silent because typechecking owns the missing-type or arity failure;
/// `Unchecked` warns rather than asserting a missing value. A missing witness supplies one
/// combination, not a list of all uncovered constructors.
fn check_coverage(
    scrutinees: &[HirExpression],
    arms: &[HirMatchArm],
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
        Coverage::Unchecked => errors.push(SemanticError::from_id(
            radix_diagnostics::DiagnosticId::CoverageUnchecked,
            SemanticErrorKind::Warning(WarningKind::CoverageUnchecked),
            first.span,
        )),
        Coverage::Missing(witness) if is_elige && witness.iter().all(Option::is_none) => {}
        Coverage::Missing(witness) => {
            let id = match (scrutinees, witness.first()) {
                ([only], _) => match only.ty.map(|ty| space_for(ty, types, enum_variants)) {
                    Some(Space::Enum(_)) => radix_diagnostics::DiagnosticId::MissingVariants,
                    Some(Space::Union(_)) => radix_diagnostics::DiagnosticId::MissingUnionMembers,
                    _ => radix_diagnostics::DiagnosticId::MissingCases,
                },
                _ => radix_diagnostics::DiagnosticId::MissingCases,
            };
            errors.push(
                SemanticError::from_id(id, SemanticErrorKind::NonExhaustiveMatch, first.span)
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
            pack.type_surface(TypeBindingKind::Primitive(Primitive::None))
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
        Some(Ctor::PolicyMember(symbol)) => names
            .map(|names| names.interner.resolve(symbol).to_owned())
            .unwrap_or_else(|| format!("Policy{}", symbol.0)),
        Some(Ctor::Member(member)) if type_is_nil(member, types) => nil_type_surface(names),
        Some(Ctor::Member(member)) => match names {
            Some(names) => crate::format_faber_type_for_locale(
                member,
                types,
                names.interner,
                names.locale_pack,
                &def_name,
            ),
            None => format!("Type{}", member.0),
        },
    }
}

/// Extract the variant definition carried by a variant head or a type-test candidate.
///
/// Alias wrappers are transparent. Payload subpatterns are not inspected, and this helper does
/// not check that the candidate belongs to a scrutinee's enum. `None` means no single variant head
/// is represented here, including `Or` alternatives, which callers must expand themselves. The
/// returned ID is copied semantic identity, not a lookup or validation result; extracting it
/// does not require a type arena or resolver and emits no diagnostics.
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
        | HirPattern::Family { .. }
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

/// Whether a peeled scrutinee is an option or has a direct primitive-null union member.
///
/// Aliases, references, and applications around the scrutinee are transparent. Union members are
/// tested by ID, not peeled individually: this relies on their stored representation and is not
/// a recursive nullability computation. A bare primitive-null subject itself returns `false`.
fn scrutinee_has_null_constituent(ty: TypeId, types: &TypeTable) -> bool {
    match types.get(ty) {
        Type::Option(_) => true,
        Type::Union(members) => {
            let nihil = types.primitive(Primitive::None);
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
/// require `names`; unsupported kinds return `None`. Boolean and null patterns participate in
/// coverage but do not receive duplicate keys here.
fn literal_pattern_value(
    pattern: &HirPattern,
    names: Option<&CoverageNames<'_>>,
) -> Option<(String, String)> {
    use radix_hir::HirLiteral;
    let (negated, literal) = match pattern {
        HirPattern::Literal(literal) => (false, literal),
        HirPattern::NegatedLiteral(literal) => (true, literal),
        HirPattern::Alias(_, _, inner) => return literal_pattern_value(inner, names),
        _ => return None,
    };
    let sign = if negated { "-" } else { "" };
    let (kind, spelling) = match literal {
        HirLiteral::Int(value) | HirLiteral::IntText { value, .. } => ("int", value.to_string()),
        HirLiteral::BigInt(digits) => ("int", digits.to_string()),
        HirLiteral::Infinity => ("infinity", "∞".to_owned()),
        HirLiteral::NaN => ("nan", "NaN".to_owned()),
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
