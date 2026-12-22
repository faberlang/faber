//! Concrete HIR instance materialization for numeric-generic host functions.
//!
//! Executable targets cannot emit a `float F`, `signed I` or `unsigned U` generic parameter
//! without a concrete width (`f16`..`f64`, `i8`..`i64`, `u8`..`u64`). On non-source-preserving
//! routes, this pass:
//! 1. Refuses cross-module calls to exported float-generic functions with
//!    `SEM011 numeric_param_cross_module_unspecialized`.
//! 2. Delegates to `air_specialize::specialize_numeric_hosts` to clone each same-module
//!    numeric-generic non-kernel function per concrete witness, name clones `<name>__<width>`,
//!    retarget concrete calls, and remove templates with no remaining symbolic callers.
//! 3. Applies the concrete compile-time store rule to every new instance.

use super::air_specialize::{
    AirSpecializationReport, AirSpecializationRequest, SpecializationSelector, specialize_checked,
};
pub use super::operator_policy_validate::validate_specialized_operator_policies;
use crate::{
    RadixLaneMetadata, Resolver, SemanticError, SemanticErrorKind, SymbolKind, Type,
    TypeParamConstraint, TypeTable,
};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut, walk_stmt};
use radix_hir::{
    DefId, HirConst, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind,
    HirLocal, HirModule, HirStatement, HirStatementKind, HirStatic,
};
use radix_lexer::{Interner, Span};
use std::collections::VecDeque;

use super::local_constants::LocalConstantFact;

use radix_diagnostics::DiagnosticId;

/// Issue name for cross-module numeric-generic calls that have no package specialization route.
pub const ISSUE_CROSS_MODULE_UNSPECIALIZED: &str = "numeric_param_cross_module_unspecialized";
/// Same diagnostic ID the concrete store rule reports for a constant outside its slot.
const ISSUE_STORE_CONSTANT_OUT_OF_RANGE: DiagnosticId = DiagnosticId::StoreConstantOutOfRange;
/// Same diagnostic ID concrete decimal typing reports for out-of-range or over-precise literals.
const ISSUE_DECIMAL_LITERAL_OUT_OF_RANGE: DiagnosticId = DiagnosticId::DecimalLiteralOutOfRange;
/// Concrete bits refusals re-applied to `bits B` instances (same identities as `typecheck::bits`).
const ISSUE_BITS_LITERAL_OUT_OF_RANGE: DiagnosticId = DiagnosticId::BitsLiteralOutOfRange;
const ISSUE_BITS_CONVERSION_WIDTH_MISMATCH: DiagnosticId =
    DiagnosticId::BitsConversionWidthMismatch;
const ISSUE_BITS_VIA_CLAUSE_REQUIRED: DiagnosticId = DiagnosticId::BitsViaClauseRequired;
const ISSUE_BITS_VIA_CLAUSE_NOT_ALLOWED: DiagnosticId = DiagnosticId::BitsViaClauseNotAllowed;
/// Same diagnostic ID the concrete `bN ↦ numerus` rule reports without a failure route.
const ISSUE_FAILABLE_CONVERSION_REQUIRES_HANDLER: DiagnosticId =
    DiagnosticId::FailableConversionRequiresHandler;

/// Bit width of a fixed binary scalar (`bN`, `iN`, `uN`, `fN`); `None` for anything else.
fn fixed_bit_width(types: &TypeTable, ty: radix_types::TypeId) -> Option<u32> {
    use radix_types::NumericWidth as W;
    match types.get(ty) {
        Type::Bits(width) => Some(width.bits()),
        Type::SizedNumeric(_, width) => match width {
            W::I8 | W::U8 => Some(8),
            W::I16 | W::U16 | W::F16 | W::BF16 => Some(16),
            W::I32 | W::U32 | W::F32 => Some(32),
            W::I64 | W::U64 | W::F64 | W::D64 => Some(64),
            W::SignedBits(bits) | W::UnsignedBits(bits) => Some(u32::from(*bits)),
            W::FloatBits(format) => Some(u32::from(format.total_bits())),
            W::DecimalBits(format) => Some(u32::from(format.bits())),
            W::Inf => None,
        },
        _ => None,
    }
}

/// Refuses cross-module float-generic calls and specializes same-module float-generic
/// non-kernel host functions into concrete `<name>__<width>` HIR instances.
///
/// # Errors
///
/// Returns `SEM011 numeric_param_cross_module_unspecialized` diagnostics for every cross-module
/// call to an exported float-generic function in `hir`, or the witness-time faults of the
/// owning unit's deferred local constants.
pub fn specialize(
    hir: &mut HirModule,
    resolver: &Resolver,
    lanes: &mut RadixLaneMetadata,
    types: &mut TypeTable,
    interner: &mut Interner,
    facts: &[LocalConstantFact],
) -> Result<AirSpecializationReport, Vec<SemanticError>> {
    specialize_with_kernels(hir, resolver, lanes, types, interner, false, facts)
}

/// Refuses cross-module numeric-generic calls and specializes same-module numeric-generic
/// functions (and kernels when `include_kernels` is true) into concrete `<name>__<width>`
/// HIR instances.
///
/// # Errors
///
/// Returns `SEM011 numeric_param_cross_module_unspecialized` diagnostics for cross-module calls,
/// instance store/bits range diagnostics on concrete clones, or the witness-time faults of
/// the owning unit's deferred local constants.
pub fn specialize_with_kernels(
    hir: &mut HirModule,
    resolver: &Resolver,
    lanes: &mut RadixLaneMetadata,
    types: &mut TypeTable,
    interner: &mut Interner,
    include_kernels: bool,
    facts: &[LocalConstantFact],
) -> Result<AirSpecializationReport, Vec<SemanticError>> {
    specialize_with_options(
        hir,
        resolver,
        lanes,
        types,
        interner,
        include_kernels,
        true,
        true,
        facts,
    )
}

/// Specializes same-module numeric-generic functions (and kernels when `include_kernels` is true)
/// into concrete `<name>__<width>` HIR instances.
///
/// When `refuse_cross_module` is `true`, cross-module calls to numeric-generic functions are
/// refused with `SEM011 numeric_param_cross_module_unspecialized`. When `remove_unused_templates`
/// is `false`, unreferenced numeric-generic templates are retained so package analysis can
/// extract exported file interfaces or materialize cross-module instances before pruning.
///
/// # Errors
///
/// Returns `SEM011 numeric_param_cross_module_unspecialized` diagnostics for cross-module calls
/// when `refuse_cross_module` is `true`, instance store/bits range diagnostics on clones, or
/// the witness-time faults of the owning unit's deferred local constants.
#[allow(clippy::too_many_arguments)]
pub fn specialize_with_options(
    hir: &mut HirModule,
    resolver: &Resolver,
    lanes: &mut RadixLaneMetadata,
    types: &mut TypeTable,
    interner: &mut Interner,
    include_kernels: bool,
    refuse_cross_module: bool,
    remove_unused_templates: bool,
    facts: &[LocalConstantFact],
) -> Result<AirSpecializationReport, Vec<SemanticError>> {
    specialize_with_options_and_locale(
        hir,
        resolver,
        lanes,
        types,
        interner,
        include_kernels,
        refuse_cross_module,
        remove_unused_templates,
        None,
        facts,
    )
}

/// Like [`specialize_with_options`], accepting the reader locale pack so localized
/// conversion policy bindings resolve and canonicalize against the active surface.
///
/// `facts` are the local-constant admission facts of the owning unit
/// (`local_constants::check` on the same HIR, presentation, types and resolver).
/// Every deferred width-dependent local in a new instance is re-evaluated with its
/// witness here, so an instance with a faulty or unfolded initializer is never
/// published; every specialization entry point routes through this gate.
///
/// # Errors
///
/// Returns cross-module numeric-generic refusals, instance store/bits range diagnostics,
/// `SEM016 conversio_via_policy_param_mismatch` when a specialized conversion `via`
/// policy binding is rejected by the real conversion checker's template verdicts, or
/// the witness-time semantic diagnostics of the re-evaluated locals.
#[allow(clippy::too_many_arguments)]
pub fn specialize_with_options_and_locale(
    hir: &mut HirModule,
    resolver: &Resolver,
    lanes: &mut RadixLaneMetadata,
    types: &mut TypeTable,
    interner: &mut Interner,
    include_kernels: bool,
    refuse_cross_module: bool,
    remove_unused_templates: bool,
    locale_pack: Option<&crate::LocalePack>,
    facts: &[LocalConstantFact],
) -> Result<AirSpecializationReport, Vec<SemanticError>> {
    if refuse_cross_module {
        let errors = collect_cross_module_calls(hir, resolver, types, interner);
        if !errors.is_empty() {
            return Err(errors);
        }
    }
    let selector = if include_kernels {
        SpecializationSelector::NumericAll
    } else {
        SpecializationSelector::NumericHost
    };
    materialize_checked(
        hir,
        lanes,
        types,
        interner,
        resolver,
        locale_pack,
        facts,
        &[],
        selector,
        remove_unused_templates,
    )
}

/// Materialize same-unit calls and explicit package requests with the owning
/// unit's constant obligations. Run policy checks before folding the expressions
/// they inspect. With witness obligations, worklist clones and call rewrites
/// are staged until every concrete instance has passed validation.
///
/// # Errors
/// Returns the original semantic faults when a concrete witness is invalid.
#[allow(clippy::too_many_arguments)]
pub fn materialize_checked(
    hir: &mut HirModule,
    lanes: &mut RadixLaneMetadata,
    types: &mut TypeTable,
    interner: &mut Interner,
    resolver: &Resolver,
    locale_pack: Option<&crate::LocalePack>,
    facts: &[LocalConstantFact],
    requests: &[AirSpecializationRequest],
    selector: SpecializationSelector,
    remove_unused_templates: bool,
) -> Result<AirSpecializationReport, Vec<SemanticError>> {
    let materialize = |hir: &mut HirModule,
                       lanes: &mut RadixLaneMetadata,
                       types: &mut TypeTable,
                       interner: &mut Interner| {
        let mut report = specialize_checked(
            hir,
            lanes,
            types,
            interner,
            requests,
            selector,
            remove_unused_templates,
            locale_pack,
            resolver,
        );
        let mut errors = check_instance_constant_stores(hir, &report, types, interner, resolver);
        errors.extend(validate_specialized_conversion_policies(
            hir,
            &report,
            types,
            interner,
            locale_pack,
        ));
        errors.extend(validate_specialized_operator_policies(
            hir,
            &report,
            types,
            interner,
            locale_pack,
        ));
        if errors.is_empty() {
            canonicalize_specialized_intrinsic_policies(hir, &report, types, interner, locale_pack);
        }
        if errors.is_empty() {
            errors.extend(check_instance_local_constants(
                hir,
                &mut report,
                types,
                interner,
                resolver,
                facts,
            ));
        }
        if errors.is_empty() {
            // Constant folding can replace cloned subtrees after specialization. Do not
            // transfer facts for owners that no longer exist in the retained HIR.
            struct LiveExprs(handroll::FxHashSet<radix_hir::HirId>);
            impl radix_hir::visit::HirVisitor for LiveExprs {
                fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
                    self.0.insert(expr.id);
                    radix_hir::visit::walk_expr(self, expr);
                }
            }
            let mut live = LiveExprs(handroll::FxHashSet::default());
            radix_hir::visit::HirVisitor::visit_program(&mut live, hir);
            for pairs in &mut report.cloned_expr_ids {
                pairs.retain(|(_, fresh)| live.0.contains(fresh));
            }
            Ok(report)
        } else {
            Err(errors)
        }
    };
    if facts.is_empty() {
        return materialize(hir, lanes, types, interner);
    }
    let mut staged_hir = hir.clone();
    let mut staged_lanes = lanes.clone();
    let report = materialize(&mut staged_hir, &mut staged_lanes, types, interner)?;
    *hir = staged_hir;
    *lanes = staged_lanes;
    Ok(report)
}

/// Normalize concrete builtin policy words substituted into intrinsic method
/// calls inside newly materialized instances (`scatter`, `sort`, `sorted`,
/// `argsort`, `topk`, `bisect`).
///
/// Listed `[...]` policy domains keep their authored literal spellings in
/// declarations, specialization keys, and pattern matching; built-in intrinsic
/// consumers interpret those words contextually in the owning unit's active
/// locale pack and hand canonical carriers to downstream AIR/MIR/codegen passes.
fn canonicalize_specialized_intrinsic_policies(
    hir: &mut HirModule,
    report: &AirSpecializationReport,
    types: &mut TypeTable,
    interner: &mut Interner,
    locale_pack: Option<&crate::LocalePack>,
) {
    if report.instance_defs.is_empty() {
        return;
    }
    let instances: FxHashSet<DefId> = report.instance_defs.iter().map(|(_, def)| *def).collect();
    let mut normalizer = IntrinsicPolicyNormalizer {
        types,
        interner,
        locale_pack,
        remaining_policy_params: FxHashSet::default(),
    };
    for item in &mut hir.items {
        if instances.contains(&item.def_id)
            && let radix_hir::HirItemKind::Function(function) = &mut item.kind
        {
            normalizer.remaining_policy_params = function
                .type_params
                .iter()
                .filter(|param| param.kind == radix_syntax::GenericParamKind::Policy)
                .map(|param| param.name)
                .collect();
            normalizer.visit_function_mut(function);
        }
    }
}

struct IntrinsicPolicyNormalizer<'a> {
    types: &'a mut TypeTable,
    interner: &'a mut Interner,
    locale_pack: Option<&'a crate::LocalePack>,
    remaining_policy_params: FxHashSet<radix_lexer::Symbol>,
}

impl IntrinsicPolicyNormalizer<'_> {
    fn canonical_word_for_method(
        &self,
        receiver_ty: Option<radix_types::TypeId>,
        method: radix_lexer::Symbol,
        word: &str,
    ) -> Option<&'static str> {
        let method_id =
            radix_intrinsics::IntrinsicId::from_canonical_key(self.interner.resolve(method))?;
        let receiver_kind = receiver_ty.map(|ty| {
            let (_, inner) = self.types.peel_access_marker(ty);
            self.types.get(inner)
        });
        match method_id {
            radix_intrinsics::IntrinsicId::Scatter
                if matches!(receiver_kind, Some(Type::Tensor(_, _))) =>
            {
                crate::lower::policy_domain::canonical_builtin_policy_word(word, self.locale_pack)
            }
            radix_intrinsics::IntrinsicId::Sort
            | radix_intrinsics::IntrinsicId::Sorted
            | radix_intrinsics::IntrinsicId::Argsort
            | radix_intrinsics::IntrinsicId::TopK
                if matches!(
                    receiver_kind,
                    Some(Type::Array(_) | Type::BoundedArray { .. })
                ) =>
            {
                crate::lower::policy_domain::canonical_direction_policy_word(word, self.locale_pack)
                    .filter(|canonical| {
                        matches!(
                            radix_lexer::KeywordId::from_canonical_key(canonical),
                            Some(
                                radix_lexer::KeywordId::Ascendens
                                    | radix_lexer::KeywordId::Descendens
                            )
                        )
                    })
            }
            radix_intrinsics::IntrinsicId::Bisect
                if matches!(
                    receiver_kind,
                    Some(Type::Array(_) | Type::BoundedArray { .. })
                ) =>
            {
                crate::lower::policy_domain::canonical_direction_policy_word(word, self.locale_pack)
                    .filter(|canonical| {
                        matches!(
                            radix_lexer::KeywordId::from_canonical_key(canonical),
                            Some(
                                radix_lexer::KeywordId::Inferior | radix_lexer::KeywordId::Superior
                            )
                        )
                    })
            }
            _ => None,
        }
    }
}

impl HirVisitorMut for IntrinsicPolicyNormalizer<'_> {
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        if let HirExpressionKind::MethodCall(receiver, method, type_args, _, _) = &mut expr.kind {
            let receiver_ty = receiver.ty;
            let method_sym = *method;
            for ty in type_args.iter_mut() {
                let Type::Param(sym) = *self.types.get(*ty) else {
                    continue;
                };
                let Some(word) = radix_types::parse_explicit_policy(self.interner.resolve(sym))
                    .map(str::to_owned)
                else {
                    continue;
                };
                if self
                    .interner
                    .lookup(&word)
                    .is_some_and(|operand| self.remaining_policy_params.contains(&operand))
                {
                    continue;
                }
                if let Some(canonical) =
                    self.canonical_word_for_method(receiver_ty, method_sym, &word)
                    && canonical != word
                {
                    let marked = self
                        .interner
                        .intern(&radix_types::spell_explicit_policy(canonical));
                    *ty = self.types.intern(Type::Param(marked));
                }
            }
        }
        walk_expr_mut(self, expr);
    }
}

/// Validate concrete conversion `via` policy bindings substituted by specialization
/// against the per-expression verdicts recorded by the real conversion checker during
/// template typechecking.
///
/// Accepted localized policy words are normalized to their canonical keyword key so
/// downstream MIR/codegen backends see the same spelling as direct `via` clauses.
pub fn validate_specialized_conversion_policies(
    hir: &mut HirModule,
    report: &AirSpecializationReport,
    types: &TypeTable,
    interner: &mut Interner,
    locale_pack: Option<&crate::LocalePack>,
) -> Vec<SemanticError> {
    if report.conversion_policy_exprs.is_empty() {
        return Vec::new();
    }
    let instances: FxHashSet<DefId> = report.instance_defs.iter().map(|(_, def)| *def).collect();
    let targets: FxHashSet<HirId> = report.conversion_policy_exprs.iter().copied().collect();
    let mut validator = ConversionPolicyValidator {
        types,
        interner,
        locale_pack,
        targets,
        errors: Vec::new(),
    };
    for item in &mut hir.items {
        if instances.contains(&item.def_id)
            && let radix_hir::HirItemKind::Function(function) = &mut item.kind
        {
            validator.visit_function_mut(function);
        }
    }
    validator.errors
}

struct ConversionPolicyValidator<'a> {
    types: &'a TypeTable,
    interner: &'a mut Interner,
    locale_pack: Option<&'a crate::LocalePack>,
    targets: FxHashSet<HirId>,
    errors: Vec<SemanticError>,
}

impl ConversionPolicyValidator<'_> {
    fn validate_params(&mut self, expr_id: HirId, params: &mut [radix_lexer::Symbol], span: Span) {
        let mask = self
            .types
            .conversion_policy_verdicts
            .get(&expr_id.0)
            .copied()
            .unwrap_or(0);
        for param in params {
            let raw = self.interner.resolve(*param).to_owned();
            if radix_types::parse_explicit_policy(&raw).is_some() {
                continue;
            }
            let policy = match self.locale_pack {
                Some(pack) => crate::locale::conversion_policy_word(pack, &raw),
                None => radix_syntax::ConversionPolicy::from_key(&raw),
            };
            if let Some(policy) = policy
                && (mask & policy.bit()) != 0
            {
                let canonical = policy.keyword_key();
                if raw != canonical {
                    *param = self.interner.intern(canonical);
                }
            } else {
                self.errors.push(
                    SemanticError::from_id(
                        DiagnosticId::ConversionViaPolicyParamMismatch,
                        SemanticErrorKind::ConversionInvalid,
                        span,
                    )
                    .with_arg("hint", raw),
                );
            }
        }
    }
}

impl HirVisitorMut for ConversionPolicyValidator<'_> {
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        if self.targets.contains(&expr.id) {
            let expr_id = expr.id;
            let span = expr.span;
            match &mut expr.kind {
                HirExpressionKind::Conversion { params, .. }
                | HirExpressionKind::ConversionAssign { params, .. } => {
                    self.validate_params(expr_id, params, span);
                }
                _ => {}
            }
        }
        walk_expr_mut(self, expr);
    }
}

/// Apply the concrete compile-time store rule to each new instance.
///
/// WHY: a `signed I` / `unsigned U` body stores constants through implicit store nodes into
/// `I`; whether `960` fits is only known per witness (an `i8` instance refuses it, `i16`
/// accepts it). Each instance's store nodes now name the concrete width, so a constant
/// source outside that width is the same `SEM010 store_constant_out_of_range` a concrete
/// body reports. Arithmetic and comparison constants are not stores and are not checked.
pub fn check_instance_constant_stores(
    hir: &HirModule,
    report: &AirSpecializationReport,
    types: &TypeTable,
    interner: &Interner,
    resolver: &Resolver,
) -> Vec<SemanticError> {
    let instances: FxHashSet<DefId> = report.instance_defs.iter().map(|(_, def)| *def).collect();
    let mut visitor = InstanceConstantStoreChecker {
        family: crate::builtins::faults::def_id(
            resolver,
            interner,
            crate::builtins::faults::FaultFamilyKind::Conversio,
        ),
        types,
        interner,
        errors: report.unmatched_policy_dispatch_errors(),
        failure_sink: None,
    };
    for item in &hir.items {
        if instances.contains(&item.def_id)
            && let radix_hir::HirItemKind::Function(function) = &item.kind
        {
            visitor.check_function_signature_complex_types(function, item.span);
            visitor.failure_sink = function.err_ty.map(Some);
            visitor.visit_function(function);
        }
    }
    visitor.errors
}

/// Re-evaluate the width-dependent local constants of each new instance.
///
/// WHY: admission defers a marked local whose arithmetic or store check needs
/// a concrete width witness (`I.MAX + 1`, or a copy of one). The instance's
/// members are now literals, so the dependency closure of every deferred root
/// is evaluated in the owning module's constant environment (its folded module
/// constants and resolver-carried imports) with the ordinary `statics` rules.
/// Witness-time overflow, division by zero, and store-policy faults keep the
/// evaluator's diagnostics and spans; a successful closure replaces its roots
/// in the clone with literals whose new node IDs start above the live module.
fn check_instance_local_constants(
    hir: &mut HirModule,
    report: &mut AirSpecializationReport,
    types: &TypeTable,
    interner: &mut Interner,
    resolver: &Resolver,
    facts: &[LocalConstantFact],
) -> Vec<SemanticError> {
    if facts.is_empty() {
        return Vec::new();
    }
    let mut errors = Vec::new();
    for (key, instance) in &report.instance_defs {
        let roots: Vec<DefId> = facts
            .iter()
            .filter(|fact| fact.owner == key.template && fact.deferred)
            .map(|fact| fact.local)
            .collect();
        if roots.is_empty() {
            continue;
        }
        // Dependency closure: a local-to-local path is a dependency even when
        // the initializer holds no member node.
        let mut involved: Vec<DefId> = Vec::new();
        let mut queue: VecDeque<DefId> = roots.into_iter().collect();
        while let Some(def_id) = queue.pop_front() {
            if involved.contains(&def_id) {
                continue;
            }
            involved.push(def_id);
            if let Some(fact) = facts
                .iter()
                .find(|fact| fact.owner == key.template && fact.local == def_id)
            {
                queue.extend(fact.dependencies.iter().copied());
            }
        }
        if let Err(found) = fold_instance_locals(
            hir,
            *instance,
            &involved,
            types,
            interner,
            resolver,
            &mut report.next_hir_id,
        ) {
            errors.extend(found);
        }
    }
    errors
}

fn fold_instance_locals(
    hir: &mut HirModule,
    instance: DefId,
    involved: &[DefId],
    types: &TypeTable,
    interner: &mut Interner,
    resolver: &Resolver,
    next_hir: &mut u32,
) -> Result<(), Vec<SemanticError>> {
    let Some(item_idx) = hir.items.iter().position(|item| item.def_id == instance) else {
        return Ok(());
    };
    let radix_hir::HirItemKind::Function(function) = &hir.items[item_idx].kind else {
        return Ok(());
    };
    let locals = InstanceLocals {
        involved,
        found: Vec::new(),
    }
    .collect(function);
    if locals.is_empty() {
        return Ok(());
    }
    let mut scratch = HirModule {
        items: hir
            .items
            .iter()
            .filter(|item| {
                matches!(&item.kind, HirItemKind::Constant(konst) if konst.statica.is_some())
            })
            .cloned()
            .collect(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    // Synthetic item IDs are scratch-only; published literal children use the
    // same allocator as specialization, seeded above all live clones.
    let mut required = FxHashSet::default();
    for (idx, local) in locals.iter().enumerate() {
        let (Some(init), Some(ty)) = (&local.init, local.ty) else {
            continue;
        };
        required.insert(local.def_id);
        scratch.items.push(HirItem {
            id: HirId(*next_hir + idx as u32),
            def_id: local.def_id,
            annotations: Vec::new(),
            span: init.span,
            kind: HirItemKind::Constant(HirConst {
                name: local.name,
                ty: Some(ty),
                value: init.clone(),
                mutable: false,
                is_await: false,
                statica: Some(HirStatic {
                    authored: None,
                    size_decl: false,
                }),
            }),
        });
    }
    let (errors, _) = crate::passes::statics::fold_local_constants(
        &mut scratch,
        types,
        interner,
        resolver,
        None,
        Some(&required),
        Some(next_hir),
    );
    if !errors.is_empty() {
        return Err(errors);
    }
    let folded: FxHashMap<DefId, HirExpression> = scratch
        .items
        .into_iter()
        .filter_map(|item| match item.kind {
            HirItemKind::Constant(konst)
                if required.contains(&item.def_id)
                    && konst.statica.as_ref().is_some_and(|s| s.authored.is_some()) =>
            {
                Some((item.def_id, konst.value))
            }
            _ => None,
        })
        .collect();
    if folded.is_empty() {
        return Ok(());
    }
    let radix_hir::HirItemKind::Function(function) = &mut hir.items[item_idx].kind else {
        return Ok(());
    };
    struct Replace<'a> {
        folded: &'a FxHashMap<DefId, HirExpression>,
    }
    impl HirVisitorMut for Replace<'_> {
        fn visit_local_mut(&mut self, local: &mut HirLocal) {
            if let Some(init) = self.folded.get(&local.def_id) {
                local.init = Some(init.clone());
            }
            radix_hir::visit::walk_local_mut(self, local);
        }
    }
    Replace { folded: &folded }.visit_function_mut(function);
    Ok(())
}

/// Owned copies of the instance's involved marked locals.
struct InstanceLocals<'a> {
    involved: &'a [DefId],
    found: Vec<HirLocal>,
}

impl InstanceLocals<'_> {
    fn collect(mut self, function: &HirFunction) -> Vec<HirLocal> {
        self.visit_function(function);
        self.found
    }
}

impl HirVisitor for InstanceLocals<'_> {
    fn visit_local(&mut self, local: &HirLocal) {
        if self.involved.contains(&local.def_id) {
            self.found.push(local.clone());
        }
        radix_hir::visit::walk_local(self, local);
    }
}

struct InstanceConstantStoreChecker<'a> {
    family: Option<DefId>,
    types: &'a TypeTable,
    interner: &'a Interner,
    errors: Vec<SemanticError>,
    // None: no route; Some(None): local handler; Some(Some(ty)): declared channel.
    failure_sink: Option<Option<radix_types::TypeId>>,
}

impl InstanceConstantStoreChecker<'_> {
    fn push(&mut self, kind: SemanticErrorKind, id: DiagnosticId, span: Span) {
        self.errors.push(SemanticError::from_id(id, kind, span));
    }

    fn value_type(&self, mut ty: radix_types::TypeId) -> radix_types::TypeId {
        loop {
            ty = self.types.peel_access_marker(ty).1;
            match self.types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                _ => return ty,
            }
        }
    }

    /// Resolve a concrete decimal format (`d64`, `decimal`, `decimal[W, S]`) through
    /// access markers and type aliases; returns `None` for non-decimal or still-symbolic types.
    fn decimal_format_of(&self, mut ty: radix_types::TypeId) -> Option<radix_types::DecimalFormat> {
        loop {
            ty = self.types.peel_access_marker(ty).1;
            match self.types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                Type::Primitive(radix_types::Primitive::Decimal) => {
                    return Some(radix_types::DecimalFormat::D64);
                }
                Type::SizedNumeric(radix_types::Primitive::Int, width) => {
                    return width.decimal_format();
                }
                _ => return None,
            }
        }
    }

    /// Re-check integer and decimal literals typed as a concrete `decimal[W, S]`
    /// inside `<decimal D>` specializations (including negated literals like `-1.28`),
    /// matching `typecheck::lookup` exact-scale and carrier-range rules.
    ///
    /// Returns `true` when `expr` is a negated decimal literal whose inner literal was
    /// checked here and must not be visited again as a positive literal.
    fn check_decimal_literal(&mut self, expr: &HirExpression) -> bool {
        let Some(fmt) = expr.ty.and_then(|ty| self.decimal_format_of(ty)) else {
            return false;
        };
        let (negated, literal, span) = match &expr.kind {
            HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => {
                if let HirExpressionKind::Literal(lit) = &inner.kind {
                    (true, lit, inner.span)
                } else {
                    return false;
                }
            }
            HirExpressionKind::Literal(lit) => (false, lit, expr.span),
            _ => return false,
        };
        let (carrier_min, carrier_max) = fmt.carrier_range();
        let fits = match literal {
            radix_hir::HirLiteral::FloatText { text, .. } => {
                let digits = self.interner.resolve(*text);
                let Some((mantissa, exp10)) =
                    radix_types::numeric_width::decimal_text_to_scaled(digits)
                else {
                    self.push(
                        SemanticErrorKind::TypeMismatch,
                        ISSUE_DECIMAL_LITERAL_OUT_OF_RANGE,
                        span,
                    );
                    return negated;
                };
                let scale = i32::from(fmt.scale());
                let Some(shift) = exp10.checked_add(scale) else {
                    self.push(
                        SemanticErrorKind::TypeMismatch,
                        ISSUE_DECIMAL_LITERAL_OUT_OF_RANGE,
                        span,
                    );
                    return negated;
                };
                if shift < 0 {
                    false
                } else {
                    10_i128
                        .checked_pow(shift.cast_unsigned())
                        .and_then(|factor| mantissa.checked_mul(factor))
                        .is_some_and(|carrier| {
                            let signed = if negated { -carrier } else { carrier };
                            (carrier_min..=carrier_max).contains(&signed)
                        })
                }
            }
            radix_hir::HirLiteral::Int(value) => 10_i128
                .checked_pow(fmt.scale_u32())
                .and_then(|factor| i128::from(*value).checked_mul(factor))
                .is_some_and(|carrier| {
                    let signed = if negated { -carrier } else { carrier };
                    (carrier_min..=carrier_max).contains(&signed)
                }),
            radix_hir::HirLiteral::BigInt(_) => false,
            _ => return false,
        };
        if !fits {
            self.push(
                SemanticErrorKind::TypeMismatch,
                ISSUE_DECIMAL_LITERAL_OUT_OF_RANGE,
                span,
            );
        }
        negated
    }

    /// A written integer typed by a concrete `bN` must fit its unsigned width (the
    /// per-instance half of `let B m ← 0x1ff` and `x ∧ 0x1ff`).
    fn check_bits_literal(&mut self, expr: &HirExpression) {
        let HirExpressionKind::Literal(radix_hir::HirLiteral::Int(value)) = expr.kind else {
            return;
        };
        let Some(Type::Bits(width)) = expr.ty.map(|ty| self.types.get(ty)) else {
            return;
        };
        if width.bits() < 64 && value >> width.bits() != 0 {
            self.push(
                SemanticErrorKind::TypeMismatch,
                ISSUE_BITS_LITERAL_OUT_OF_RANGE,
                expr.span,
            );
        }
    }

    /// Re-check a conversion that involves a concrete `bN` against the width rules a
    /// concrete body is checked with: equal bit width for scalars, `via le|be` exactly when
    /// list element widths differ (optional at 8 bits), and no `b64` text.
    fn check_bits_conversion(&mut self, expr: &HirExpression) {
        self.check_bits_conversion_inner(expr);
        self.check_words_conversion(expr);
        self.check_pages_conversion(expr);
    }

    fn check_bits_conversion_inner(&mut self, expr: &HirExpression) {
        let HirExpressionKind::Conversion {
            source,
            target: radix_hir::HirConversionTarget::Type(target),
            params,
            recovery,
            implicit: None,
            ..
        } = &expr.kind
        else {
            return;
        };
        let Some(source_ty) = source.ty else {
            return;
        };
        let (source_kind, target_kind) = (
            self.types.get(self.value_type(source_ty)),
            self.types.get(self.value_type(*target)),
        );
        if let (
            Type::Bits(width),
            Type::Primitive(radix_types::Primitive::Int | radix_types::Primitive::Signed),
        ) = (source_kind, target_kind)
            && width.bits() >= 64
            && recovery.is_none()
            && crate::passes::typecheck::convert::static_integer_magnitude(source)
                .is_none_or(|value| !(i128::from(i64::MIN)..=i128::from(i64::MAX)).contains(&value))
        {
            match self.failure_sink {
                None => self.errors.push(
                    SemanticError::from_id(
                        ISSUE_FAILABLE_CONVERSION_REQUIRES_HANDLER,
                        SemanticErrorKind::OperandTypesInvalid,
                        expr.span,
                    )
                    .with_arg(
                        "source",
                        crate::format_faber_type(source_ty, self.types, self.interner, &|def| {
                            format!("Def{}", def.0)
                        }),
                    )
                    .with_arg(
                        "target",
                        crate::format_faber_type(*target, self.types, self.interner, &|def| {
                            format!("Def{}", def.0)
                        }),
                    ),
                ),
                Some(Some(ty))
                    if !crate::builtins::faults::accepts_conversion(
                        self.types,
                        self.value_type(ty),
                        self.family,
                    ) =>
                {
                    self.push(
                        SemanticErrorKind::ConversionInvalid,
                        DiagnosticId::ConversionFailureChannelFaultRequired,
                        expr.span,
                    )
                }
                _ => {}
            }
        }
        let is_bits = |kind: &Type| matches!(kind, Type::Bits(_));
        if is_bits(source_kind) || is_bits(target_kind) {
            let widths = (
                fixed_bit_width(self.types, source_ty),
                fixed_bit_width(self.types, *target),
            );
            let zero_extends = matches!(
                (source_kind, target_kind),
                (Type::Bits(_), Type::SizedNumeric(radix_types::Primitive::Int, width))
                    if width.is_unsigned_int()
            );
            if let (Some(from), Some(to)) = widths
                && from != to
                && !(zero_extends && from < to)
            {
                self.push(
                    SemanticErrorKind::ConversionInvalid,
                    ISSUE_BITS_CONVERSION_WIDTH_MISMATCH,
                    expr.span,
                );
            }
            return;
        }
        match (source_kind, target_kind) {
            (Type::Array(from), Type::Array(to))
                if is_bits(self.types.get(*from)) || is_bits(self.types.get(*to)) =>
            {
                if self.check_multi_word_list_row(*from, *to, params, expr.span) {
                    return;
                }
                let (Some(from), Some(to)) = (
                    fixed_bit_width(self.types, *from),
                    fixed_bit_width(self.types, *to),
                ) else {
                    return;
                };
                let byte_aligned =
                    matches!(from, 8 | 16 | 32 | 64) && matches!(to, 8 | 16 | 32 | 64);
                if !byte_aligned {
                    self.push(
                        SemanticErrorKind::ConversionInvalid,
                        ISSUE_BITS_CONVERSION_WIDTH_MISMATCH,
                        expr.span,
                    );
                } else if from != to && params.is_empty() {
                    self.push(
                        SemanticErrorKind::ConversionInvalid,
                        ISSUE_BITS_VIA_CLAUSE_REQUIRED,
                        expr.span,
                    );
                } else if from == to && from > 8 && !params.is_empty() {
                    self.push(
                        SemanticErrorKind::ConversionInvalid,
                        ISSUE_BITS_VIA_CLAUSE_NOT_ALLOWED,
                        expr.span,
                    );
                }
            }
            (Type::Array(element), Type::Primitive(radix_types::Primitive::String))
            | (Type::Primitive(radix_types::Primitive::String), Type::Array(element))
                if matches!(
                    self.types.get(*element),
                    Type::Bits(width) if !matches!(width, radix_types::BitsWidth::B8 | radix_types::BitsWidth::B16 | radix_types::BitsWidth::B32)
                ) =>
            {
                self.push(
                    SemanticErrorKind::ConversionInvalid,
                    ISSUE_BITS_CONVERSION_WIDTH_MISMATCH,
                    expr.span,
                );
            }
            _ => {}
        }
    }

    /// Re-checks the `via` clause of a concrete list row whose element is a multi-word
    /// `bits[32 * N]` (N ≥ 2), mirroring the dispatch the direct spelling takes.
    ///
    /// `typecheck::words` owns the buffer rows — `list<word N>` ↔ `list<b32>` takes no
    /// `via` clause, and a wide word list (N ≥ 3) ↔ `list<b8>` takes exactly one endian
    /// clause — while any other multiple-of-8 peer list regroups under `typecheck::bits`'
    /// endian rule (an endian clause exactly when the element widths differ). A generic
    /// body admits those rows through `check_words_conversion` and
    /// `check_bits_param_conversion`, which judge the clause once and defer only bounded
    /// capacities to specialization, so the concrete instance must carry the direct
    /// spelling's verdict instead of the non-byte width refusal. Returns `true` when the
    /// row was judged here; a peer whose width is not a multiple of 8 stays with the
    /// caller's width rules, matching the direct route's non-raw refusal.
    fn check_multi_word_list_row(
        &mut self,
        from_elem: radix_types::TypeId,
        to_elem: radix_types::TypeId,
        params: &[radix_lexer::Symbol],
        span: Span,
    ) -> bool {
        let list_word_count = |elem: radix_types::TypeId| match self.types.get(elem) {
            Type::Bits(width) => width.word_count().map(u64::from),
            _ => None,
        };
        let src_multi = list_word_count(from_elem).filter(|count| *count >= 2);
        let dst_multi = list_word_count(to_elem).filter(|count| *count >= 2);
        if src_multi.is_none() && dst_multi.is_none() {
            return false;
        }
        let is_endian_word =
            |param: &radix_lexer::Symbol| matches!(self.interner.resolve(*param), "le" | "be");
        let byte_order_only = params.len() == 1 && params.iter().any(is_endian_word);
        let has_endian_hint = params.iter().any(is_endian_word);
        let peer_elem = if src_multi.is_some() {
            to_elem
        } else {
            from_elem
        };
        // Words buffer row: a multi-word list against `list<b32>` takes no `via` clause.
        if src_multi.is_some() != dst_multi.is_some()
            && matches!(
                self.types.get(peer_elem),
                Type::Bits(radix_types::BitsWidth::B32)
            )
        {
            if !params.is_empty() {
                self.push(
                    SemanticErrorKind::ConversionInvalid,
                    ISSUE_BITS_VIA_CLAUSE_NOT_ALLOWED,
                    span,
                );
            }
            return true;
        }
        // Wide words endian row: a wide word list (N ≥ 3) against `list<b8>` takes exactly
        // one endian clause, the verdict `check_words_via_endian` reports directly.
        let words = src_multi.or(dst_multi);
        if words.is_some_and(|count| count >= 3)
            && matches!(
                self.types.get(peer_elem),
                Type::Bits(radix_types::BitsWidth::B8)
            )
        {
            if params.is_empty() {
                self.push(
                    SemanticErrorKind::ConversionInvalid,
                    ISSUE_BITS_VIA_CLAUSE_REQUIRED,
                    span,
                );
            } else if !byte_order_only {
                self.push(
                    SemanticErrorKind::ConversionInvalid,
                    DiagnosticId::UnsupportedConversion,
                    span,
                );
            }
            return true;
        }
        // Both sides word lists, or a word list against another multiple-of-8 peer: the
        // bits regroup rule, an endian clause exactly when the element widths differ.
        let word_elem = if src_multi.is_some() {
            from_elem
        } else {
            to_elem
        };
        let (Some(word_bits), Some(peer_bits)) = (
            match self.types.get(word_elem) {
                Type::Bits(width) => Some(width.bits()),
                _ => None,
            },
            match self.types.get(peer_elem) {
                Type::Bits(width) => Some(width.bits()),
                _ => None,
            },
        ) else {
            return false;
        };
        if peer_bits % 8 != 0 {
            return false;
        }
        if word_bits == peer_bits {
            if !params.is_empty() {
                self.push(
                    SemanticErrorKind::ConversionInvalid,
                    ISSUE_BITS_VIA_CLAUSE_NOT_ALLOWED,
                    span,
                );
            }
        } else if !has_endian_hint {
            self.push(
                SemanticErrorKind::ConversionInvalid,
                ISSUE_BITS_VIA_CLAUSE_REQUIRED,
                span,
            );
        }
        true
    }

    /// Re-check width-dependent `word W` bounded-buffer/hex conversions on concrete `bits[32 * N]` instances.
    ///
    /// Scalar exact-width bitcasts are checked by `check_bits_conversion_inner`.
    fn check_words_conversion(&mut self, expr: &HirExpression) {
        let HirExpressionKind::Conversion {
            source,
            target: radix_hir::HirConversionTarget::Type(target),
            implicit: None,
            ..
        } = &expr.kind
        else {
            return;
        };
        let Some(source_ty) = source.ty else {
            return;
        };
        let (_, src_peeled) = self.types.peel_access_marker(source_ty);
        let (_, dst_peeled) = self.types.peel_access_marker(*target);
        let src_words = match self.types.get(src_peeled) {
            Type::Bits(width) => width.word_count().map(u64::from),
            _ => None,
        };
        let dst_words = match self.types.get(dst_peeled) {
            Type::Bits(width) => width.word_count().map(u64::from),
            _ => None,
        };
        if src_words.is_none() && dst_words.is_none() {
            return;
        }
        if src_words.is_some() && dst_words.is_some() {
            return;
        }
        let Some(word_count) = src_words.or(dst_words) else {
            return;
        };
        let from_words = src_words.is_some();
        let peer = if from_words { dst_peeled } else { src_peeled };
        match self.types.get(peer) {
            Type::BoundedArray { element, capacity }
                if matches!(
                    self.types.get(self.types.peel_access_marker(*element).1),
                    Type::Bits(radix_types::BitsWidth::B32)
                ) =>
            {
                let cap_lit = match self.types.get_index(*capacity) {
                    radix_types::IndexExpr::Literal(m) => Some(*m),
                    _ => None,
                };
                if cap_lit != Some(word_count) {
                    self.push(
                        SemanticErrorKind::ConversionInvalid,
                        ISSUE_BITS_CONVERSION_WIDTH_MISMATCH,
                        expr.span,
                    );
                }
            }
            Type::BoundedBytes { capacity } => {
                let cap_lit = match self.types.get_index(*capacity) {
                    radix_types::IndexExpr::Literal(m) => Some(*m),
                    _ => None,
                };
                if word_count.checked_mul(4) != cap_lit {
                    self.push(
                        SemanticErrorKind::ConversionInvalid,
                        ISSUE_BITS_CONVERSION_WIDTH_MISMATCH,
                        expr.span,
                    );
                }
            }
            Type::BoundedArray { element, capacity }
                if matches!(
                    self.types.get(self.types.peel_access_marker(*element).1),
                    Type::Bits(radix_types::BitsWidth::B8)
                ) =>
            {
                let cap_lit = match self.types.get_index(*capacity) {
                    radix_types::IndexExpr::Literal(m) => Some(*m),
                    _ => None,
                };
                if word_count.checked_mul(4) != cap_lit {
                    self.push(
                        SemanticErrorKind::ConversionInvalid,
                        ISSUE_BITS_CONVERSION_WIDTH_MISMATCH,
                        expr.span,
                    );
                }
            }
            Type::BoundedAscii { capacity } if from_words => {
                let cap_lit = match self.types.get_index(*capacity) {
                    radix_types::IndexExpr::Literal(m) => Some(*m),
                    _ => None,
                };
                if word_count.checked_mul(8) != cap_lit {
                    self.push(
                        SemanticErrorKind::ConversionInvalid,
                        ISSUE_BITS_CONVERSION_WIDTH_MISMATCH,
                        expr.span,
                    );
                }
            }
            _ => {}
        }
    }

    /// Re-check width-dependent `page P` conversions on concrete `pN` instances.
    fn check_pages_conversion(&mut self, expr: &HirExpression) {
        let HirExpressionKind::Conversion {
            source,
            target: radix_hir::HirConversionTarget::Type(target),
            params,
            implicit: None,
            ..
        } = &expr.kind
        else {
            return;
        };
        let Some(source_ty) = source.ty else {
            return;
        };
        let (_, src_peeled) = self.types.peel_access_marker(source_ty);
        let (_, dst_peeled) = self.types.peel_access_marker(*target);
        let src_pages = match self.types.get(src_peeled) {
            Type::Pages { count } => Some(*count),
            _ => None,
        };
        let dst_pages = match self.types.get(dst_peeled) {
            Type::Pages { count } => Some(*count),
            _ => None,
        };
        if src_pages.is_none() && dst_pages.is_none() {
            return;
        }
        if let (Some(sc), Some(dc)) = (src_pages, dst_pages) {
            if !self.types.index_equals(sc, dc) {
                self.push(
                    SemanticErrorKind::ConversionInvalid,
                    ISSUE_BITS_CONVERSION_WIDTH_MISMATCH,
                    expr.span,
                );
            } else if !params.is_empty() {
                self.push(
                    SemanticErrorKind::ConversionInvalid,
                    ISSUE_BITS_VIA_CLAUSE_NOT_ALLOWED,
                    expr.span,
                );
            }
            return;
        }
        let Some(count) = src_pages.or(dst_pages) else {
            return;
        };
        let peer = if src_pages.is_some() {
            dst_peeled
        } else {
            src_peeled
        };
        let lit_count = match self.types.get_index(count) {
            radix_types::IndexExpr::Literal(n) => Some(*n),
            _ => None,
        };
        let (capacity, scale) = match self.types.get(peer) {
            Type::BoundedBytes { capacity } => (*capacity, 4096u64),
            Type::BoundedArray { element, capacity } => {
                let scale = match self.types.get(self.types.peel_access_marker(*element).1) {
                    Type::Bits(radix_types::BitsWidth::Width(1024)) => 32u64,
                    Type::Bits(radix_types::BitsWidth::B32) => 1024u64,
                    Type::Bits(radix_types::BitsWidth::B8) => 4096u64,
                    _ => return,
                };
                (*capacity, scale)
            }
            _ => return,
        };
        let cap_lit = match self.types.get_index(capacity) {
            radix_types::IndexExpr::Literal(m) => Some(*m),
            _ => None,
        };
        if lit_count.and_then(|n| n.checked_mul(scale)) != cap_lit {
            self.push(
                SemanticErrorKind::ConversionInvalid,
                ISSUE_BITS_CONVERSION_WIDTH_MISMATCH,
                expr.span,
            );
        }
    }
    fn check_function_signature_complex_types(&mut self, function: &HirFunction, span: Span) {
        for param in &function.params {
            self.check_complex_type(param.ty, param.span);
        }
        if let Some(ret) = function.ret_ty {
            self.check_complex_type(ret, span);
        }
        if let Some(err) = function.err_ty {
            self.check_complex_type(err, span);
        }
    }

    fn check_complex_type(&mut self, ty: radix_types::TypeId, span: Span) {
        let mut seen = FxHashSet::default();
        self.check_complex_type_inner(ty, span, &mut seen);
    }

    fn check_complex_type_inner(
        &mut self,
        ty: radix_types::TypeId,
        span: Span,
        seen: &mut FxHashSet<radix_types::TypeId>,
    ) {
        if !seen.insert(ty) {
            return;
        }
        match self.types.get(ty) {
            Type::Complex(component) => {
                if let Err(issue) = radix_types::validate_complex_component(self.types, *component)
                {
                    let id = match issue {
                        radix_types::ComplexComponentIssue::UnsignedFloat => {
                            DiagnosticId::ComplexComponentUnsignedFloat
                        }
                        radix_types::ComplexComponentIssue::ExponentOnlyFloat => {
                            DiagnosticId::ComplexComponentExponentOnlyFloat
                        }
                        radix_types::ComplexComponentIssue::PolicyFloat => {
                            DiagnosticId::ComplexComponentPolicyFloat
                        }
                        radix_types::ComplexComponentIssue::NotBinaryFloat => {
                            DiagnosticId::ComplexComponentNotBinaryFloat
                        }
                    };
                    let duplicate = self.errors.iter().any(|existing| {
                        existing.kind == SemanticErrorKind::LoweringError
                            && existing.span == span
                            && existing.diagnostic_id == Some(id)
                    });
                    if !duplicate {
                        self.push(SemanticErrorKind::LoweringError, id, span);
                    }
                }
            }
            Type::Alias(_, inner)
            | Type::Array(inner)
            | Type::RangedArray { element: inner, .. }
            | Type::BoundedArray { element: inner, .. }
            | Type::Queue(inner)
            | Type::BoundedQueue { element: inner, .. }
            | Type::Stack(inner)
            | Type::BoundedStack { element: inner, .. }
            | Type::Atomic(inner)
            | Type::Range(inner, _)
            | Type::Set(inner)
            | Type::Promise(inner)
            | Type::Cursor(inner)
            | Type::Option(inner)
            | Type::Ref(_, inner)
            | Type::Tensor(inner, _)
            | Type::Vector(inner, _)
            | Type::Matrix(inner, _)
            | Type::Sparse(inner, _) => self.check_complex_type_inner(*inner, span, seen),
            Type::Map(a, b)
            | Type::Ledger(a, b)
            | Type::PromiseFailable(a, b)
            | Type::AsyncCursor(a, b) => {
                self.check_complex_type_inner(*a, span, seen);
                self.check_complex_type_inner(*b, span, seen);
            }
            Type::Record(fields) => {
                for (_, field_ty) in fields {
                    self.check_complex_type_inner(*field_ty, span, seen);
                }
            }
            Type::Tuple(items) | Type::Union(items) => {
                for item in items {
                    self.check_complex_type_inner(*item, span, seen);
                }
            }
            Type::Applied(base, args) => {
                self.check_complex_type_inner(*base, span, seen);
                for arg in args {
                    if let radix_types::AppliedArg::Type(arg_ty) = arg {
                        self.check_complex_type_inner(*arg_ty, span, seen);
                    }
                }
            }
            _ => {}
        }
    }
}

impl HirVisitor for InstanceConstantStoreChecker<'_> {
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if let HirStatementKind::Local(local) = &stmt.kind
            && let Some(ty) = local.ty
        {
            self.check_complex_type(ty, stmt.span);
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if let Some(ty) = expr.ty {
            self.check_complex_type(ty, expr.span);
        }
        if let HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, operand) = &expr.kind
            && let Some(ty) = operand.ty
            && let Type::SizedNumeric(radix_types::Primitive::Float, width) =
                self.types.get(self.value_type(ty))
            && width
                .float_format()
                .is_some_and(|format| !format.is_signed())
        {
            self.errors.push(SemanticError::from_id(
                DiagnosticId::UnsignedParamNegationRefused,
                SemanticErrorKind::OperandTypesInvalid,
                expr.span,
            ));
        }
        self.check_bits_literal(expr);
        let skip_negated_decimal_inner = self.check_decimal_literal(expr);
        self.check_bits_conversion(expr);
        if let HirExpressionKind::Conversion {
            source,
            target: radix_hir::HirConversionTarget::Type(target),
            implicit: Some(_),
            ..
        } = &expr.kind
            && let Type::SizedNumeric(radix_types::Primitive::Int, width) = self.types.get(*target)
            && let Some((lo, hi)) = width.integer_range()
            && let Some(value) = crate::passes::typecheck::integer_range::const_int_value(source)
            && !(lo..=hi).contains(&value)
        {
            self.errors.push(
                SemanticError::from_id(
                    ISSUE_STORE_CONSTANT_OUT_OF_RANGE,
                    SemanticErrorKind::TypeMismatch,
                    source.span,
                )
                .with_arg("value", value.to_string())
                .with_arg("slot", width.faber_marker()),
            );
        }
        if !skip_negated_decimal_inner {
            match &expr.kind {
                HirExpressionKind::Handled { body, catch } => {
                    let saved = self.failure_sink;
                    self.failure_sink = Some(None);
                    self.visit_block(body);
                    self.failure_sink = saved;
                    self.visit_cape(catch);
                }
                HirExpressionKind::Trap(body) => {
                    let saved = self.failure_sink;
                    self.failure_sink = Some(None);
                    self.visit_block(body);
                    self.failure_sink = saved;
                }
                HirExpressionKind::CallDefault { body, default, .. } => {
                    let saved = self.failure_sink;
                    self.failure_sink = Some(None);
                    self.visit_block(body);
                    self.failure_sink = saved;
                    self.visit_expr(default);
                }
                HirExpressionKind::If {
                    cond,
                    then_block,
                    then_catch: Some(catch),
                    else_block,
                } => {
                    self.visit_expr(cond);
                    let saved = self.failure_sink;
                    self.failure_sink = Some(None);
                    self.visit_block(then_block);
                    self.failure_sink = saved;
                    self.visit_cape(catch);
                    if let Some(block) = else_block {
                        self.visit_block(block);
                    }
                }
                HirExpressionKind::Reduction { prelude, .. } => {
                    // The reduction binder stops the loop on conversion failure.
                    let saved = self.failure_sink;
                    self.failure_sink = Some(None);
                    for stmt in prelude {
                        self.visit_stmt(stmt);
                    }
                    self.failure_sink = saved;
                    // Walk the remaining children without visiting the prelude twice.
                    let mut rest = expr.clone();
                    if let HirExpressionKind::Reduction { prelude, .. } = &mut rest.kind {
                        prelude.clear();
                    }
                    walk_expr(self, &rest);
                }
                HirExpressionKind::Closure(params, _, err_ty, body, ..) => {
                    let saved = self.failure_sink;
                    self.failure_sink = err_ty.map(Some);
                    for param in params {
                        self.visit_param(param);
                    }
                    self.visit_expr(body);
                    self.failure_sink = saved;
                }
                _ => walk_expr(self, expr),
            }
        }
    }
}

fn collect_cross_module_calls(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
) -> Vec<SemanticError> {
    let local_defs: FxHashSet<DefId> = hir.items.iter().map(|item| item.def_id).collect();
    let mut visitor = CrossModuleNumericCallChecker {
        resolver,
        types,
        interner,
        local_defs,
        errors: Vec::new(),
    };
    visitor.visit_program(hir);
    visitor.errors
}

struct CrossModuleNumericCallChecker<'a> {
    resolver: &'a Resolver,
    types: &'a TypeTable,
    interner: &'a Interner,
    local_defs: FxHashSet<DefId>,
    errors: Vec<SemanticError>,
}

impl CrossModuleNumericCallChecker<'_> {
    fn check_namespace_call(
        &mut self,
        span: Span,
        object: &HirExpression,
        member: radix_lexer::Symbol,
    ) {
        let HirExpressionKind::Path(module_def) = object.kind else {
            return;
        };
        let Some(namespace) = self
            .resolver
            .get_symbol(module_def)
            .filter(|symbol| symbol.kind == SymbolKind::Module)
        else {
            return;
        };
        let Some(sig) = self
            .resolver
            .namespace_file_function_canonical(namespace.name, member)
        else {
            return;
        };
        if has_numeric_param(&sig.type_params) {
            let callee = format!(
                "{}.{}",
                self.interner.resolve(namespace.name),
                self.interner.resolve(member)
            );
            self.push_error(span, callee);
        }
    }

    fn check_selective_import_call(&mut self, span: Span, def_id: DefId) {
        if self.local_defs.contains(&def_id) {
            return;
        }
        let Some(symbol) = self.resolver.get_symbol(def_id) else {
            return;
        };
        let Some(ty) = symbol.ty else {
            return;
        };
        let Type::Func(sig) = self.types.get(ty) else {
            return;
        };
        if has_numeric_param(&sig.type_params) {
            let callee = self.interner.resolve(symbol.name).to_owned();
            self.push_error(span, callee);
        }
    }

    fn push_error(&mut self, span: Span, callee: String) {
        self.errors.push(
            SemanticError::from_id(
                DiagnosticId::NumericParamCrossModuleUnspecialized,
                SemanticErrorKind::OperandTypesInvalid,
                span,
            )
            .with_arg("callee", callee),
        );
    }
}

fn has_numeric_param(params: &[crate::GenericParamDescriptor]) -> bool {
    params.iter().any(|param| {
        param.sort == crate::GenericParamSort::Policy
            || matches!(
                param.constraint,
                TypeParamConstraint::Float
                    | TypeParamConstraint::Signed
                    | TypeParamConstraint::Unsigned
                    | TypeParamConstraint::Bits
                    | TypeParamConstraint::Word
                    | TypeParamConstraint::Page
                    | TypeParamConstraint::Decimal
            )
    })
}

impl HirVisitor for CrossModuleNumericCallChecker<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::MethodCall(receiver, method, _, _, _) => {
                self.check_namespace_call(expr.span, receiver, *method);
            }
            HirExpressionKind::Call(callee, _, _, _) => match &callee.kind {
                HirExpressionKind::Field(object, member) => {
                    self.check_namespace_call(expr.span, object, *member);
                }
                HirExpressionKind::Path(def_id) => {
                    self.check_selective_import_call(expr.span, *def_id);
                }
                _ => {}
            },
            _ => {}
        }
        walk_expr(self, expr);
    }
}

#[cfg(test)]
#[path = "numeric_specialize_test.rs"]
mod tests;
