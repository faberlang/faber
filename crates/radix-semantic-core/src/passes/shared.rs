//! Shared small data carriers and pure helper functions used across semantic passes,
//! typechecking, HIR lowering, and MIR lowering.

use crate::file_interface::FileInterface;
use crate::locale::LocalePack;
use crate::{
    IndexExpr, IndexId, Primitive, SemanticError, SemanticErrorKind, Type, TypeId, TypeTable,
};
use handroll::FxHashMap;
use radix_diagnostics::DiagnosticId;
use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
use radix_hir::{
    DefId, HirAnnotation, HirAnnotationValue, HirAvailability, HirExpression, HirExpressionKind,
    HirFunction, HirId, HirLiteral, HirModule, HirPresentation,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_syntax::{AnnotationFamily, AnnotationFieldKey, StmtKind, TypeParam};
use radix_target::Target;
use radix_types::{ComplexComponentIssue, FloatPolicy};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

/// Internal prefix marking lowered inclusion-glyph method calls (`∈` / `∉`).
pub const INCLUSION_GLYPH_MARKER: &str = "__faber_glyph_inclusion:";

/// Internal method name marking lowered postfix superscript integer powers (`x²`, `r⁻¹`).
///
/// The `:` makes this marker lexically unspellable in Faber identifiers and member names,
/// so source-written method calls can never collide with it.
pub const GLYPH_POWER_MARKER: &str = "__faber_glyph_power:direct";

/// Map the direct superscript power marker to its catalog key `"power"`, leaving all other names intact.
#[must_use]
pub fn normalize_power_glyph_name(name: &str) -> &str {
    if name == GLYPH_POWER_MARKER {
        "power"
    } else {
        name
    }
}

/// Transient lowering-to-typecheck metadata for a comma-separated `itera` head
/// that carries an `apud` clause.
#[derive(Debug, Clone)]
pub struct CommaHeadCoordMeta {
    /// Number of comma-separated clauses in this head (`>= 2`).
    pub clause_count: usize,
    /// For each provisionally bound head coordinate, the outer binding it shadowed.
    pub shadowed_outer: FxHashMap<DefId, DefId>,
}

/// HIR and presentation produced together for one source module, before typecheck.
#[derive(Debug)]
pub struct LoweredProgram {
    pub hir: HirModule,
    pub presentation: HirPresentation,
    pub comma_head_coords: FxHashMap<HirId, CommaHeadCoordMeta>,
    pub member_name_spans: FxHashMap<HirId, Span>,
}

/// Parse a lowered `@ nondum` annotation into [`HirAvailability`].
pub fn try_parse_nondum_annotation(
    annotation: &HirAnnotation,
    interner: &Interner,
) -> Option<HirAvailability> {
    if AnnotationFamily::from_symbol(annotation.family, interner)
        != Some(AnnotationFamily::Unimplemented)
    {
        return None;
    }

    let mut target = None;
    let mut reason = None;
    for field in &annotation.fields {
        match AnnotationFieldKey::from_symbol(field.name, interner) {
            Some(AnnotationFieldKey::Target) => {
                if let HirAnnotationValue::Symbol(symbol) = field.value {
                    target = Some(symbol);
                }
            }
            Some(AnnotationFieldKey::Reason) => {
                if let HirAnnotationValue::String(symbol) = field.value {
                    reason = Some(symbol);
                }
            }
            _ => {}
        }
    }

    Some(HirAvailability::NotYet { target, reason })
}

/// Caller-supplied semantic policy and already resolved source/import context.
#[allow(clippy::struct_excessive_bools)]
pub struct PassConfig {
    pub edition: radix_diagnostics::Edition,
    pub target: Target,
    pub defer_backend_checks: bool,
    pub borrow_analysis: bool,
    pub exhaustiveness: bool,
    pub lint: bool,
    pub namespace_exports:
        BTreeMap<String, BTreeMap<String, crate::passes::visibility_annotation::VisibilityTier>>,
    pub namespace_seams: BTreeMap<String, bool>,
    pub namespace_declarations:
        BTreeMap<String, BTreeMap<String, crate::passes::visibility_annotation::VisibilityTier>>,
    pub file_interfaces: BTreeMap<String, FileInterface>,
    pub locale_pack: Option<LocalePack>,
    pub identity_library_member_surfaces: bool,
    pub import_path_templates: Option<BTreeMap<String, String>>,
    pub complexity_budget: Option<u32>,
    pub kernel_complexity_budget: Option<u32>,
    pub header_comment_budget: Option<u32>,
    pub insere_files: crate::embed::InsereFiles,
    pub source_text: Option<std::sync::Arc<str>>,
    pub fold_literal_floats: bool,
    pub deny_kernel_tiers: bool,
    pub erase_coordinate_ranges: bool,
    pub self_test_import: Option<String>,
    pub is_test_section: bool,
    pub infer_kernel_helpers: bool,
    pub annotation_bindings: BTreeMap<String, BTreeSet<String>>,
    pub route_aliases: BTreeMap<String, String>,
}

impl PassConfig {
    #[must_use]
    pub const fn target_preserves_authored_hir(target: Target) -> bool {
        matches!(target, Target::HirFaber | Target::HirFhir)
    }

    #[must_use]
    pub fn preserves_authored_hir(&self) -> bool {
        Self::target_preserves_authored_hir(self.target)
    }

    #[must_use]
    pub fn folds_literal_floats(&self) -> bool {
        self.fold_literal_floats && !self.preserves_authored_hir()
    }

    #[must_use]
    pub fn base() -> Self {
        Self {
            edition: radix_diagnostics::Edition::DEFAULT,
            target: Target::HirFaber,
            defer_backend_checks: false,
            borrow_analysis: false,
            exhaustiveness: true,
            lint: true,
            namespace_exports: BTreeMap::new(),
            namespace_seams: BTreeMap::new(),
            namespace_declarations: BTreeMap::new(),
            file_interfaces: BTreeMap::new(),
            locale_pack: None,
            identity_library_member_surfaces: false,
            import_path_templates: None,
            complexity_budget: None,
            kernel_complexity_budget: None,
            header_comment_budget: None,
            insere_files: crate::embed::InsereFiles::default(),
            source_text: None,
            fold_literal_floats: true,
            deny_kernel_tiers: false,
            erase_coordinate_ranges: false,
            infer_kernel_helpers: false,
            self_test_import: None,
            is_test_section: false,
            annotation_bindings: BTreeMap::new(),
            route_aliases: BTreeMap::new(),
        }
    }

    #[must_use]
    pub fn for_checking() -> Self {
        let mut config = Self::base();
        config.defer_backend_checks = true;
        config
    }

    #[must_use]
    pub fn for_target(target: Target) -> Self {
        let mut base = Self::base();
        base.target = target;
        base.borrow_analysis = matches!(target, Target::HirRust);
        base
    }
}

/// Pure/static discipline flags for one callable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Discipline {
    pub is_pure: bool,
    pub is_static: bool,
}

impl Discipline {
    pub const TOP: Self = Self {
        is_pure: true,
        is_static: true,
    };

    pub fn intersect(&mut self, other: Self) {
        self.is_pure &= other.is_pure;
        self.is_static &= other.is_static;
    }
}

/// Same-module callable identity in a [`CallableDisciplineReport`].
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum CallableKey {
    Function(DefId),
    Method(DefId, Symbol),
    InterfaceMethod(DefId, Symbol),
    Closure(HirId),
}

/// Authored and settled fixed-point discipline flags for one callable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallableDiscipline {
    pub authored: Discipline,
    pub settled: Discipline,
}

/// Per-callable authored and settled discipline facts for one analyzed module.
pub type CallableDisciplineReport = FxHashMap<CallableKey, CallableDiscipline>;

/// Deferred discipline check recorded during typecheck.
#[derive(Clone, Copy, Debug)]
pub struct CallableCoercionObligation {
    pub key: CallableKey,
    pub require_pure: bool,
    pub require_static: bool,
    pub span: Span,
    pub issue: DiagnosticId,
}

/// Admission fact for one marked local constant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalConstantFact {
    pub owner: DefId,
    pub local: DefId,
    pub dependencies: Vec<DefId>,
    pub deferred: bool,
}

/// The struct definition a type names, peeling refs, applications and aliases.
pub fn struct_def_from_type(ty: TypeId, types: &TypeTable) -> Option<DefId> {
    match types.get(ty) {
        Type::Struct(def) => Some(*def),
        Type::Ref(_, inner) | Type::Applied(inner, _) | Type::Alias(_, inner) => {
            struct_def_from_type(*inner, types)
        }
        _ => None,
    }
}

/// Tensor methods withheld from the device-method vocabulary.
pub const DEVICE_EXCLUDED: &[radix_intrinsics::IntrinsicId] = &[
    radix_intrinsics::IntrinsicId::Round,
    radix_intrinsics::IntrinsicId::Max,
    radix_intrinsics::IntrinsicId::Min,
    radix_intrinsics::IntrinsicId::Argmax,
    radix_intrinsics::IntrinsicId::Argmin,
    radix_intrinsics::IntrinsicId::Reduce,
    radix_intrinsics::IntrinsicId::Cumulate,
    radix_intrinsics::IntrinsicId::Map,
    radix_intrinsics::IntrinsicId::Filter,
    radix_intrinsics::IntrinsicId::Attention,
];

static ALLOWED_DEVICE_METHODS: LazyLock<Vec<&'static str>> = LazyLock::new(|| {
    crate::passes::air_tensor_intrinsics::ALLOWED_TENSOR_INTRINSICS
        .iter()
        .copied()
        .filter(|method| !DEVICE_EXCLUDED.contains(method))
        .map(radix_intrinsics::IntrinsicId::canonical_key)
        .collect()
});

#[doc(hidden)]
#[must_use]
pub fn allowed_device_methods() -> &'static [&'static str] {
    ALLOWED_DEVICE_METHODS.as_slice()
}

/// Whether `method` is in the derived device-method set.
pub fn is_allowed_device_method(method: &str) -> bool {
    radix_intrinsics::IntrinsicId::from_canonical_key(method).is_some_and(|id| {
        crate::passes::air_tensor_intrinsics::ALLOWED_TENSOR_INTRINSICS.contains(&id)
            && !DEVICE_EXCLUDED.contains(&id)
    })
}

/// Whether a top-level function is an inlinable synchronous kernel.
pub fn is_inlinable_kernel(function: &HirFunction) -> bool {
    function.is_kernel
        && !function.is_async
        && !function.posture.is_async()
        && !function.is_generator
        && !function.posture.is_stream()
}

/// Whether `ty` is a direct integer interval bound.
#[must_use]
pub fn is_integer_intervallum_bound(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(ty),
        Type::Primitive(Primitive::Int | Primitive::Signed) | Type::SizedNumeric(Primitive::Int, _)
    )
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

/// Whether `ty` is a byte list (`lista<bits[8]>`), peeling access markers.
pub fn is_byte_list(types: &TypeTable, ty: TypeId) -> bool {
    let (_, inner) = types.peel_access_marker(ty);
    matches!(
        types.get(inner),
        Type::Array(elem) if matches!(types.get(*elem), Type::Bits(radix_types::BitsWidth::B8))
    )
}

/// Return the value of a syntactic integer literal (or unary negation of one).
pub fn static_integer_magnitude(source: &HirExpression) -> Option<i128> {
    match &source.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => Some(i128::from(*value)),
        HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => match &inner.kind {
            HirExpressionKind::Literal(HirLiteral::Int(value)) => Some(-i128::from(*value)),
            _ => None,
        },
        _ => None,
    }
}

/// Build the diagnostic for a conversion registry conflict.
pub fn conversion_registry_conflict_error(
    pair: crate::scope::ConversionPair,
    conflict: crate::scope::ConversionRowConflict,
) -> SemanticError {
    let (id, first_span, second_span) = match conflict {
        crate::scope::ConversionRowConflict::Duplicate {
            first_span,
            second_span,
        } => (
            DiagnosticId::ConversionRegistryDuplicatePair,
            first_span,
            second_span,
        ),
        crate::scope::ConversionRowConflict::BuiltinShadow {
            builtin_span,
            user_span,
        } => (
            DiagnosticId::ConversionRegistryBuiltinShadow,
            builtin_span,
            user_span,
        ),
    };
    let dual_span = first_span.merge(second_span);
    SemanticError::from_id(id, SemanticErrorKind::DefinitionDuplicate, dual_span)
        .with_arg("source", pair.source.0.to_string())
        .with_arg("destination", pair.destination.0.to_string())
        .with_arg(
            "first_span",
            format!("{}..{}", first_span.start, first_span.end),
        )
        .with_arg(
            "second_span",
            format!("{}..{}", second_span.start, second_span.end),
        )
}

/// Canonical `SEM008` issue key for an invalid `complex<T>` component.
#[must_use]
pub fn complex_component_issue_name(issue: ComplexComponentIssue) -> &'static str {
    match issue {
        ComplexComponentIssue::UnsignedFloat => "complex_component_unsigned_float",
        ComplexComponentIssue::ExponentOnlyFloat => "complex_component_exponent_only_float",
        ComplexComponentIssue::PolicyFloat => "complex_component_policy_float",
        ComplexComponentIssue::NotBinaryFloat => "complex_component_not_binary_float",
    }
}

/// Format an `f64` value for store-range diagnostics.
pub fn format_float_diagnostic_value(value: f64) -> String {
    if value.is_nan() {
        "NaN".to_owned()
    } else if value.is_infinite() {
        if value.is_sign_negative() {
            "-∞".to_owned()
        } else {
            "∞".to_owned()
        }
    } else {
        value.to_string()
    }
}

/// Apply the appropriate policy for a compile-time fact or a runtime store.
pub fn float_store_verdict(
    types: &TypeTable,
    ty: TypeId,
    value: f64,
    fact: bool,
) -> Option<Result<f64, String>> {
    if fact {
        check_float_domain(types, ty, value)
    } else {
        apply_float_store_policy(types, ty, value)
    }
}

/// Construct the common diagnostic for an invalid proven float store.
pub fn float_store_error(value: f64, slot: String, span: Span) -> SemanticError {
    SemanticError::from_id(
        DiagnosticId::StoreConstantOutOfRange,
        SemanticErrorKind::TypeMismatch,
        span,
    )
    .with_arg("value", format_float_diagnostic_value(value))
    .with_arg("slot", slot)
}

/// Check a constant fact against the declared float domain without clamping.
pub fn check_float_domain(
    types: &TypeTable,
    mut ty: TypeId,
    value: f64,
) -> Option<Result<f64, String>> {
    ty = types.peel_access_marker(ty).1;
    while let Type::Alias(_, inner) = types.get(ty) {
        ty = types.peel_access_marker(*inner).1;
    }
    match types.get(ty) {
        Type::PolicyFloat(policy, width) => {
            let fmt = width.float_format()?;
            let slot = format!(
                "{}<{}>",
                match policy {
                    FloatPolicy::Trapping => "trapping",
                    FloatPolicy::Saturating => "saturating",
                },
                width.faber_spelling("float")
            );
            Some(
                if fmt.trapping_store_fails(value) || value.abs() > fmt.max_finite() {
                    Err(slot)
                } else {
                    Ok(fmt.round_f64(value))
                },
            )
        }
        Type::RangedFloat {
            policy,
            width,
            lo,
            hi,
            hi_inclusive,
        } => {
            let fmt = width.float_format()?;
            let slot = radix_types::ranged_float_display(*policy, *width, *lo, *hi, *hi_inclusive);
            let low = f64::from_bits(*lo);
            let high = f64::from_bits(*hi);
            Some(
                if !value.is_finite()
                    || fmt.trapping_store_fails(value)
                    || value.abs() > fmt.max_finite()
                    || value < low
                    || if *hi_inclusive {
                        value > high
                    } else {
                        value >= high
                    }
                {
                    Err(slot)
                } else {
                    Ok(fmt.round_f64(value))
                },
            )
        }
        _ => None,
    }
}

/// Apply a `trapping` or `saturating` float store policy (ranged or unranged).
pub fn apply_float_store_policy(
    types: &TypeTable,
    mut ty: TypeId,
    value: f64,
) -> Option<Result<f64, String>> {
    ty = types.peel_access_marker(ty).1;
    while let Type::Alias(_, inner) = types.get(ty) {
        ty = types.peel_access_marker(*inner).1;
    }
    match types.get(ty) {
        Type::PolicyFloat(policy, width) => {
            let fmt = width.float_format()?;
            let policy_word = match policy {
                FloatPolicy::Trapping => "trapping",
                FloatPolicy::Saturating => "saturating",
            };
            let slot = format!("{policy_word}<{}>", width.faber_spelling("float"));
            Some(match policy {
                FloatPolicy::Trapping => {
                    if fmt.trapping_store_fails(value) {
                        Err(slot)
                    } else {
                        Ok(fmt.round_f64(value))
                    }
                }
                FloatPolicy::Saturating => {
                    if value.is_nan() {
                        Err(slot)
                    } else {
                        Ok(fmt.finite_saturating_round_f64(value))
                    }
                }
            })
        }
        Type::RangedFloat {
            policy,
            width,
            lo,
            hi,
            hi_inclusive,
        } => {
            let fmt = width.float_format()?;
            let slot = radix_types::ranged_float_display(*policy, *width, *lo, *hi, *hi_inclusive);
            if value.is_nan() {
                return Some(Err(slot));
            }
            let lo_f = f64::from_bits(*lo);
            let hi_f = f64::from_bits(*hi);
            Some(match policy {
                FloatPolicy::Trapping => {
                    let rounded = fmt.round_f64(value);
                    let in_range = !rounded.is_nan()
                        && rounded >= lo_f
                        && if *hi_inclusive {
                            rounded <= hi_f
                        } else {
                            rounded < hi_f
                        };
                    if !fmt.trapping_store_fails(value) && in_range {
                        Ok(rounded)
                    } else {
                        Err(slot)
                    }
                }
                FloatPolicy::Saturating => {
                    let rounded = fmt.saturating_round_f64(value);
                    if rounded.is_nan() {
                        return Some(Err(slot));
                    }
                    let hi_clamp = if *hi_inclusive {
                        hi_f
                    } else {
                        match fmt.next_below(hi_f) {
                            Some(upper) => upper,
                            None => return Some(Err(slot)),
                        }
                    };
                    if rounded < lo_f {
                        Ok(fmt.round_f64(lo_f))
                    } else if rounded > hi_clamp {
                        Ok(fmt.round_f64(hi_clamp))
                    } else {
                        Ok(rounded)
                    }
                }
            })
        }
        _ => None,
    }
}

/// Return the largest non-companion `DefId` visited in a module.
pub fn max_def_id(hir: &HirModule) -> u32 {
    struct MaxDef(u32);
    impl HirVisitor for MaxDef {
        fn visit_def(&mut self, def_id: DefId, _name: Symbol) {
            if !def_id.is_companion() {
                self.0 = self.0.max(def_id.0);
            }
        }
    }
    let mut max = MaxDef(0);
    walk_program(&mut max, hir);
    max.0
}

/// Return the largest item, expression, or statement HIR ID visited in a module.
pub fn max_hir_id(hir: &HirModule) -> u32 {
    struct MaxId(u32);
    impl HirVisitor for MaxId {
        fn visit_item(&mut self, item: &radix_hir::HirItem) {
            self.0 = self.0.max(item.id.0);
            radix_hir::visit::walk_item(self, item);
        }
        fn visit_expr(&mut self, expr: &HirExpression) {
            self.0 = self.0.max(expr.id.0);
            walk_expr(self, expr);
        }
        fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
            self.0 = self.0.max(stmt.id.0);
            radix_hir::visit::walk_stmt(self, stmt);
        }
    }
    let mut max = MaxId(0);
    walk_program(&mut max, hir);
    max.0
}

/// Return the rank of a tensor shape index expression when statically known.
pub fn tensor_shape_rank(types: &TypeTable, shape: IndexId) -> Option<u64> {
    match types.get_index(shape) {
        IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Affine { .. }
        | IndexExpr::Divide { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Scale { .. } => Some(1),
        IndexExpr::Tuple(dims) => Some(dims.len() as u64),
        IndexExpr::Infer(_) | IndexExpr::Unspecified => None,
    }
}

/// Return the single unkeyed axis index for a grouped reduction coordinate list.
pub fn grouped_arg_reduced_axis(
    group: &HirExpression,
    coordinates: &[(DefId, Symbol)],
) -> Option<usize> {
    let keys = radix_hir::reduction_group_keys(group);
    if coordinates.len() < 2 || keys.len() + 1 != coordinates.len() {
        return None;
    }
    let mut keyed = vec![false; coordinates.len()];
    for key in keys {
        let HirExpressionKind::Path(id) = &key.kind else {
            return None;
        };
        let axis = coordinates
            .iter()
            .position(|(coordinate, _)| coordinate == id)?;
        if std::mem::replace(&mut keyed[axis], true) {
            return None;
        }
    }
    keyed.iter().position(|is_key| !is_key)
}

/// Whether a constant-bounded unstepped range expression is proven nonempty.
pub fn range_proven_nonempty(source: &HirExpression) -> bool {
    let HirExpressionKind::Range {
        start,
        end,
        step: None,
        kind,
        ..
    } = &source.kind
    else {
        return false;
    };
    let (Some(a), Some(b)) = (
        crate::passes::const_int::const_int_value(start),
        crate::passes::const_int::const_int_value(end),
    ) else {
        return false;
    };
    match kind {
        radix_hir::HirRangeKind::Exclusive => a < b,
        radix_hir::HirRangeKind::Inclusive => a <= b,
    }
}

/// Whether `ty` is a numeric scalar admitted by reduction/scan policy validation.
pub fn is_numeric_scalar(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(ty),
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Float)
            | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
            | Type::Rational
    )
}

/// Whether `name` is one of the higher-order collection/tensor methods eligible for AIR callback lifting.
pub fn is_higher_order_method(name: &str) -> bool {
    matches!(
        radix_intrinsics::IntrinsicId::from_canonical_key(name),
        Some(
            radix_intrinsics::IntrinsicId::Reduce
                | radix_intrinsics::IntrinsicId::Cumulate
                | radix_intrinsics::IntrinsicId::Map
                | radix_intrinsics::IntrinsicId::Filter
        )
    )
}
