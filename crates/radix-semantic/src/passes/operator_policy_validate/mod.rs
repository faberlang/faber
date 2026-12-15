//! Post-specialization resolution and compatibility validation for `<via V>`
//! policy parameters in `reduce via`, `scan via`, and `sort via` heads.
//!
//! `air_specialize` stays diagnostic-free and locale-agnostic: it records every
//! cloned `Reduction`, `Scan`, and `Sort` node whose operator or direction came
//! from a policy parameter in `AirSpecializationReport::operator_policy_exprs`.
//! Callers run [`validate_specialized_operator_policies`] immediately after
//! specialization with the active reader `LocalePack` to resolve concrete policy
//! words into `HirReductionOp` / `HirSortDirection`, rewrite the HIR nodes in
//! place, and enforce the same concrete operator, term-type, nullability,
//! identity, and result-type laws as non-generic typechecking.

mod reduction;
mod scan;

use super::air_specialize::AirSpecializationReport;
use crate::locale::{
    LocalePack, OperatorPolicySlot, SpecializedOperatorPolicy, SpecializedPolicyLookup,
    specialized_operator_policy,
};
use crate::lower::expr::{localized_policy_slot_choices, policy_slot_choices};
use crate::{SemanticError, SemanticErrorKind, Type, TypeId, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_diagnostics::DiagnosticId;
use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut, walk_stmt};
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirId, HirModule, HirReductionOp,
    HirSortDirection, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, KeywordId, Span, Symbol};
use radix_types::{GenericPolicyArg, NumericWidth, Primitive};

/// Resolve and validate concrete `reduce via`, `scan via`, and `sort via` policy
/// bindings substituted by specialization.
///
/// Rewrites concrete `HirReductionOp::Param` and `HirSortDirection::Param` slots
/// in place on newly materialized instances and checks operator legality, term
/// types, extremum identity/nullability, and concrete result compatibility
/// against the written expected type.
pub fn validate_specialized_operator_policies(
    hir: &mut HirModule,
    report: &AirSpecializationReport,
    types: &mut TypeTable,
    interner: &Interner,
    locale_pack: Option<&LocalePack>,
) -> Vec<SemanticError> {
    if report.operator_policy_exprs.is_empty() {
        return Vec::new();
    }
    let instances: FxHashSet<DefId> = report.instance_defs.iter().map(|(_, def)| *def).collect();
    let targets: FxHashMap<HirId, GenericPolicyArg> =
        report.operator_policy_exprs.iter().copied().collect();
    let mut validator = OperatorPolicyValidator {
        types,
        interner,
        locale_pack,
        targets,
        in_kernel: false,
        remaining_policy_params: FxHashSet::default(),
        errors: Vec::new(),
    };
    for item in &mut hir.items {
        if instances.contains(&item.def_id)
            && let radix_hir::HirItemKind::Function(function) = &mut item.kind
        {
            validator.in_kernel = function.is_kernel;
            validator.remaining_policy_params = function
                .type_params
                .iter()
                .filter(|param| param.kind == radix_syntax::GenericParamKind::Policy)
                .map(|param| param.name)
                .collect();
            validator.visit_function_mut(function);
        }
    }
    validator.errors
}

pub(super) struct OperatorPolicyValidator<'a> {
    pub(super) types: &'a mut TypeTable,
    pub(super) interner: &'a Interner,
    pub(super) locale_pack: Option<&'a LocalePack>,
    targets: FxHashMap<HirId, GenericPolicyArg>,
    pub(super) in_kernel: bool,
    remaining_policy_params: FxHashSet<Symbol>,
    errors: Vec<SemanticError>,
}

impl OperatorPolicyValidator<'_> {
    pub(super) fn push_type_mismatch(&mut self, id: DiagnosticId, span: Span) {
        self.errors.push(SemanticError::from_id(
            id,
            SemanticErrorKind::TypeMismatch,
            span,
        ));
    }

    fn push_unknown_slot(&mut self, id: DiagnosticId, word: String, span: Span) {
        let (list_arg, keys) = policy_slot_choices(id);
        let choices = localized_policy_slot_choices(self.locale_pack, keys);
        self.errors.push(
            SemanticError::from_id(id, SemanticErrorKind::TypeMismatch, span)
                .with_arg("word", word)
                .with_arg(list_arg, choices),
        );
    }

    pub(super) fn resolve_reduction_op(
        &mut self,
        binding: GenericPolicyArg,
        unknown_id: DiagnosticId,
        span: Span,
    ) -> Option<HirReductionOp> {
        match binding {
            GenericPolicyArg::Param(sym) => {
                if self.remaining_policy_params.contains(&sym) {
                    return None;
                }
                let word = self.interner.resolve(sym).to_owned();
                self.push_unknown_slot(unknown_id, word, span);
                None
            }
            GenericPolicyArg::Infer(_) => {
                self.push_unknown_slot(unknown_id, "_".to_owned(), span);
                None
            }
            GenericPolicyArg::Policy(word_sym) => {
                if let Some(pack) = self.locale_pack {
                    match specialized_operator_policy(
                        pack,
                        self.interner,
                        binding,
                        OperatorPolicySlot::ReductionOrScan,
                    ) {
                        SpecializedPolicyLookup::Resolved(
                            SpecializedOperatorPolicy::Reduction(op),
                        ) => Some(op),
                        SpecializedPolicyLookup::IncompatibleWord
                        | SpecializedPolicyLookup::Unresolved
                        | SpecializedPolicyLookup::Resolved(SpecializedOperatorPolicy::Sort(_)) => {
                            let word = self.interner.resolve(word_sym).to_owned();
                            self.push_unknown_slot(unknown_id, word, span);
                            None
                        }
                    }
                } else {
                    let word = self.interner.resolve(word_sym);
                    if let Some(op) = KeywordId::from_canonical_key(word)
                        .and_then(HirReductionOp::from_keyword_id)
                    {
                        Some(op)
                    } else {
                        self.push_unknown_slot(unknown_id, word.to_owned(), span);
                        None
                    }
                }
            }
        }
    }

    fn resolve_sort_direction(
        &mut self,
        binding: GenericPolicyArg,
        span: Span,
    ) -> Option<HirSortDirection> {
        match binding {
            GenericPolicyArg::Param(sym) => {
                if self.remaining_policy_params.contains(&sym) {
                    return None;
                }
                let word = self.interner.resolve(sym).to_owned();
                self.push_unknown_slot(DiagnosticId::SortUnknownDirection, word, span);
                None
            }
            GenericPolicyArg::Infer(_) => {
                self.push_unknown_slot(DiagnosticId::SortUnknownDirection, "_".to_owned(), span);
                None
            }
            GenericPolicyArg::Policy(word_sym) => {
                if let Some(pack) = self.locale_pack {
                    match specialized_operator_policy(
                        pack,
                        self.interner,
                        binding,
                        OperatorPolicySlot::Sort,
                    ) {
                        SpecializedPolicyLookup::Resolved(SpecializedOperatorPolicy::Sort(dir)) => {
                            Some(dir)
                        }
                        SpecializedPolicyLookup::IncompatibleWord
                        | SpecializedPolicyLookup::Unresolved
                        | SpecializedPolicyLookup::Resolved(
                            SpecializedOperatorPolicy::Reduction(_),
                        ) => {
                            let word = self.interner.resolve(word_sym).to_owned();
                            self.push_unknown_slot(DiagnosticId::SortUnknownDirection, word, span);
                            None
                        }
                    }
                } else {
                    let word = self.interner.resolve(word_sym);
                    if let Some(dir) = KeywordId::from_canonical_key(word)
                        .and_then(HirSortDirection::from_keyword_id)
                    {
                        Some(dir)
                    } else {
                        self.push_unknown_slot(
                            DiagnosticId::SortUnknownDirection,
                            word.to_owned(),
                            span,
                        );
                        None
                    }
                }
            }
        }
    }

    pub(super) fn coordinate_integer_type(&mut self) -> TypeId {
        if self.in_kernel {
            self.types.sized_numeric(Primitive::Int, NumericWidth::I32)
        } else {
            self.types.primitive(Primitive::Int)
        }
    }
}

impl HirVisitorMut for OperatorPolicyValidator<'_> {
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        // Validate nested heads bottom-up so an outer reduction/scan observes the
        // finalized concrete types of any nested parameterized head in its body/source.
        walk_expr_mut(self, expr);
        let Some(&binding) = self.targets.get(&expr.id) else {
            return;
        };
        match &mut expr.kind {
            HirExpressionKind::Sort { direction, .. } => {
                if matches!(direction, HirSortDirection::Param(_))
                    && let Some(concrete) = self.resolve_sort_direction(binding, expr.span)
                {
                    *direction = concrete;
                }
            }
            HirExpressionKind::Scan { .. } => self.validate_scan(expr, binding),
            HirExpressionKind::Reduction { .. } => self.validate_reduction(expr, binding),
            _ => {}
        }
    }
}

/// Extract the return expression type from a reduction or scan body without crossing
/// nested closures, reductions, scans, or sorts.
pub(super) fn block_return_type(block: &HirBlock) -> Option<TypeId> {
    struct TermTypeVisitor(Option<TypeId>);

    impl HirVisitor for TermTypeVisitor {
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if let HirStatementKind::Return(Some(value)) = &stmt.kind
                && self.0.is_none()
            {
                self.0 = value.ty;
            }
            walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(
                expr.kind,
                HirExpressionKind::Closure { .. }
                    | HirExpressionKind::Reduction { .. }
                    | HirExpressionKind::CarriedReduction { .. }
                    | HirExpressionKind::CarriedReduce { .. }
                    | HirExpressionKind::Scan { .. }
                    | HirExpressionKind::Sort { .. }
            ) {
                return;
            }
            walk_expr(self, expr);
        }
    }

    let mut visitor = TermTypeVisitor(None);
    visitor.visit_block(block);
    visitor.0.or_else(|| block.expr.as_ref().and_then(|e| e.ty))
}

pub(super) fn peel_alias_and_access(types: &TypeTable, mut ty: TypeId) -> TypeId {
    loop {
        ty = types.peel_access_marker(ty).1;
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            _ => return ty,
        }
    }
}

pub(super) fn sum_result_type(types: &mut TypeTable, elem: TypeId, is_device: bool) -> TypeId {
    if is_device {
        return elem;
    }
    let width = match types.get(elem) {
        Type::SizedNumeric(Primitive::Int, width)
        | Type::ModularWord(width)
        | Type::SaturatingWord(width) => Some(*width),
        _ => None,
    };
    let Some((lo, _)) = width.and_then(NumericWidth::integer_range) else {
        return elem;
    };
    if lo < 0 {
        types.primitive(Primitive::Int)
    } else {
        types.sized_numeric(Primitive::Int, NumericWidth::U64)
    }
}
