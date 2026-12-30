//! Set and range inclusion glyph (`⊂`, `⊆`, `⊃`, `⊇`) type checking and canonical rewrite.
//!
//! Lowering turns `a ⊂ b`, `a ⊆ b`, `a ⊃ b`, and `a ⊇ b` into marker
//! `MethodCall` nodes (`__faber_glyph_inclusion:<canonical>`) and marks the
//! expression ID with `HirExprMarkKind::Glyph`. `check_method_call` intercepts
//! recognized markers via [`InclusionOp::from_marker`] before ordinary method
//! lookup so non-set/non-range receivers (including classes that happen to
//! declare a `.subset` method, lists, strings, and scalars) are rejected with
//! structured `SEM010` diagnostics rather than dispatching to unrelated
//! methods.
//!
//! Valid matching-element `set<T>` pairs, matching-bound unit-step `range<T>` pairs,
//! and compatible named spaces
//! pairs rewrite the marker symbol to the canonical intrinsic (`subset`,
//! `subseteq`, `supset`, `supseteq`), so every downstream pass and backend
//! lowers glyphs and methods identically while `radix-hir-faber` preserves the
//! authored glyph via its presentation mark.

use crate::passes::typecheck::TypeChecker;
use crate::{SemanticErrorKind, Type, TypeId};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{HirCallArg, HirExpression, HirExpressionKind};
use radix_lexer::{Span, Symbol};

/// Closed set of recognized inclusion glyph operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::passes::typecheck) enum InclusionOp {
    /// Strict subset (`⊂` ↔ `subset`).
    Subset,
    /// Subset or equal (`⊆` ↔ `subseteq`).
    SubsetEq,
    /// Strict superset (`⊃` ↔ `supset`).
    Supset,
    /// Superset or equal (`⊇` ↔ `supseteq`).
    SupsetEq,
}

impl InclusionOp {
    /// Parse a lowered inclusion glyph marker into its typed operator identity.
    ///
    /// Returns `None` for any method name outside the four exact canonical
    /// markers so unrecognized names never fall back to a substitute glyph.
    pub(in crate::passes::typecheck) fn from_marker(name: &str) -> Option<Self> {
        let canonical = name.strip_prefix(crate::lower::INCLUSION_GLYPH_MARKER)?;
        match canonical {
            "subset" => Some(Self::Subset),
            "subseteq" => Some(Self::SubsetEq),
            "supset" => Some(Self::Supset),
            "supseteq" => Some(Self::SupsetEq),
            _ => None,
        }
    }

    /// Canonical set intrinsic stem for this operator.
    const fn canonical(self) -> &'static str {
        match self {
            Self::Subset => "subset",
            Self::SubsetEq => "subseteq",
            Self::Supset => "supset",
            Self::SupsetEq => "supseteq",
        }
    }

    /// Authored Unicode operator glyph for diagnostics.
    const fn glyph(self) -> &'static str {
        match self {
            Self::Subset => "⊂",
            Self::SubsetEq => "⊆",
            Self::Supset => "⊃",
            Self::SupsetEq => "⊇",
        }
    }

    /// Matching static space relation for compatible `spatium` operands.
    const fn space_relation(self) -> radix_types::space::SpaceRelation {
        match self {
            Self::Subset => radix_types::space::SpaceRelation::Subset,
            Self::SubsetEq => radix_types::space::SpaceRelation::SubsetEq,
            Self::Supset => radix_types::space::SpaceRelation::Superset,
            Self::SupsetEq => radix_types::space::SpaceRelation::SupersetEq,
        }
    }
}

impl TypeChecker<'_> {
    /// Validate a set or range inclusion glyph (`⊂`, `⊆`, `⊃`, `⊇`) and rewrite
    /// its marker symbol to the canonical intrinsic.
    ///
    /// Both operands must resolve (after peeling aliases and access markers) to
    /// compatible spaces, `copia<T>` with invariant matching element types, or unit-step
    /// `intervallum<T>` with invariant matching bound types. An `empty` literal
    /// on one side adopts a `set<T>` peer; a range peer rejects `empty` as an
    /// invalid range literal; any non-set/non-range peer is diagnosed
    /// immediately, and bracket literals or other forms are never coerced.
    ///
    /// Always returns `bivalens`, including after reporting operand diagnostics,
    /// so enclosing conditions and boolean bindings do not accumulate spurious
    /// follow-on type mismatches.
    pub(in crate::passes::typecheck) fn check_inclusion_glyph(
        &mut self,
        lhs: &mut HirExpression,
        name: &mut Symbol,
        args: &mut [HirCallArg],
        op: InclusionOp,
    ) -> TypeId {
        if let Some(interner) = self.interner
            && let Some(canonical_symbol) = interner.lookup(op.canonical())
        {
            *name = canonical_symbol;
        }
        let op_glyph = op.glyph();
        let Some(rhs_arg) = args.first_mut() else {
            self.check_expr(lhs);
            return self.bool_type();
        };
        let rhs = &mut rhs_arg.expr;

        if self.check_space_relation_operands(lhs, rhs, op.space_relation()) {
            return self.bool_type();
        }

        let lhs_is_empty = matches!(lhs.kind, HirExpressionKind::Empty);
        let rhs_is_empty = matches!(rhs.kind, HirExpressionKind::Empty);

        // An `empty` literal on one side adopts a concrete `set<T>` peer;
        // `range<T>` has no `empty` literal (write `0 ‥ 0`), so diagnosing
        // against the expected range rejects `empty` directly, while a
        // non-set/non-range peer reports `inclusion_requires_set`.
        if lhs_is_empty && !rhs_is_empty {
            let rhs_ty = self.check_expr(rhs);
            let rhs_payload = self.peeled_value_carrier(rhs_ty);
            if matches!(self.types.get(rhs_payload), Type::Error) {
                lhs.ty = Some(self.error_type);
                return self.bool_type();
            }
            if !matches!(self.types.get(rhs_payload), Type::Set(_) | Type::Range(..)) {
                lhs.ty = Some(self.error_type);
                self.reject_inclusion_non_set(op_glyph, rhs_ty, rhs.span);
                return self.bool_type();
            }
            self.check_expr_with_expected(lhs, Some(rhs_payload));
            return self.bool_type();
        }
        if !lhs_is_empty && rhs_is_empty {
            let lhs_ty = self.check_expr(lhs);
            let lhs_payload = self.peeled_value_carrier(lhs_ty);
            if matches!(self.types.get(lhs_payload), Type::Error) {
                rhs.ty = Some(self.error_type);
                return self.bool_type();
            }
            if !matches!(self.types.get(lhs_payload), Type::Set(_) | Type::Range(..)) {
                rhs.ty = Some(self.error_type);
                self.reject_inclusion_non_set(op_glyph, lhs_ty, lhs.span);
                return self.bool_type();
            }
            self.check_expr_with_expected(rhs, Some(lhs_payload));
            return self.bool_type();
        }

        let lhs_ty = self.check_expr(lhs);
        let rhs_ty = self.check_expr(rhs);
        let lhs_payload = self.peeled_value_carrier(lhs_ty);
        let rhs_payload = self.peeled_value_carrier(rhs_ty);

        if matches!(self.types.get(lhs_payload), Type::Error)
            || matches!(self.types.get(rhs_payload), Type::Error)
        {
            return self.bool_type();
        }

        let lhs_kind = self.types.get(lhs_payload).clone();
        let rhs_kind = self.types.get(rhs_payload).clone();
        match (lhs_kind, rhs_kind) {
            (Type::Set(_), Type::Set(_)) => {
                let before = self.errors.len();
                self.unify_assign_issue(
                    rhs_payload,
                    lhs_payload,
                    rhs.span,
                    radix_diagnostics::DiagnosticId::InclusionOperandTypeMismatch,
                );
                self.attach_inclusion_mismatch_args(before, op_glyph, lhs_ty, rhs_ty);
            }
            (Type::Range(lhs_bound, _), Type::Range(rhs_bound, _)) => {
                if !self.intervallum_step_is_one(lhs_payload) {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::IntervalValueStepUnsupported,
                        lhs.span,
                    );
                    return self.bool_type();
                }
                if !self.intervallum_step_is_one(rhs_payload) {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::IntervalValueStepUnsupported,
                        rhs.span,
                    );
                    return self.bool_type();
                }
                let before = self.errors.len();
                self.unify_invariant_issue(
                    rhs_bound,
                    lhs_bound,
                    rhs.span,
                    radix_diagnostics::DiagnosticId::InclusionOperandTypeMismatch,
                );
                self.attach_inclusion_mismatch_args(before, op_glyph, lhs_ty, rhs_ty);
            }
            (Type::Set(_), Type::Range(..)) | (Type::Range(..), Type::Set(_)) => {
                let expected = self.format_type_for_diagnostic(lhs_ty);
                let found = self.format_type_for_diagnostic(rhs_ty);
                self.error_id_with_args(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::InclusionOperandTypeMismatch,
                    rhs.span,
                    &[
                        ("op", op_glyph.to_owned()),
                        ("expected", expected),
                        ("found", found),
                    ],
                );
            }
            (lhs_other, _) if !matches!(lhs_other, Type::Set(_) | Type::Range(..)) => {
                self.reject_inclusion_non_set(op_glyph, lhs_ty, lhs.span);
            }
            _ => {
                self.reject_inclusion_non_set(op_glyph, rhs_ty, rhs.span);
            }
        }
        self.bool_type()
    }

    /// Attach `op`, `expected`, and `found` facts to any mismatch diagnostic
    /// recorded since `before`.
    fn attach_inclusion_mismatch_args(
        &mut self,
        before: usize,
        op_glyph: &'static str,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
    ) {
        if self.errors.len() <= before {
            return;
        }
        let expected = self.format_type_for_diagnostic(lhs_ty);
        let found = self.format_type_for_diagnostic(rhs_ty);
        for err in &mut self.errors[before..] {
            if err.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::InclusionOperandTypeMismatch)
            {
                err.args.push(DiagnosticArg::new("op", op_glyph));
                err.args
                    .push(DiagnosticArg::new("expected", expected.clone()));
                err.args.push(DiagnosticArg::new("found", found.clone()));
            }
        }
    }

    /// Resolve aliases, substitutions, and outer access markers on one operand.
    pub(super) fn peeled_value_carrier(&mut self, ty: TypeId) -> TypeId {
        let carrier = self.value_carrier_type(ty);
        let (_, payload) = self.types.peel_access_marker(carrier);
        self.resolve_inferred_type(payload)
    }

    /// Report a non-set operand with `op` and its formatted type as `found`.
    fn reject_inclusion_non_set(&mut self, op_glyph: &'static str, operand_ty: TypeId, span: Span) {
        let found = self.format_type_for_diagnostic(operand_ty);
        self.error_id_with_args(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::InclusionRequiresSet,
            span,
            &[("op", op_glyph.to_owned()), ("found", found)],
        );
    }
}
