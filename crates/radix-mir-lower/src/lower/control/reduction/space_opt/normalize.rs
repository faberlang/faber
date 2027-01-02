//! Bounded, exact integer quadratic normalizer for whole-space extremum reductions.
//!
//! Turns sums of squared affine expressions (including through locals, zero-argument space
//! methods, and pure local helpers) into canonical constant, unary (`sq * x² + lin * x`), and
//! unordered pair (`coeff * x_i * x_j`, `i < j`) terms with provenance and an exact compiler-side
//! `i128` evaluator. Keeps outputs provisional pending numeric range validation (`#3084`) and
//! declines unsupported operations, degree > 2, floating-point values, unsafe conversion/store
//! boundaries, coefficient overflow, or budget violations cleanly without partial output.

use super::super::ReductionExpr;
use super::candidate::{NumericArithmeticPolicy, SpaceExtremumCandidate, body_has_effects};
use super::safety::{ReuseLegality, SafetyDeclineReason, SpaceSafetyReport};
use crate::lower::FunctionBuilder;
use crate::lower::context::FrozenDeclarationMaps;
use handroll::FxHashMap;
use radix_hir::{
    DefId, HirArgMarker, HirBinOp, HirBlock, HirCallArg, HirConversionTarget, HirExpression, HirExpressionKind,
    HirFunction, HirId, HirLiteral, HirParamMode, HirStatement, HirStatementKind, HirUnOp,
};
use radix_types::{IntPolicy, NumericWidth, Primitive, SpaceDomainSpec, Type, TypeId, TypeTable};
use std::collections::{BTreeMap, BTreeSet};

/// Traversal and polynomial budgets preventing runaway expression or expansion work.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NormalizeBudget {
    pub max_nodes: usize,
    pub max_terms: usize,
    pub max_factors: usize,
    pub max_expr_depth: usize,
    pub max_call_depth: usize,
}

impl Default for NormalizeBudget {
    fn default() -> Self {
        Self { max_nodes: 2048, max_terms: 128, max_factors: 64, max_expr_depth: 64, max_call_depth: 4 }
    }
}

/// Which normalization budget was exceeded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormalizeBudgetKind {
    Nodes,
    Terms,
    Factors,
    ExprDepth,
    CallDepth,
}

/// HIR expression and optional helper callee provenance for a normalized term.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TermProvenance {
    pub expr_id: HirId,
    pub helper_callee: Option<DefId>,
}

impl Ord for TermProvenance {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (self.expr_id.0, self.helper_callee.map(|id| id.0)).cmp(&(other.expr_id.0, other.helper_callee.map(|id| id.0)))
    }
}

impl PartialOrd for TermProvenance {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Canonical unary quadratic term `square_coeff * x² + linear_coeff * x` on one axis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnaryQuadraticTerm {
    pub axis_index: usize,
    pub axis_def_id: DefId,
    pub linear_coeff: i128,
    pub square_coeff: i128,
    pub provenance: Vec<TermProvenance>,
}

/// Canonical unordered pair term `coeff * x_left * x_right` with `left_axis < right_axis`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PairQuadraticTerm {
    pub left_axis: usize,
    pub right_axis: usize,
    pub left_axis_def_id: DefId,
    pub right_axis_def_id: DefId,
    pub coeff: i128,
    pub provenance: Vec<TermProvenance>,
}

/// Validation status of a normalized quadratic form.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormalizationStatus {
    /// Numeric range and overflow validation pending `#3084`.
    Provisional,
}

/// Canonical exact integer quadratic polynomial over space axes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormalizedQuadratic {
    pub status: NormalizationStatus,
    pub constant: i128,
    pub constant_provenance: Vec<TermProvenance>,
    pub unary: BTreeMap<usize, UnaryQuadraticTerm>,
    pub pairs: BTreeMap<(usize, usize), PairQuadraticTerm>,
    pub expanded_squares: usize,
}

impl NormalizedQuadratic {
    /// Return present unary axis indices in ascending order.
    #[allow(dead_code)] // Consumed by downstream optimization units and tests.
    #[must_use]
    pub fn present_unary_axes(&self) -> Vec<usize> {
        self.unary.keys().copied().collect()
    }

    /// Return present unordered pair indices `(i, j)` with `i < j` in ascending order.
    #[allow(dead_code)] // Consumed by downstream optimization units and tests.
    #[must_use]
    pub fn present_pairs(&self) -> Vec<(usize, usize)> {
        self.pairs.keys().copied().collect()
    }

    /// Return total factor count (`1 + unary.len() + pairs.len()`).
    #[allow(dead_code)] // Consumed by downstream optimization units and tests.
    #[must_use]
    pub fn factor_count(&self) -> usize {
        1 + self.unary.len() + self.pairs.len()
    }

    /// Exact checked `i128` compiler-side oracle evaluator.
    ///
    /// Computes `constant + sum_i (sq_i * v_i² + lin_i * v_i) + sum_{i<j} c_{ij} * v_i * v_j`,
    /// returning `None` on rank mismatch or `i128` overflow.
    #[allow(dead_code)] // Consumed by downstream optimization units and tests.
    #[must_use]
    pub fn evaluate_exact(&self, axis_values: &[i128]) -> Option<i128> {
        let mut total = self.constant;
        for (&axis_index, term) in &self.unary {
            let &value = axis_values.get(axis_index)?;
            let sq_term = if term.square_coeff == 0 {
                0
            } else {
                value.checked_mul(value)?.checked_mul(term.square_coeff)?
            };
            let lin_term = if term.linear_coeff == 0 {
                0
            } else {
                value.checked_mul(term.linear_coeff)?
            };
            total = total.checked_add(sq_term)?.checked_add(lin_term)?;
        }
        for (&(left, right), term) in &self.pairs {
            let &lv = axis_values.get(left)?;
            let &rv = axis_values.get(right)?;
            let prod = if term.coeff == 0 {
                0
            } else {
                lv.checked_mul(rv)?.checked_mul(term.coeff)?
            };
            total = total.checked_add(prod)?;
        }
        Some(total)
    }

    /// Evaluate the unary contribution `sq * value² + lin * value` for `axis_index`.
    #[allow(dead_code)] // Consumed by downstream optimization units and tests.
    #[must_use]
    pub fn evaluate_unary(&self, axis_index: usize, value: i128) -> Option<i128> {
        let Some(term) = self.unary.get(&axis_index) else {
            return Some(0);
        };
        let sq_term = if term.square_coeff == 0 {
            0
        } else {
            value.checked_mul(value)?.checked_mul(term.square_coeff)?
        };
        let lin_term = if term.linear_coeff == 0 {
            0
        } else {
            value.checked_mul(term.linear_coeff)?
        };
        sq_term.checked_add(lin_term)
    }

    /// Evaluate the pairwise contribution `coeff * lv * rv` for `(left, right)`.
    #[allow(dead_code)] // Consumed by downstream optimization units and tests.
    #[must_use]
    pub fn evaluate_pair(&self, left: usize, right: usize, lv: i128, rv: i128) -> Option<i128> {
        if left == right {
            return None;
        }
        let key = if left < right { (left, right) } else { (right, left) };
        let Some(term) = self.pairs.get(&key) else {
            return Some(0);
        };
        if term.coeff == 0 {
            return Some(0);
        }
        lv.checked_mul(rv)?.checked_mul(term.coeff)
    }
}

/// Structured reason quadratic normalization declined a reduction body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NormalizeDecline {
    SafetyNotAdmitted(SafetyDeclineReason),
    FloatingPointNotAdmitted(HirId),
    DegreeExceeded {
        expr_id: HirId,
        lhs_degree: u8,
        rhs_degree: u8,
    },
    UnsafeConversionBoundary(HirId),
    UnsupportedOperation(HirId),
    CoefficientOverflow(HirId),
    BudgetExceeded {
        expr_id: HirId,
        kind: NormalizeBudgetKind,
    },
    MissingReturnTerm,
    UnresolvedSpaceDomain,
}

#[derive(Debug, Clone, Default)]
struct ExactPoly {
    constant: i128,
    constant_prov: BTreeSet<TermProvenance>,
    linear: BTreeMap<usize, i128>,
    linear_prov: BTreeMap<usize, BTreeSet<TermProvenance>>,
    square: BTreeMap<usize, i128>,
    square_prov: BTreeMap<usize, BTreeSet<TermProvenance>>,
    pair: BTreeMap<(usize, usize), i128>,
    pair_prov: BTreeMap<(usize, usize), BTreeSet<TermProvenance>>,
    expanded_squares: usize,
}

impl ExactPoly {
    fn zero() -> Self {
        Self::default()
    }

    fn constant(value: i128, prov: TermProvenance) -> Self {
        if value == 0 {
            return Self::zero();
        }
        Self { constant: value, constant_prov: BTreeSet::from([prov]), ..Self::default() }
    }

    fn axis(axis_index: usize, prov: TermProvenance) -> Self {
        Self {
            linear: BTreeMap::from([(axis_index, 1)]),
            linear_prov: BTreeMap::from([(axis_index, BTreeSet::from([prov]))]),
            ..Self::default()
        }
    }

    fn degree(&self) -> u8 {
        if !self.square.is_empty() || !self.pair.is_empty() {
            2
        } else if !self.linear.is_empty() {
            1
        } else {
            0
        }
    }

    fn term_count(&self) -> usize {
        usize::from(self.constant != 0) + self.linear.len() + self.square.len() + self.pair.len()
    }

    fn factor_count(&self) -> usize {
        let extra_square_axes = self
            .square
            .keys()
            .filter(|axis| !self.linear.contains_key(axis))
            .count();
        1 + self.linear.len() + extra_square_axes + self.pair.len()
    }

    fn check_budgets(&self, expr_id: HirId, budget: NormalizeBudget) -> Result<(), NormalizeDecline> {
        if self.term_count() > budget.max_terms {
            return Err(NormalizeDecline::BudgetExceeded { expr_id, kind: NormalizeBudgetKind::Terms });
        }
        if self.factor_count() > budget.max_factors {
            return Err(NormalizeDecline::BudgetExceeded { expr_id, kind: NormalizeBudgetKind::Factors });
        }
        Ok(())
    }

    fn is_same_affine(&self, other: &Self) -> bool {
        self.degree() == 1 && other.degree() == 1 && self.constant == other.constant && self.linear == other.linear
    }

    fn neg(&self, expr_id: HirId, prov: TermProvenance) -> Result<Self, NormalizeDecline> {
        let mut out = Self::zero();
        out.expanded_squares = self.expanded_squares;
        if self.constant != 0 {
            out.constant = self
                .constant
                .checked_neg()
                .ok_or(NormalizeDecline::CoefficientOverflow(expr_id))?;
            out.constant_prov = self.constant_prov.clone();
            out.constant_prov.insert(prov);
        }
        for (&axis, &coeff) in &self.linear {
            let neg_c = coeff
                .checked_neg()
                .ok_or(NormalizeDecline::CoefficientOverflow(expr_id))?;
            out.linear.insert(axis, neg_c);
            let mut p = self.linear_prov.get(&axis).cloned().unwrap_or_default();
            p.insert(prov);
            out.linear_prov.insert(axis, p);
        }
        for (&axis, &coeff) in &self.square {
            let neg_c = coeff
                .checked_neg()
                .ok_or(NormalizeDecline::CoefficientOverflow(expr_id))?;
            out.square.insert(axis, neg_c);
            let mut p = self.square_prov.get(&axis).cloned().unwrap_or_default();
            p.insert(prov);
            out.square_prov.insert(axis, p);
        }
        for (&pair_key, &coeff) in &self.pair {
            let neg_c = coeff
                .checked_neg()
                .ok_or(NormalizeDecline::CoefficientOverflow(expr_id))?;
            out.pair.insert(pair_key, neg_c);
            let mut p = self.pair_prov.get(&pair_key).cloned().unwrap_or_default();
            p.insert(prov);
            out.pair_prov.insert(pair_key, p);
        }
        Ok(out)
    }

    fn add_or_sub(
        &self,
        other: &Self,
        subtract: bool,
        expr_id: HirId,
        prov: TermProvenance,
        budget: NormalizeBudget,
    ) -> Result<Self, NormalizeDecline> {
        let mut out = Self::zero();
        out.expanded_squares = self.expanded_squares.saturating_add(other.expanded_squares);

        let rhs_const = if subtract {
            other
                .constant
                .checked_neg()
                .ok_or(NormalizeDecline::CoefficientOverflow(expr_id))?
        } else {
            other.constant
        };
        let sum_const = self
            .constant
            .checked_add(rhs_const)
            .ok_or(NormalizeDecline::CoefficientOverflow(expr_id))?;
        if sum_const != 0 {
            out.constant = sum_const;
            out.constant_prov.extend(self.constant_prov.iter().copied());
            out.constant_prov
                .extend(other.constant_prov.iter().copied());
            out.constant_prov.insert(prov);
        }

        combine_coeff_maps(
            &self.linear,
            &self.linear_prov,
            &other.linear,
            &other.linear_prov,
            subtract,
            expr_id,
            prov,
            &mut out.linear,
            &mut out.linear_prov,
        )?;
        combine_coeff_maps(
            &self.square,
            &self.square_prov,
            &other.square,
            &other.square_prov,
            subtract,
            expr_id,
            prov,
            &mut out.square,
            &mut out.square_prov,
        )?;
        combine_coeff_maps(
            &self.pair,
            &self.pair_prov,
            &other.pair,
            &other.pair_prov,
            subtract,
            expr_id,
            prov,
            &mut out.pair,
            &mut out.pair_prov,
        )?;

        out.check_budgets(expr_id, budget)?;
        Ok(out)
    }

    fn scale(
        &self,
        scalar: i128,
        scalar_prov: &BTreeSet<TermProvenance>,
        expr_id: HirId,
        prov: TermProvenance,
        budget: NormalizeBudget,
    ) -> Result<Self, NormalizeDecline> {
        if scalar == 0 {
            return Ok(Self::zero());
        }
        let mut out = Self::zero();
        out.expanded_squares = self.expanded_squares;
        if self.constant != 0 {
            out.constant = self
                .constant
                .checked_mul(scalar)
                .ok_or(NormalizeDecline::CoefficientOverflow(expr_id))?;
            out.constant_prov.extend(self.constant_prov.iter().copied());
            out.constant_prov.extend(scalar_prov.iter().copied());
            out.constant_prov.insert(prov);
        }
        scale_coeff_map(
            &self.linear,
            &self.linear_prov,
            scalar,
            scalar_prov,
            expr_id,
            prov,
            &mut out.linear,
            &mut out.linear_prov,
        )?;
        scale_coeff_map(
            &self.square,
            &self.square_prov,
            scalar,
            scalar_prov,
            expr_id,
            prov,
            &mut out.square,
            &mut out.square_prov,
        )?;
        scale_coeff_map(
            &self.pair,
            &self.pair_prov,
            scalar,
            scalar_prov,
            expr_id,
            prov,
            &mut out.pair,
            &mut out.pair_prov,
        )?;
        out.check_budgets(expr_id, budget)?;
        Ok(out)
    }

    fn mul(
        &self,
        other: &Self,
        same_local: bool,
        expr_id: HirId,
        prov: TermProvenance,
        budget: NormalizeBudget,
    ) -> Result<Self, NormalizeDecline> {
        let lhs_deg = self.degree();
        let rhs_deg = other.degree();
        if lhs_deg + rhs_deg > 2 {
            return Err(NormalizeDecline::DegreeExceeded { expr_id, lhs_degree: lhs_deg, rhs_degree: rhs_deg });
        }

        // Pre-multiplication term budget check BEFORE allocating or expanding products.
        let worst_case_terms = self.term_count().saturating_mul(other.term_count());
        if worst_case_terms > budget.max_terms {
            return Err(NormalizeDecline::BudgetExceeded { expr_id, kind: NormalizeBudgetKind::Terms });
        }

        if lhs_deg == 0 {
            return other.scale(self.constant, &self.constant_prov, expr_id, prov, budget);
        }
        if rhs_deg == 0 {
            return self.scale(other.constant, &other.constant_prov, expr_id, prov, budget);
        }

        // Both operands have degree 1.
        if (same_local && lhs_deg == 1) || self.is_same_affine(other) {
            return self.expand_square(other, expr_id, prov, budget);
        }

        let mut out = Self::zero();
        let const_prod = self
            .constant
            .checked_mul(other.constant)
            .ok_or(NormalizeDecline::CoefficientOverflow(expr_id))?;
        if const_prod != 0 {
            out.constant = const_prod;
            out.constant_prov.extend(self.constant_prov.iter().copied());
            out.constant_prov
                .extend(other.constant_prov.iter().copied());
            out.constant_prov.insert(prov);
        }

        if self.constant != 0 {
            for (&axis, &r_coeff) in &other.linear {
                let prod = self
                    .constant
                    .checked_mul(r_coeff)
                    .ok_or(NormalizeDecline::CoefficientOverflow(expr_id))?;
                let mut term_prov = self.constant_prov.clone();
                if let Some(rp) = other.linear_prov.get(&axis) {
                    term_prov.extend(rp.iter().copied());
                }
                term_prov.insert(prov);
                add_to_map(&mut out.linear, &mut out.linear_prov, axis, prod, &term_prov, expr_id)?;
            }
        }
        if other.constant != 0 {
            for (&axis, &l_coeff) in &self.linear {
                let prod = other
                    .constant
                    .checked_mul(l_coeff)
                    .ok_or(NormalizeDecline::CoefficientOverflow(expr_id))?;
                let mut term_prov = other.constant_prov.clone();
                if let Some(lp) = self.linear_prov.get(&axis) {
                    term_prov.extend(lp.iter().copied());
                }
                term_prov.insert(prov);
                add_to_map(&mut out.linear, &mut out.linear_prov, axis, prod, &term_prov, expr_id)?;
            }
        }

        for (&i, &l_coeff) in &self.linear {
            for (&j, &r_coeff) in &other.linear {
                let prod = l_coeff
                    .checked_mul(r_coeff)
                    .ok_or(NormalizeDecline::CoefficientOverflow(expr_id))?;
                let mut term_prov = BTreeSet::from([prov]);
                if let Some(lp) = self.linear_prov.get(&i) {
                    term_prov.extend(lp.iter().copied());
                }
                if let Some(rp) = other.linear_prov.get(&j) {
                    term_prov.extend(rp.iter().copied());
                }
                if i == j {
                    add_to_map(&mut out.square, &mut out.square_prov, i, prod, &term_prov, expr_id)?;
                } else {
                    let key = if i < j { (i, j) } else { (j, i) };
                    add_to_map(&mut out.pair, &mut out.pair_prov, key, prod, &term_prov, expr_id)?;
                }
            }
        }

        out.check_budgets(expr_id, budget)?;
        Ok(out)
    }

    fn expand_square(
        &self,
        other: &Self,
        expr_id: HirId,
        prov: TermProvenance,
        budget: NormalizeBudget,
    ) -> Result<Self, NormalizeDecline> {
        let mut out = Self::zero();
        out.expanded_squares = self.expanded_squares.saturating_add(1);

        if self.constant != 0 {
            let c_sq = self
                .constant
                .checked_mul(self.constant)
                .ok_or(NormalizeDecline::CoefficientOverflow(expr_id))?;
            out.constant = c_sq;
            out.constant_prov.extend(self.constant_prov.iter().copied());
            out.constant_prov
                .extend(other.constant_prov.iter().copied());
            out.constant_prov.insert(prov);
        }

        let axes: Vec<(usize, i128)> = self
            .linear
            .iter()
            .map(|(&axis, &coeff)| (axis, coeff))
            .collect();
        for &(axis, coeff) in &axes {
            let sq = coeff
                .checked_mul(coeff)
                .ok_or(NormalizeDecline::CoefficientOverflow(expr_id))?;
            let mut sq_prov = BTreeSet::from([prov]);
            if let Some(lp) = self.linear_prov.get(&axis) {
                sq_prov.extend(lp.iter().copied());
            }
            if let Some(rp) = other.linear_prov.get(&axis) {
                sq_prov.extend(rp.iter().copied());
            }
            out.square.insert(axis, sq);
            out.square_prov.insert(axis, sq_prov);

            if self.constant != 0 {
                let lin = 2i128
                    .checked_mul(self.constant)
                    .and_then(|two_c| two_c.checked_mul(coeff))
                    .ok_or(NormalizeDecline::CoefficientOverflow(expr_id))?;
                if lin != 0 {
                    let mut lin_prov = BTreeSet::from([prov]);
                    lin_prov.extend(self.constant_prov.iter().copied());
                    lin_prov.extend(other.constant_prov.iter().copied());
                    if let Some(lp) = self.linear_prov.get(&axis) {
                        lin_prov.extend(lp.iter().copied());
                    }
                    if let Some(rp) = other.linear_prov.get(&axis) {
                        lin_prov.extend(rp.iter().copied());
                    }
                    out.linear.insert(axis, lin);
                    out.linear_prov.insert(axis, lin_prov);
                }
            }
        }

        for idx_i in 0..axes.len() {
            let (i, l_i) = axes[idx_i];
            for &(j, l_j) in axes.iter().skip(idx_i + 1) {
                let pair_coeff = 2i128
                    .checked_mul(l_i)
                    .and_then(|two_li| two_li.checked_mul(l_j))
                    .ok_or(NormalizeDecline::CoefficientOverflow(expr_id))?;
                if pair_coeff != 0 {
                    let mut pair_prov = BTreeSet::from([prov]);
                    if let Some(lp) = self.linear_prov.get(&i) {
                        pair_prov.extend(lp.iter().copied());
                    }
                    if let Some(lp) = self.linear_prov.get(&j) {
                        pair_prov.extend(lp.iter().copied());
                    }
                    if let Some(rp) = other.linear_prov.get(&i) {
                        pair_prov.extend(rp.iter().copied());
                    }
                    if let Some(rp) = other.linear_prov.get(&j) {
                        pair_prov.extend(rp.iter().copied());
                    }
                    out.pair.insert((i, j), pair_coeff);
                    out.pair_prov.insert((i, j), pair_prov);
                }
            }
        }

        out.check_budgets(expr_id, budget)?;
        Ok(out)
    }

    fn into_normalized(self, candidate: &SpaceExtremumCandidate) -> Result<NormalizedQuadratic, NormalizeDecline> {
        let mut unary = BTreeMap::new();
        let all_unary_axes: BTreeSet<usize> = self
            .linear
            .keys()
            .chain(self.square.keys())
            .copied()
            .collect();
        for axis_index in all_unary_axes {
            let linear_coeff = self.linear.get(&axis_index).copied().unwrap_or(0);
            let square_coeff = self.square.get(&axis_index).copied().unwrap_or(0);
            if linear_coeff == 0 && square_coeff == 0 {
                continue;
            }
            let Some(axis) = candidate.axes.get(axis_index) else {
                return Err(NormalizeDecline::UnresolvedSpaceDomain);
            };
            let mut prov = BTreeSet::new();
            if let Some(lp) = self.linear_prov.get(&axis_index) {
                prov.extend(lp.iter().copied());
            }
            if let Some(sp) = self.square_prov.get(&axis_index) {
                prov.extend(sp.iter().copied());
            }
            unary.insert(
                axis_index,
                UnaryQuadraticTerm {
                    axis_index,
                    axis_def_id: axis.def_id,
                    linear_coeff,
                    square_coeff,
                    provenance: prov.into_iter().collect(),
                },
            );
        }

        let mut pairs = BTreeMap::new();
        for ((left_axis, right_axis), coeff) in self.pair {
            if coeff == 0 {
                continue;
            }
            let (left_axis, right_axis) = if left_axis < right_axis {
                (left_axis, right_axis)
            } else if right_axis < left_axis {
                (right_axis, left_axis)
            } else {
                return Err(NormalizeDecline::UnresolvedSpaceDomain);
            };
            let Some(left) = candidate.axes.get(left_axis) else {
                return Err(NormalizeDecline::UnresolvedSpaceDomain);
            };
            let Some(right) = candidate.axes.get(right_axis) else {
                return Err(NormalizeDecline::UnresolvedSpaceDomain);
            };
            let provenance = self
                .pair_prov
                .get(&(left_axis, right_axis))
                .map(|p| p.iter().copied().collect())
                .unwrap_or_default();
            pairs.insert(
                (left_axis, right_axis),
                PairQuadraticTerm {
                    left_axis,
                    right_axis,
                    left_axis_def_id: left.def_id,
                    right_axis_def_id: right.def_id,
                    coeff,
                    provenance,
                },
            );
        }

        Ok(NormalizedQuadratic {
            status: NormalizationStatus::Provisional,
            constant: self.constant,
            constant_provenance: self.constant_prov.into_iter().collect(),
            unary,
            pairs,
            expanded_squares: self.expanded_squares,
        })
    }
}

fn add_to_map<K: Ord + Copy>(
    coeffs: &mut BTreeMap<K, i128>,
    provs: &mut BTreeMap<K, BTreeSet<TermProvenance>>,
    key: K,
    delta: i128,
    delta_prov: &BTreeSet<TermProvenance>,
    expr_id: HirId,
) -> Result<(), NormalizeDecline> {
    if delta == 0 {
        return Ok(());
    }
    let existing = coeffs.get(&key).copied().unwrap_or(0);
    let updated = existing
        .checked_add(delta)
        .ok_or(NormalizeDecline::CoefficientOverflow(expr_id))?;
    if updated == 0 {
        coeffs.remove(&key);
        provs.remove(&key);
    } else {
        coeffs.insert(key, updated);
        let entry = provs.entry(key).or_default();
        entry.extend(delta_prov.iter().copied());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn combine_coeff_maps<K: Ord + Copy>(
    lhs: &BTreeMap<K, i128>,
    lhs_prov: &BTreeMap<K, BTreeSet<TermProvenance>>,
    rhs: &BTreeMap<K, i128>,
    rhs_prov: &BTreeMap<K, BTreeSet<TermProvenance>>,
    subtract: bool,
    expr_id: HirId,
    prov: TermProvenance,
    out: &mut BTreeMap<K, i128>,
    out_prov: &mut BTreeMap<K, BTreeSet<TermProvenance>>,
) -> Result<(), NormalizeDecline> {
    let keys: BTreeSet<K> = lhs.keys().chain(rhs.keys()).copied().collect();
    for key in keys {
        let l = lhs.get(&key).copied().unwrap_or(0);
        let r = rhs.get(&key).copied().unwrap_or(0);
        let r_signed = if subtract {
            r.checked_neg()
                .ok_or(NormalizeDecline::CoefficientOverflow(expr_id))?
        } else {
            r
        };
        let sum = l
            .checked_add(r_signed)
            .ok_or(NormalizeDecline::CoefficientOverflow(expr_id))?;
        if sum != 0 {
            out.insert(key, sum);
            let mut merged = BTreeSet::from([prov]);
            if let Some(lp) = lhs_prov.get(&key) {
                merged.extend(lp.iter().copied());
            }
            if let Some(rp) = rhs_prov.get(&key) {
                merged.extend(rp.iter().copied());
            }
            out_prov.insert(key, merged);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn scale_coeff_map<K: Ord + Copy>(
    src: &BTreeMap<K, i128>,
    src_prov: &BTreeMap<K, BTreeSet<TermProvenance>>,
    scalar: i128,
    scalar_prov: &BTreeSet<TermProvenance>,
    expr_id: HirId,
    prov: TermProvenance,
    out: &mut BTreeMap<K, i128>,
    out_prov: &mut BTreeMap<K, BTreeSet<TermProvenance>>,
) -> Result<(), NormalizeDecline> {
    for (&key, &coeff) in src {
        let scaled = coeff
            .checked_mul(scalar)
            .ok_or(NormalizeDecline::CoefficientOverflow(expr_id))?;
        if scaled != 0 {
            out.insert(key, scaled);
            let mut merged = BTreeSet::from([prov]);
            merged.extend(scalar_prov.iter().copied());
            if let Some(sp) = src_prov.get(&key) {
                merged.extend(sp.iter().copied());
            }
            out_prov.insert(key, merged);
        }
    }
    Ok(())
}

#[derive(Clone)]
enum ScopeBinding {
    Point,
    Axis(usize),
    Poly(ExactPoly),
}

struct ScopeStack {
    frames: Vec<FxHashMap<DefId, ScopeBinding>>,
}

impl ScopeStack {
    fn new(root: FxHashMap<DefId, ScopeBinding>) -> Self {
        Self { frames: vec![root] }
    }

    fn push(&mut self) {
        self.frames.push(FxHashMap::default());
    }

    fn pop(&mut self) {
        self.frames.pop();
    }

    fn bind(&mut self, def_id: DefId, binding: ScopeBinding) {
        if let Some(top) = self.frames.last_mut() {
            top.insert(def_id, binding);
        }
    }

    fn lookup(&self, def_id: DefId) -> Option<&ScopeBinding> {
        self.frames
            .iter()
            .rev()
            .find_map(|frame| frame.get(&def_id))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExactIntBounds {
    Bounded { lo: i128, hi: i128 },
    Unbounded,
}

fn classify_plain_exact_int(types: &TypeTable, ty: TypeId) -> Result<ExactIntBounds, NormalizeDeclineKind> {
    let (_, peeled) = types.peel_access_marker(ty);
    match types.get(peeled) {
        Type::Primitive(Primitive::Int | Primitive::Signed) => {
            Ok(ExactIntBounds::Bounded { lo: i128::from(i64::MIN), hi: i128::from(i64::MAX) })
        }
        Type::Primitive(Primitive::Unsigned) => Ok(ExactIntBounds::Bounded { lo: 0, hi: i128::from(u64::MAX) }),
        Type::Primitive(Primitive::Float)
        | Type::PolicyFloat(..)
        | Type::RangedFloat { .. }
        | Type::SymbolicFloat { .. } => Err(NormalizeDeclineKind::Float),
        Type::SizedNumeric(_, width) if width.is_float() => Err(NormalizeDeclineKind::Float),
        Type::SizedNumeric(_, NumericWidth::Inf) => Ok(ExactIntBounds::Unbounded),
        Type::SizedNumeric(_, width) if width.is_signed_int() || width.is_unsigned_int() => {
            match width.integer_range() {
                Some((lo, hi)) => Ok(ExactIntBounds::Bounded { lo, hi }),
                None => Err(NormalizeDeclineKind::UnsafeBoundary),
            }
        }
        Type::ModularWord(_) | Type::SaturatingWord(_) | Type::RangedInt { .. } | Type::WitnessRangedInt { .. } => {
            Err(NormalizeDeclineKind::UnsafeBoundary)
        }
        Type::Point(_) => Err(NormalizeDeclineKind::Point),
        _ => Err(NormalizeDeclineKind::Unsupported),
    }
}

enum NormalizeDeclineKind {
    Float,
    UnsafeBoundary,
    Point,
    Unsupported,
}

fn check_type_admitted(
    types: &TypeTable,
    ty: TypeId,
    expr_id: HirId,
    allow_point: bool,
) -> Result<(), NormalizeDecline> {
    match classify_plain_exact_int(types, ty) {
        Ok(_) => Ok(()),
        Err(NormalizeDeclineKind::Float) => Err(NormalizeDecline::FloatingPointNotAdmitted(expr_id)),
        Err(NormalizeDeclineKind::UnsafeBoundary) => Err(NormalizeDecline::UnsafeConversionBoundary(expr_id)),
        Err(NormalizeDeclineKind::Point) if allow_point => Ok(()),
        Err(NormalizeDeclineKind::Point | NormalizeDeclineKind::Unsupported) => {
            Err(NormalizeDecline::UnsupportedOperation(expr_id))
        }
    }
}

fn is_lossless_exact_int_conversion(
    types: &TypeTable,
    src_ty: TypeId,
    dst_ty: TypeId,
) -> Result<(), NormalizeDeclineKind> {
    let (_, peeled_src) = types.peel_access_marker(src_ty);
    let (_, peeled_dst) = types.peel_access_marker(dst_ty);
    let src_bounds = classify_plain_exact_int(types, peeled_src)?;
    let dst_bounds = classify_plain_exact_int(types, peeled_dst)?;
    if peeled_src == peeled_dst {
        return Ok(());
    }
    match (src_bounds, dst_bounds) {
        (_, ExactIntBounds::Unbounded) => Ok(()),
        (ExactIntBounds::Bounded { lo: s_lo, hi: s_hi }, ExactIntBounds::Bounded { lo: d_lo, hi: d_hi })
            if s_lo >= d_lo && s_hi <= d_hi =>
        {
            Ok(())
        }
        _ => Err(NormalizeDeclineKind::UnsafeBoundary),
    }
}

fn validate_pure_single_return_helper<'a>(
    function: &'a HirFunction,
    args: &[HirCallArg],
    call_expr_id: HirId,
) -> Result<&'a HirBlock, NormalizeDecline> {
    let Some(body) = function.body.as_ref() else {
        return Err(NormalizeDecline::UnsupportedOperation(call_expr_id));
    };
    if function.is_async
        || function.is_generator
        || function.is_kernel
        || function.is_capturing
        || function.err_ty.is_some()
        || !function.type_params.is_empty()
        || function.cli_args.is_some()
        || function.field_walk_template
        || function.field_walk_instance
        || function.params.len() != args.len()
        || function
            .params
            .iter()
            .any(|p| matches!(p.mode, HirParamMode::Mut | HirParamMode::From))
        || args
            .iter()
            .any(|a| a.spread || a.name.is_some() || matches!(a.marker, Some(HirArgMarker::Mut | HirArgMarker::Own)))
        || body_has_effects(body, None)
    {
        return Err(NormalizeDecline::UnsupportedOperation(call_expr_id));
    }
    Ok(body)
}

struct Normalizer<'a> {
    candidate: &'a SpaceExtremumCandidate,
    spec: &'a SpaceDomainSpec,
    types: &'a TypeTable,
    frozen: &'a FrozenDeclarationMaps<'a>,
    budget: NormalizeBudget,
    nodes_visited: usize,
    active_callees: Vec<DefId>,
}

impl<'a> Normalizer<'a> {
    fn new(
        candidate: &'a SpaceExtremumCandidate,
        spec: &'a SpaceDomainSpec,
        types: &'a TypeTable,
        frozen: &'a FrozenDeclarationMaps<'a>,
        budget: NormalizeBudget,
    ) -> Self {
        Self { candidate, spec, types, frozen, budget, nodes_visited: 0, active_callees: Vec::new() }
    }

    fn count_node(&mut self, expr_id: HirId, expr_depth: usize) -> Result<(), NormalizeDecline> {
        self.nodes_visited += 1;
        if self.nodes_visited > self.budget.max_nodes {
            return Err(NormalizeDecline::BudgetExceeded { expr_id, kind: NormalizeBudgetKind::Nodes });
        }
        if expr_depth > self.budget.max_expr_depth {
            return Err(NormalizeDecline::BudgetExceeded { expr_id, kind: NormalizeBudgetKind::ExprDepth });
        }
        Ok(())
    }

    fn eval_body(
        &mut self,
        body: &HirBlock,
        scope: &mut ScopeStack,
        helper_callee: Option<DefId>,
        call_depth: usize,
    ) -> Result<ExactPoly, NormalizeDecline> {
        let mut return_poly: Option<ExactPoly> = None;
        let tail = self.eval_block_inner(body, scope, helper_callee, call_depth, 0, &mut return_poly, true)?;
        match (return_poly, tail) {
            (Some(_), Some(_)) => Err(NormalizeDecline::UnsupportedOperation(
                body.expr.as_ref().map_or(HirId(0), |e| e.id),
            )),
            (Some(poly), None) | (None, Some(poly)) => Ok(poly),
            (None, None) => Err(NormalizeDecline::MissingReturnTerm),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_block_inner(
        &mut self,
        block: &HirBlock,
        scope: &mut ScopeStack,
        helper_callee: Option<DefId>,
        call_depth: usize,
        expr_depth: usize,
        return_poly: &mut Option<ExactPoly>,
        allow_return: bool,
    ) -> Result<Option<ExactPoly>, NormalizeDecline> {
        scope.push();
        let res = (|| {
            for stmt in &block.statements {
                if return_poly.is_some() {
                    return Err(NormalizeDecline::UnsupportedOperation(stmt_err_id(stmt)));
                }
                self.eval_stmt(stmt, scope, helper_callee, call_depth, expr_depth, return_poly, allow_return)?;
            }
            match &block.expr {
                Some(tail) => {
                    if return_poly.is_some() {
                        return Err(NormalizeDecline::UnsupportedOperation(tail.id));
                    }
                    Ok(Some(self.eval_expr(tail, scope, helper_callee, call_depth, expr_depth)?))
                }
                None => Ok(None),
            }
        })();
        scope.pop();
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_stmt(
        &mut self,
        stmt: &HirStatement,
        scope: &mut ScopeStack,
        helper_callee: Option<DefId>,
        call_depth: usize,
        expr_depth: usize,
        return_poly: &mut Option<ExactPoly>,
        allow_return: bool,
    ) -> Result<(), NormalizeDecline> {
        match &stmt.kind {
            HirStatementKind::Local(local) => {
                let err_id = local.init.as_ref().map_or(stmt.id, |e| e.id);
                if local.mutable || local.is_await || local.await_store.is_some() {
                    return Err(NormalizeDecline::UnsupportedOperation(err_id));
                }
                if let Some(ty) = local.ty {
                    check_type_admitted(self.types, ty, err_id, false)?;
                }
                let Some(init) = local.init.as_ref() else {
                    return Err(NormalizeDecline::UnsupportedOperation(stmt.id));
                };
                let poly = self.eval_expr(init, scope, helper_callee, call_depth, expr_depth)?;
                scope.bind(local.def_id, ScopeBinding::Poly(poly));
                Ok(())
            }
            HirStatementKind::Expr(expr) => self
                .eval_expr(expr, scope, helper_callee, call_depth, expr_depth)
                .map(|_| ()),
            HirStatementKind::Return(Some(expr)) => {
                if !allow_return || return_poly.is_some() {
                    return Err(NormalizeDecline::UnsupportedOperation(expr.id));
                }
                let poly = self.eval_expr(expr, scope, helper_callee, call_depth, expr_depth)?;
                *return_poly = Some(poly);
                Ok(())
            }
            HirStatementKind::Return(None) => Err(NormalizeDecline::MissingReturnTerm),
            HirStatementKind::Pass => Ok(()),
            HirStatementKind::IncDec(inc) => Err(NormalizeDecline::UnsupportedOperation(inc.target.id)),
            HirStatementKind::ReturnThread(expr_opt) => Err(NormalizeDecline::UnsupportedOperation(
                expr_opt.as_ref().map_or(stmt.id, |e| e.id),
            )),
            HirStatementKind::ReduceNext(expr) => Err(NormalizeDecline::UnsupportedOperation(expr.id)),
            HirStatementKind::Break(_)
            | HirStatementKind::Continue(_)
            | HirStatementKind::ReduceStop
            | HirStatementKind::UnsupportedReduceStop
            | HirStatementKind::Guard(_) => Err(NormalizeDecline::UnsupportedOperation(stmt.id)),
        }
    }

    fn eval_expr(
        &mut self,
        expr: &HirExpression,
        scope: &mut ScopeStack,
        helper_callee: Option<DefId>,
        call_depth: usize,
        expr_depth: usize,
    ) -> Result<ExactPoly, NormalizeDecline> {
        let next_depth = expr_depth + 1;
        self.count_node(expr.id, next_depth)?;

        if let Some(ty) = expr.ty {
            let allow_point = matches!(expr.kind, HirExpressionKind::Path(_));
            check_type_admitted(self.types, ty, expr.id, allow_point)?;
        }

        let prov = TermProvenance { expr_id: expr.id, helper_callee };

        match &expr.kind {
            HirExpressionKind::Literal(lit) => match lit {
                HirLiteral::Int(v) | HirLiteral::IntText { value: v, .. } => {
                    let poly = ExactPoly::constant(i128::from(*v), prov);
                    poly.check_budgets(expr.id, self.budget)?;
                    Ok(poly)
                }
                HirLiteral::BigInt(digits) => {
                    let val = digits
                        .parse::<i128>()
                        .map_err(|_| NormalizeDecline::CoefficientOverflow(expr.id))?;
                    let poly = ExactPoly::constant(val, prov);
                    poly.check_budgets(expr.id, self.budget)?;
                    Ok(poly)
                }
                HirLiteral::Float(_) | HirLiteral::FloatText { .. } | HirLiteral::Infinity | HirLiteral::NaN => {
                    Err(NormalizeDecline::FloatingPointNotAdmitted(expr.id))
                }
                _ => Err(NormalizeDecline::UnsupportedOperation(expr.id)),
            },

            HirExpressionKind::Path(def_id) => match scope.lookup(*def_id) {
                Some(ScopeBinding::Poly(poly)) => Ok(poly.clone()),
                Some(ScopeBinding::Axis(axis_index)) => {
                    let axis_idx = *axis_index;
                    let Some(axis) = self.candidate.axes.get(axis_idx) else {
                        return Err(NormalizeDecline::UnresolvedSpaceDomain);
                    };
                    check_type_admitted(self.types, axis.ty, expr.id, false)?;
                    let poly = ExactPoly::axis(axis_idx, prov);
                    poly.check_budgets(expr.id, self.budget)?;
                    Ok(poly)
                }
                Some(ScopeBinding::Point) => Err(NormalizeDecline::UnsupportedOperation(expr.id)),
                None => {
                    let Some(konst) = self.frozen.consts.top_level_consts.get(def_id) else {
                        return Err(NormalizeDecline::UnsupportedOperation(expr.id));
                    };
                    if konst.mutable || konst.is_await {
                        return Err(NormalizeDecline::UnsupportedOperation(expr.id));
                    }
                    if let Some(ty) = konst.ty {
                        check_type_admitted(self.types, ty, expr.id, false)?;
                    }
                    let mut const_scope = ScopeStack::new(FxHashMap::default());
                    let poly = self.eval_expr(&konst.value, &mut const_scope, helper_callee, call_depth, next_depth)?;
                    if poly.degree() != 0 {
                        return Err(NormalizeDecline::UnsupportedOperation(expr.id));
                    }
                    Ok(poly)
                }
            },

            HirExpressionKind::Field(object, name) => {
                let HirExpressionKind::Path(obj_id) = object.kind else {
                    return Err(NormalizeDecline::UnsupportedOperation(expr.id));
                };
                if !matches!(scope.lookup(obj_id), Some(ScopeBinding::Point)) {
                    return Err(NormalizeDecline::UnsupportedOperation(expr.id));
                }
                let Some(axis_def) = self
                    .spec
                    .axes
                    .iter()
                    .find(|axis| axis.name == *name)
                    .map(|axis| axis.def_id)
                else {
                    return Err(NormalizeDecline::UnsupportedOperation(expr.id));
                };
                let Some(axis_index) = self
                    .candidate
                    .axes
                    .iter()
                    .position(|axis| axis.def_id == axis_def)
                else {
                    return Err(NormalizeDecline::UnresolvedSpaceDomain);
                };
                check_type_admitted(self.types, self.candidate.axes[axis_index].ty, expr.id, false)?;
                let poly = ExactPoly::axis(axis_index, prov);
                poly.check_budgets(expr.id, self.budget)?;
                Ok(poly)
            }

            HirExpressionKind::Unary(op, inner) => match op {
                HirUnOp::Neg => {
                    let poly = self.eval_expr(inner, scope, helper_callee, call_depth, next_depth)?;
                    poly.neg(expr.id, prov)
                }
                HirUnOp::Not | HirUnOp::BitNot => Err(NormalizeDecline::UnsupportedOperation(expr.id)),
            },

            HirExpressionKind::Binary(op, lhs, rhs) => match op {
                HirBinOp::Add | HirBinOp::Sub => {
                    let l_poly = self.eval_expr(lhs, scope, helper_callee, call_depth, next_depth)?;
                    let r_poly = self.eval_expr(rhs, scope, helper_callee, call_depth, next_depth)?;
                    l_poly.add_or_sub(&r_poly, matches!(op, HirBinOp::Sub), expr.id, prov, self.budget)
                }
                HirBinOp::Mul => {
                    let l_poly = self.eval_expr(lhs, scope, helper_callee, call_depth, next_depth)?;
                    let r_poly = self.eval_expr(rhs, scope, helper_callee, call_depth, next_depth)?;
                    let same_local = matches!(
                        (&lhs.kind, &rhs.kind),
                        (HirExpressionKind::Path(l_id), HirExpressionKind::Path(r_id)) if l_id == r_id
                    );
                    l_poly.mul(&r_poly, same_local, expr.id, prov, self.budget)
                }
                _ => Err(NormalizeDecline::UnsupportedOperation(expr.id)),
            },

            HirExpressionKind::Widen { operand, to, .. } => {
                check_type_admitted(self.types, *to, expr.id, false)?;
                self.eval_expr(operand, scope, helper_callee, call_depth, next_depth)
            }

            HirExpressionKind::Conversion { source, target, recovery, route, .. } => {
                if route.is_some() || recovery.is_some() {
                    return Err(NormalizeDecline::UnsafeConversionBoundary(expr.id));
                }
                let src_poly = self.eval_expr(source, scope, helper_callee, call_depth, next_depth)?;
                let HirConversionTarget::Type(dst_ty) = target;
                let Some(src_ty) = source.ty else {
                    return Err(NormalizeDecline::UnsafeConversionBoundary(expr.id));
                };
                match is_lossless_exact_int_conversion(self.types, src_ty, *dst_ty) {
                    Ok(()) => Ok(src_poly),
                    Err(NormalizeDeclineKind::Float) => Err(NormalizeDecline::FloatingPointNotAdmitted(expr.id)),
                    Err(_) => Err(NormalizeDecline::UnsafeConversionBoundary(expr.id)),
                }
            }

            HirExpressionKind::Ascribe { source, target, entries: None } => {
                let src_poly = self.eval_expr(source, scope, helper_callee, call_depth, next_depth)?;
                let Some(src_ty) = source.ty else {
                    return Err(NormalizeDecline::UnsafeConversionBoundary(expr.id));
                };
                match is_lossless_exact_int_conversion(self.types, src_ty, *target) {
                    Ok(()) => Ok(src_poly),
                    Err(NormalizeDeclineKind::Float) => Err(NormalizeDecline::FloatingPointNotAdmitted(expr.id)),
                    Err(_) => Err(NormalizeDecline::UnsafeConversionBoundary(expr.id)),
                }
            }

            HirExpressionKind::Marked { marker, expr: inner } => {
                if matches!(marker, HirArgMarker::Mut | HirArgMarker::Own) {
                    return Err(NormalizeDecline::UnsupportedOperation(expr.id));
                }
                self.eval_expr(inner, scope, helper_callee, call_depth, next_depth)
            }

            HirExpressionKind::Block(block) => {
                let mut ignored_return = None;
                let tail = self.eval_block_inner(
                    block,
                    scope,
                    helper_callee,
                    call_depth,
                    next_depth,
                    &mut ignored_return,
                    false,
                )?;
                tail.ok_or(NormalizeDecline::UnsupportedOperation(expr.id))
            }

            HirExpressionKind::MethodCall(receiver, name, generics, args, err_conv) => {
                self.eval_space_method(expr.id, receiver, *name, generics, args, *err_conv, scope, call_depth)
            }

            HirExpressionKind::Call(callee, generics, args, err_conv) => self.eval_call(
                expr.id,
                callee,
                generics,
                args,
                *err_conv,
                scope,
                helper_callee,
                call_depth,
                next_depth,
            ),

            _ => Err(NormalizeDecline::UnsupportedOperation(expr.id)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_space_method(
        &mut self,
        call_expr_id: HirId,
        receiver: &HirExpression,
        name: radix_lexer::Symbol,
        generics: &[TypeId],
        args: &[HirCallArg],
        err_conv: Option<DefId>,
        scope: &ScopeStack,
        call_depth: usize,
    ) -> Result<ExactPoly, NormalizeDecline> {
        if !generics.is_empty() || !args.is_empty() || err_conv.is_some() {
            return Err(NormalizeDecline::UnsupportedOperation(call_expr_id));
        }
        let HirExpressionKind::Path(recv_id) = receiver.kind else {
            return Err(NormalizeDecline::UnsupportedOperation(call_expr_id));
        };
        if !matches!(scope.lookup(recv_id), Some(ScopeBinding::Point)) {
            return Err(NormalizeDecline::UnsupportedOperation(call_expr_id));
        }
        let Some(method_spec) = self.spec.method(name) else {
            return Err(NormalizeDecline::UnsupportedOperation(call_expr_id));
        };
        let Some(space_method) = self.frozen.space_method(method_spec.def_id) else {
            return Err(NormalizeDecline::UnsupportedOperation(call_expr_id));
        };
        if self.active_callees.contains(&method_spec.def_id) {
            return Err(NormalizeDecline::UnsupportedOperation(call_expr_id));
        }
        let next_call_depth = call_depth + 1;
        if next_call_depth > self.budget.max_call_depth {
            return Err(NormalizeDecline::BudgetExceeded {
                expr_id: call_expr_id,
                kind: NormalizeBudgetKind::CallDepth,
            });
        }
        let mut method_root = FxHashMap::default();
        for axis in &self.candidate.axes {
            method_root.insert(axis.def_id, ScopeBinding::Axis(axis.axis_index));
        }
        let mut method_scope = ScopeStack::new(method_root);
        self.active_callees.push(method_spec.def_id);
        let result = self.eval_expr(
            &space_method.body,
            &mut method_scope,
            Some(method_spec.def_id),
            next_call_depth,
            0,
        );
        self.active_callees.pop();
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_call(
        &mut self,
        call_expr_id: HirId,
        callee_expr: &HirExpression,
        generics: &[TypeId],
        args: &[HirCallArg],
        err_conv: Option<DefId>,
        scope: &mut ScopeStack,
        helper_callee: Option<DefId>,
        call_depth: usize,
        expr_depth: usize,
    ) -> Result<ExactPoly, NormalizeDecline> {
        let HirExpressionKind::Path(callee_def) = callee_expr.kind else {
            return Err(NormalizeDecline::UnsupportedOperation(call_expr_id));
        };
        if !generics.is_empty() || scope.lookup(callee_def).is_some() || err_conv.is_some() {
            return Err(NormalizeDecline::UnsupportedOperation(call_expr_id));
        }
        let Some(function) = self.frozen.local_function(callee_def) else {
            return Err(NormalizeDecline::UnsupportedOperation(call_expr_id));
        };
        let fn_body = validate_pure_single_return_helper(function, args, call_expr_id)?;

        let mut arg_polys = Vec::with_capacity(args.len());
        for arg in args {
            arg_polys.push(self.eval_expr(&arg.expr, scope, helper_callee, call_depth, expr_depth)?);
        }

        if self.active_callees.contains(&callee_def) {
            return Err(NormalizeDecline::UnsupportedOperation(call_expr_id));
        }
        let next_call_depth = call_depth + 1;
        if next_call_depth > self.budget.max_call_depth {
            return Err(NormalizeDecline::BudgetExceeded {
                expr_id: call_expr_id,
                kind: NormalizeBudgetKind::CallDepth,
            });
        }

        let mut helper_root = FxHashMap::default();
        for (param, arg_poly) in function.params.iter().zip(arg_polys) {
            check_type_admitted(self.types, param.ty, call_expr_id, false)?;
            helper_root.insert(param.def_id, ScopeBinding::Poly(arg_poly));
        }
        let mut helper_scope = ScopeStack::new(helper_root);
        self.active_callees.push(callee_def);
        let result = self.eval_body(fn_body, &mut helper_scope, Some(callee_def), next_call_depth);
        self.active_callees.pop();
        result
    }
}

fn stmt_err_id(stmt: &HirStatement) -> HirId {
    match &stmt.kind {
        HirStatementKind::Expr(e) | HirStatementKind::Return(Some(e)) | HirStatementKind::ReduceNext(e) => e.id,
        HirStatementKind::Local(local) => local.init.as_ref().map_or(stmt.id, |e| e.id),
        HirStatementKind::IncDec(inc) => inc.target.id,
        HirStatementKind::ReturnThread(Some(e)) => e.id,
        _ => stmt.id,
    }
}

/// Normalize an exact integer quadratic reduction body into canonical constant, unary, and pair terms.
///
/// Strictly pure and read-only: declines without producing partial output.
///
/// # Errors
/// Returns [`NormalizeDecline`] if safety was declined, non-exact-integer or floating-point
/// arithmetic appears, degree exceeds 2, coefficients overflow `i128`, budgets are exceeded, or an
/// unsupported HIR operation or conversion boundary is encountered.
pub(crate) fn normalize_exact_quadratic(
    candidate: &SpaceExtremumCandidate,
    spec: &SpaceDomainSpec,
    safety: &SpaceSafetyReport,
    body: &HirBlock,
    types: &TypeTable,
    frozen: &FrozenDeclarationMaps<'_>,
    budget: NormalizeBudget,
) -> Result<NormalizedQuadratic, NormalizeDecline> {
    if !safety.can_reuse_under_mask() {
        let reason = match &safety.legality {
            ReuseLegality::Declined { reason, .. } => reason.clone(),
            _ => SafetyDeclineReason::UnsupportedExpression,
        };
        return Err(NormalizeDecline::SafetyNotAdmitted(reason));
    }

    match candidate.arithmetic_policy.term_policy {
        NumericArithmeticPolicy::Float { .. } => {
            return Err(NormalizeDecline::FloatingPointNotAdmitted(candidate.expr_id));
        }
        NumericArithmeticPolicy::ExactSignedInt {
            policy: Some(IntPolicy::Wrapping | IntPolicy::Saturating), ..
        }
        | NumericArithmeticPolicy::ExactUnsignedInt {
            policy: Some(IntPolicy::Wrapping | IntPolicy::Saturating), ..
        }
        | NumericArithmeticPolicy::ExactSignedInt { ranged: true, .. }
        | NumericArithmeticPolicy::ExactUnsignedInt { ranged: true, .. } => {
            return Err(NormalizeDecline::UnsafeConversionBoundary(candidate.expr_id));
        }
        NumericArithmeticPolicy::ExactSignedInt { .. }
        | NumericArithmeticPolicy::ExactUnsignedInt { .. }
        | NumericArithmeticPolicy::UnboundedInt => {}
        NumericArithmeticPolicy::ExactRational | NumericArithmeticPolicy::Other(_) => {
            return Err(NormalizeDecline::UnsupportedOperation(candidate.expr_id));
        }
    }
    check_type_admitted(types, candidate.term_ty, candidate.expr_id, false)?;

    let mut root = FxHashMap::default();
    root.insert(candidate.binders.point_binding, ScopeBinding::Point);
    for (axis_index, coord) in candidate.binders.coordinate_bindings.iter().enumerate() {
        if let Some(coord_def) = coord {
            if axis_index >= candidate.axes.len() {
                return Err(NormalizeDecline::UnresolvedSpaceDomain);
            }
            root.insert(*coord_def, ScopeBinding::Axis(axis_index));
        }
    }
    for binding in &candidate.binders.destructured_axes {
        if binding.axis_index >= candidate.axes.len() {
            return Err(NormalizeDecline::UnresolvedSpaceDomain);
        }
        root.insert(binding.local_def_id, ScopeBinding::Axis(binding.axis_index));
    }

    let mut scope = ScopeStack::new(root);
    let mut normalizer = Normalizer::new(candidate, spec, types, frozen, budget);
    let poly = normalizer.eval_body(body, &mut scope, None, 0)?;
    poly.check_budgets(candidate.expr_id, budget)?;
    poly.into_normalized(candidate)
}

impl FunctionBuilder<'_> {
    /// Read-only quadratic normalization entry point for an eligible whole-space extremum.
    ///
    /// Never mutates builder state or `self.errors`.
    ///
    /// # Errors
    /// Returns [`NormalizeDecline`] when normalization declines or the space domain/body is missing.
    #[allow(dead_code)] // Consumed by downstream optimization units and tests.
    pub(in crate::lower) fn normalize_space_extremum_quadratic(
        &self,
        candidate: &SpaceExtremumCandidate,
        reduction: ReductionExpr<'_>,
        safety: &SpaceSafetyReport,
        budget: NormalizeBudget,
    ) -> Result<NormalizedQuadratic, NormalizeDecline> {
        let Some(spec) = self.types.space_domain(candidate.space_def_id) else {
            return Err(NormalizeDecline::UnresolvedSpaceDomain);
        };
        let Some(body) = reduction.body else {
            return Err(NormalizeDecline::MissingReturnTerm);
        };
        normalize_exact_quadratic(candidate, spec, safety, body, self.types, self.context.frozen.as_ref(), budget)
    }
}
