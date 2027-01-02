//! Row-dependent exact quadratic factor extraction over read-only tensors.
//!
//! Recognizes finite checked row sums (`sum_r [w[r] *] residual²`) inside whole-space extremum
//! reduction bodies or statically resolved pure local helpers, separates factor dependencies by
//! read-only tensor reads without materializing dynamic tensor data, and provides an exact
//! checked `i128` compiler-side table evaluator.

use super::super::ReductionExpr;
use super::candidate::{NumericArithmeticPolicy, SpaceExtremumCandidate, body_has_effects};
use super::deps::DependencyDecline;
use super::normalize::{NormalizeBudget, NormalizeBudgetKind, TermProvenance};
use super::safety::{ReuseLegality, SafetyDeclineReason, SpaceSafetyReport};
use crate::lower::FunctionBuilder;
use crate::lower::context::FrozenDeclarationMaps;
use crate::lower::space::SpaceLoweringDescriptor;
use handroll::FxHashMap;
use radix_hir::{
    DefId, HirArgMarker, HirArrayElement, HirBinOp, HirBlock, HirCallArg, HirConversionTarget, HirExpression,
    HirExpressionKind, HirFunction, HirId, HirLiteral, HirParamMode, HirRangeKind, HirRangeStepFact, HirReductionOp,
    HirStatement, HirStatementKind, HirUnOp,
};
use radix_types::{
    AccessMarker, IntPolicy, NumericWidth, Primitive, SpaceAxisDomain, SpaceAxisValue, SpaceDomainSpec, Type, TypeId,
    TypeTable,
};
use std::collections::{BTreeMap, BTreeSet};

/// Static or dynamic finite row count specification for an inner `sum_r` loop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RowExtentSpec {
    Static(u64),
    Dynamic { source_expr_id: HirId },
}

/// How a tensor read indexes a single space axis slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowAxisIndexMode {
    CoordinatePosition,
    AxisValue,
}

/// Axis index slot metadata within a [`RowTensorRead`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RowAxisSlot {
    pub dim: usize,
    pub axis_index: usize,
    pub axis_def_id: DefId,
    pub mode: RowAxisIndexMode,
}

/// Read-only tensor index operation parameterized by the bound row variable and at most one axis.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RowTensorRead {
    pub expr_id: HirId,
    pub tensor_def_id: DefId,
    pub row_dim: usize,
    pub axis_slot: Option<RowAxisSlot>,
    pub rank: usize,
}

/// Source of an affine atom inside a row-dependent residual.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RowAtomSource {
    Constant,
    RowOnlyRead(RowTensorRead),
    AxisRead(RowTensorRead),
    AxisValue(usize, DefId),
}

/// Exact integer multiple of one affine source atom.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowAffineAtom {
    pub coeff: i128,
    pub source: RowAtomSource,
}

/// Optional axis-invariant integer row weight folded into each factor term once per row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RowWeightTerm {
    Constant(i128),
    RowRead(RowTensorRead),
}

/// Canonical decomposition of one weighted or unweighted squared affine residual over row `r`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowSquaredResidual {
    pub weight: Option<RowWeightTerm>,
    pub constant_atoms: Vec<RowAffineAtom>,
    pub axis_atoms: BTreeMap<usize, Vec<RowAffineAtom>>,
}

/// Recipe for accumulating the constant factor `sum_r w(r) * c(r)²` plus any outer scalar constant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConstantFactorRecipe {
    pub scalar_constant: i128,
    pub residual_indices: Vec<usize>,
    pub provenance: Vec<TermProvenance>,
}

/// Recipe for accumulating unary factor table `sum_r w(r) * (u_i(r, pos_i)² + 2 * c(r) * u_i(r, pos_i))`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnaryFactorRecipe {
    pub axis_index: usize,
    pub axis_def_id: DefId,
    pub residual_indices: Vec<usize>,
    pub provenance: Vec<TermProvenance>,
}

/// Recipe for accumulating pairwise factor matrix `sum_r w(r) * (2 * u_left(r, pos_l) * u_right(r, pos_r))`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PairFactorRecipe {
    pub left_axis: usize,
    pub right_axis: usize,
    pub left_axis_def_id: DefId,
    pub right_axis_def_id: DefId,
    pub residual_indices: Vec<usize>,
    pub provenance: Vec<TermProvenance>,
}

/// Symbolic row-factor plan extracted from an eligible space extremum reduction without embedding tensor data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowFactorPlan {
    pub row_var: DefId,
    pub row_extent: RowExtentSpec,
    pub captured_tensors: Vec<DefId>,
    pub residuals: Vec<RowSquaredResidual>,
    pub present_unary_axes: Vec<usize>,
    pub present_pairs: Vec<(usize, usize)>,
    pub constant_recipe: ConstantFactorRecipe,
    pub unary_recipes: BTreeMap<usize, UnaryFactorRecipe>,
    pub pair_recipes: BTreeMap<(usize, usize), PairFactorRecipe>,
    pub provenance: Vec<TermProvenance>,
}

/// Structured reason row-factor extraction declined cleanly without partial output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RowFactorDecline {
    SafetyNotAdmitted(SafetyDeclineReason),
    DependencyDeclined(DependencyDecline),
    UnsupportedReductionForm(HirId),
    MultiAxisReadNotAdmitted { expr_id: HirId, axes: Vec<usize> },
    MissingRowIndex(HirId),
    NonAxisInvariantWeight(HirId),
    DegreeExceeded(HirId),
    UnsafeConversionOrType(HirId),
    CoefficientOverflow(HirId),
    BudgetExceeded(NormalizeBudgetKind),
    UnsupportedOperation(HirId),
    MissingReturnTerm,
}

/// Row-major tensor input supplied to the compiler-side [`RowFactorPlan::evaluate_tables`] oracle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvalTensorInput {
    pub shape: Vec<usize>,
    pub data: Vec<i128>,
}

/// Factorized score tables evaluated freshly for one snapshot of dynamic tensor inputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvaluatedFactorTables {
    pub constant: i128,
    pub unary: BTreeMap<usize, Vec<i128>>,
    pub pairs: BTreeMap<(usize, usize), Vec<i128>>,
}

impl EvaluatedFactorTables {
    /// Reconstruct the exact score at `positions` across `extents` using checked `i128` arithmetic.
    #[allow(dead_code)] // Consumed by tests and downstream verification.
    #[must_use]
    pub fn evaluate_at_positions(&self, positions: &[usize], extents: &[usize]) -> Option<i128> {
        if positions.len() != extents.len() {
            return None;
        }
        for (&pos, &ext) in positions.iter().zip(extents.iter()) {
            if pos >= ext {
                return None;
            }
        }
        let mut total = self.constant;
        for (&axis_index, table) in &self.unary {
            let &pos = positions.get(axis_index)?;
            let &val = table.get(pos)?;
            total = total.checked_add(val)?;
        }
        for (&(left, right), table) in &self.pairs {
            if left >= right {
                return None;
            }
            let &pos_l = positions.get(left)?;
            let &pos_r = positions.get(right)?;
            let &ext_r = extents.get(right)?;
            let flat = pos_l.checked_mul(ext_r)?.checked_add(pos_r)?;
            let &val = table.get(flat)?;
            total = total.checked_add(val)?;
        }
        Some(total)
    }
}

/// Failure during compiler-side table evaluation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RowEvalError {
    MissingTensor(DefId),
    RankMismatch {
        tensor_def_id: DefId,
        expected: usize,
        actual: usize,
    },
    ShapeMismatch {
        tensor_def_id: DefId,
        dim: usize,
        min_len: usize,
        actual: usize,
    },
    DataLengthMismatch {
        tensor_def_id: DefId,
        expected: usize,
        actual: usize,
    },
    IndexOutOfBounds {
        tensor_def_id: DefId,
        indices: Vec<usize>,
        shape: Vec<usize>,
    },
    InvalidAxisIndex(usize),
    NonIntegerAxisValue {
        axis_index: usize,
        position: usize,
    },
    UnsupportedAtomInGroup,
    Overflow,
}

impl EvalTensorInput {
    fn validate_shape_and_len(&self, tensor_def_id: DefId, expected_rank: usize) -> Result<(), RowEvalError> {
        if self.shape.len() != expected_rank {
            return Err(RowEvalError::RankMismatch {
                tensor_def_id,
                expected: expected_rank,
                actual: self.shape.len(),
            });
        }
        let mut expected_len = 1usize;
        for &dim_len in &self.shape {
            expected_len = expected_len
                .checked_mul(dim_len)
                .ok_or(RowEvalError::Overflow)?;
        }
        if self.data.len() != expected_len {
            return Err(RowEvalError::DataLengthMismatch {
                tensor_def_id,
                expected: expected_len,
                actual: self.data.len(),
            });
        }
        Ok(())
    }

    fn read_1d(&self, tensor_def_id: DefId, idx: usize) -> Result<i128, RowEvalError> {
        let Some(&dim0) = self.shape.first() else {
            return Err(RowEvalError::RankMismatch { tensor_def_id, expected: 1, actual: 0 });
        };
        if idx >= dim0 {
            return Err(RowEvalError::IndexOutOfBounds {
                tensor_def_id,
                indices: vec![idx],
                shape: self.shape.clone(),
            });
        }
        self.data
            .get(idx)
            .copied()
            .ok_or(RowEvalError::IndexOutOfBounds { tensor_def_id, indices: vec![idx], shape: self.shape.clone() })
    }

    fn read_2d(&self, tensor_def_id: DefId, idx0: usize, idx1: usize) -> Result<i128, RowEvalError> {
        if self.shape.len() != 2 {
            return Err(RowEvalError::RankMismatch { tensor_def_id, expected: 2, actual: self.shape.len() });
        }
        let dim0 = self.shape[0];
        let dim1 = self.shape[1];
        if idx0 >= dim0 || idx1 >= dim1 {
            return Err(RowEvalError::IndexOutOfBounds {
                tensor_def_id,
                indices: vec![idx0, idx1],
                shape: self.shape.clone(),
            });
        }
        let flat = idx0
            .checked_mul(dim1)
            .and_then(|base| base.checked_add(idx1))
            .ok_or(RowEvalError::Overflow)?;
        self.data
            .get(flat)
            .copied()
            .ok_or(RowEvalError::IndexOutOfBounds {
                tensor_def_id,
                indices: vec![idx0, idx1],
                shape: self.shape.clone(),
            })
    }
}

fn axis_value_at_position(
    descriptor: &SpaceLoweringDescriptor,
    axis_index: usize,
    position: usize,
) -> Result<i128, RowEvalError> {
    let Some(axis_spec) = descriptor.spec.axes.get(axis_index) else {
        return Err(RowEvalError::InvalidAxisIndex(axis_index));
    };
    match &axis_spec.domain {
        SpaceAxisDomain::Values(values) => match values.get(position) {
            Some(SpaceAxisValue::Int(v)) => Ok(*v),
            _ => Err(RowEvalError::NonIntegerAxisValue { axis_index, position }),
        },
        SpaceAxisDomain::IntRange { start: SpaceAxisValue::Int(lo), step, .. } => {
            let pos_i128 = i128::try_from(position).map_err(|_| RowEvalError::Overflow)?;
            let step_i128 = i128::from(*step);
            lo.checked_add(
                pos_i128
                    .checked_mul(step_i128)
                    .ok_or(RowEvalError::Overflow)?,
            )
            .ok_or(RowEvalError::Overflow)
        }
        _ => Err(RowEvalError::NonIntegerAxisValue { axis_index, position }),
    }
}

fn eval_read_2d(
    read: &RowTensorRead,
    descriptor: &SpaceLoweringDescriptor,
    tensors: &FxHashMap<DefId, EvalTensorInput>,
    row: usize,
    pos: usize,
) -> Result<i128, RowEvalError> {
    let Some(slot) = read.axis_slot else {
        return Err(RowEvalError::UnsupportedAtomInGroup);
    };
    let Some(tensor) = tensors.get(&read.tensor_def_id) else {
        return Err(RowEvalError::MissingTensor(read.tensor_def_id));
    };
    let axis_coord = match slot.mode {
        RowAxisIndexMode::CoordinatePosition => pos,
        RowAxisIndexMode::AxisValue => {
            let val = axis_value_at_position(descriptor, slot.axis_index, pos)?;
            usize::try_from(val).map_err(|_| RowEvalError::IndexOutOfBounds {
                tensor_def_id: read.tensor_def_id,
                indices: if read.row_dim == 0 {
                    vec![row, usize::MAX]
                } else {
                    vec![usize::MAX, row]
                },
                shape: tensor.shape.clone(),
            })?
        }
    };
    if read.row_dim == 0 && slot.dim == 1 {
        tensor.read_2d(read.tensor_def_id, row, axis_coord)
    } else if read.row_dim == 1 && slot.dim == 0 {
        tensor.read_2d(read.tensor_def_id, axis_coord, row)
    } else {
        Err(RowEvalError::RankMismatch { tensor_def_id: read.tensor_def_id, expected: 2, actual: read.rank })
    }
}

impl RowFactorPlan {
    /// Evaluate fresh constant, unary, and pairwise factor tables for `tensors` over `0..row_len`.
    ///
    /// Pure and stateless: mutates nothing in `self`, so dynamic tensor updates across calls never
    /// leak state. When `row_len == 0`, returns exact zeros across all present factor tables.
    ///
    /// # Errors
    /// Returns [`RowEvalError`] if a tensor is missing, has incompatible rank/shape/data length,
    /// an index is out of bounds, an axis value is non-integer, or `i128` arithmetic overflows.
    #[allow(dead_code)] // Consumed by Phase 3 table preparation and tests.
    pub fn evaluate_tables(
        &self,
        descriptor: &SpaceLoweringDescriptor,
        row_len: usize,
        tensors: &FxHashMap<DefId, EvalTensorInput>,
    ) -> Result<EvaluatedFactorTables, RowEvalError> {
        self.validate_tensor_inputs(descriptor, row_len, tensors)?;

        let extents = descriptor.extents();
        let mut constant_total = self.constant_recipe.scalar_constant;
        let mut unary: BTreeMap<usize, Vec<i128>> = BTreeMap::new();
        for &axis_index in &self.present_unary_axes {
            let Some(&ext_u64) = extents.get(axis_index) else {
                return Err(RowEvalError::InvalidAxisIndex(axis_index));
            };
            let ext = usize::try_from(ext_u64).map_err(|_| RowEvalError::Overflow)?;
            unary.insert(axis_index, vec![0i128; ext]);
        }
        let mut pairs: BTreeMap<(usize, usize), Vec<i128>> = BTreeMap::new();
        for &(left, right) in &self.present_pairs {
            let Some(&ext_l_u64) = extents.get(left) else {
                return Err(RowEvalError::InvalidAxisIndex(left));
            };
            let Some(&ext_r_u64) = extents.get(right) else {
                return Err(RowEvalError::InvalidAxisIndex(right));
            };
            let ext_l = usize::try_from(ext_l_u64).map_err(|_| RowEvalError::Overflow)?;
            let ext_r = usize::try_from(ext_r_u64).map_err(|_| RowEvalError::Overflow)?;
            let len = ext_l.checked_mul(ext_r).ok_or(RowEvalError::Overflow)?;
            pairs.insert((left, right), vec![0i128; len]);
        }

        for row in 0..row_len {
            for res in &self.residuals {
                let w = match &res.weight {
                    None => 1i128,
                    Some(RowWeightTerm::Constant(c)) => *c,
                    Some(RowWeightTerm::RowRead(read)) => {
                        let Some(tensor) = tensors.get(&read.tensor_def_id) else {
                            return Err(RowEvalError::MissingTensor(read.tensor_def_id));
                        };
                        tensor.read_1d(read.tensor_def_id, row)?
                    }
                };

                let mut c_row = 0i128;
                for atom in &res.constant_atoms {
                    let atom_val = match &atom.source {
                        RowAtomSource::Constant => 1i128,
                        RowAtomSource::RowOnlyRead(read) => {
                            let Some(tensor) = tensors.get(&read.tensor_def_id) else {
                                return Err(RowEvalError::MissingTensor(read.tensor_def_id));
                            };
                            tensor.read_1d(read.tensor_def_id, row)?
                        }
                        RowAtomSource::AxisRead(_) | RowAtomSource::AxisValue(_, _) => {
                            return Err(RowEvalError::UnsupportedAtomInGroup);
                        }
                    };
                    let term = atom
                        .coeff
                        .checked_mul(atom_val)
                        .ok_or(RowEvalError::Overflow)?;
                    c_row = c_row.checked_add(term).ok_or(RowEvalError::Overflow)?;
                }

                let c_sq = c_row.checked_mul(c_row).ok_or(RowEvalError::Overflow)?;
                let c_contrib = w.checked_mul(c_sq).ok_or(RowEvalError::Overflow)?;
                constant_total = constant_total
                    .checked_add(c_contrib)
                    .ok_or(RowEvalError::Overflow)?;

                let mut u_values: BTreeMap<usize, Vec<i128>> = BTreeMap::new();
                for (&axis_index, atoms) in &res.axis_atoms {
                    let Some(&ext_u64) = extents.get(axis_index) else {
                        return Err(RowEvalError::InvalidAxisIndex(axis_index));
                    };
                    let ext = usize::try_from(ext_u64).map_err(|_| RowEvalError::Overflow)?;
                    let mut axis_vals = Vec::with_capacity(ext);
                    let Some(unary_table) = unary.get_mut(&axis_index) else {
                        return Err(RowEvalError::InvalidAxisIndex(axis_index));
                    };
                    let two_c = 2i128.checked_mul(c_row).ok_or(RowEvalError::Overflow)?;
                    for pos in 0..ext {
                        let mut u = 0i128;
                        for atom in atoms {
                            let atom_val = match &atom.source {
                                RowAtomSource::AxisRead(read) => eval_read_2d(read, descriptor, tensors, row, pos)?,
                                RowAtomSource::AxisValue(ax_idx, _) => {
                                    axis_value_at_position(descriptor, *ax_idx, pos)?
                                }
                                RowAtomSource::Constant | RowAtomSource::RowOnlyRead(_) => {
                                    return Err(RowEvalError::UnsupportedAtomInGroup);
                                }
                            };
                            let scaled = atom
                                .coeff
                                .checked_mul(atom_val)
                                .ok_or(RowEvalError::Overflow)?;
                            u = u.checked_add(scaled).ok_or(RowEvalError::Overflow)?;
                        }
                        axis_vals.push(u);
                        let u_sq = u.checked_mul(u).ok_or(RowEvalError::Overflow)?;
                        let two_c_u = two_c.checked_mul(u).ok_or(RowEvalError::Overflow)?;
                        let inner = u_sq.checked_add(two_c_u).ok_or(RowEvalError::Overflow)?;
                        let weighted = w.checked_mul(inner).ok_or(RowEvalError::Overflow)?;
                        unary_table[pos] = unary_table[pos]
                            .checked_add(weighted)
                            .ok_or(RowEvalError::Overflow)?;
                    }
                    u_values.insert(axis_index, axis_vals);
                }

                let active_axes: Vec<usize> = res.axis_atoms.keys().copied().collect();
                for idx_l in 0..active_axes.len() {
                    let left = active_axes[idx_l];
                    let Some(u_left) = u_values.get(&left) else {
                        continue;
                    };
                    for &right in active_axes.iter().skip(idx_l + 1) {
                        let Some(u_right) = u_values.get(&right) else {
                            continue;
                        };
                        let Some(pair_table) = pairs.get_mut(&(left, right)) else {
                            return Err(RowEvalError::InvalidAxisIndex(left));
                        };
                        let ext_r = u_right.len();
                        for (pos_l, &ul) in u_left.iter().enumerate() {
                            let two_w_ul = 2i128
                                .checked_mul(w)
                                .and_then(|v| v.checked_mul(ul))
                                .ok_or(RowEvalError::Overflow)?;
                            let row_base = pos_l.checked_mul(ext_r).ok_or(RowEvalError::Overflow)?;
                            for (pos_r, &ur) in u_right.iter().enumerate() {
                                let contrib = two_w_ul.checked_mul(ur).ok_or(RowEvalError::Overflow)?;
                                let flat = row_base + pos_r;
                                pair_table[flat] = pair_table[flat]
                                    .checked_add(contrib)
                                    .ok_or(RowEvalError::Overflow)?;
                            }
                        }
                    }
                }
            }
        }

        Ok(EvaluatedFactorTables { constant: constant_total, unary, pairs })
    }

    fn validate_tensor_inputs(
        &self,
        descriptor: &SpaceLoweringDescriptor,
        row_len: usize,
        tensors: &FxHashMap<DefId, EvalTensorInput>,
    ) -> Result<(), RowEvalError> {
        for &tensor_id in &self.captured_tensors {
            if !tensors.contains_key(&tensor_id) {
                return Err(RowEvalError::MissingTensor(tensor_id));
            }
        }
        let check_read = |read: &RowTensorRead| -> Result<(), RowEvalError> {
            let Some(tensor) = tensors.get(&read.tensor_def_id) else {
                return Err(RowEvalError::MissingTensor(read.tensor_def_id));
            };
            tensor.validate_shape_and_len(read.tensor_def_id, read.rank)?;
            let Some(&row_dim_len) = tensor.shape.get(read.row_dim) else {
                return Err(RowEvalError::RankMismatch {
                    tensor_def_id: read.tensor_def_id,
                    expected: read.rank,
                    actual: tensor.shape.len(),
                });
            };
            if row_dim_len < row_len {
                return Err(RowEvalError::ShapeMismatch {
                    tensor_def_id: read.tensor_def_id,
                    dim: read.row_dim,
                    min_len: row_len,
                    actual: row_dim_len,
                });
            }
            if let Some(slot) = read.axis_slot {
                if slot.axis_index >= descriptor.rank() {
                    return Err(RowEvalError::InvalidAxisIndex(slot.axis_index));
                }
                if row_len > 0 && slot.mode == RowAxisIndexMode::CoordinatePosition {
                    let ext =
                        usize::try_from(descriptor.extents()[slot.axis_index]).map_err(|_| RowEvalError::Overflow)?;
                    let Some(&axis_dim_len) = tensor.shape.get(slot.dim) else {
                        return Err(RowEvalError::RankMismatch {
                            tensor_def_id: read.tensor_def_id,
                            expected: read.rank,
                            actual: tensor.shape.len(),
                        });
                    };
                    if axis_dim_len < ext {
                        return Err(RowEvalError::ShapeMismatch {
                            tensor_def_id: read.tensor_def_id,
                            dim: slot.dim,
                            min_len: ext,
                            actual: axis_dim_len,
                        });
                    }
                }
            }
            Ok(())
        };

        for res in &self.residuals {
            if let Some(RowWeightTerm::RowRead(read)) = &res.weight {
                check_read(read)?;
            }
            for atom in &res.constant_atoms {
                if let RowAtomSource::RowOnlyRead(read) = &atom.source {
                    check_read(read)?;
                }
            }
            for atoms in res.axis_atoms.values() {
                for atom in atoms {
                    if let RowAtomSource::AxisRead(read) = &atom.source {
                        check_read(read)?;
                    }
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct RowOnlyKey {
    tensor_def_id: u32,
    row_dim: usize,
    rank: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct AxisReadKey {
    axis_index: usize,
    tensor_def_id: u32,
    row_dim: usize,
    axis_dim: usize,
    mode_tag: u8,
    rank: usize,
}

fn row_only_key(read: &RowTensorRead) -> RowOnlyKey {
    RowOnlyKey { tensor_def_id: read.tensor_def_id.0, row_dim: read.row_dim, rank: read.rank }
}

fn axis_read_key(read: &RowTensorRead, slot: RowAxisSlot) -> AxisReadKey {
    AxisReadKey {
        axis_index: slot.axis_index,
        tensor_def_id: read.tensor_def_id.0,
        row_dim: read.row_dim,
        axis_dim: slot.dim,
        mode_tag: match slot.mode {
            RowAxisIndexMode::CoordinatePosition => 0,
            RowAxisIndexMode::AxisValue => 1,
        },
        rank: read.rank,
    }
}

#[derive(Debug, Clone, Default)]
struct AffineExpr {
    constant: i128,
    row_only: BTreeMap<RowOnlyKey, (i128, RowTensorRead)>,
    axis_reads: BTreeMap<AxisReadKey, (i128, RowTensorRead)>,
    axis_values: BTreeMap<usize, (i128, DefId)>,
    provenance: BTreeSet<TermProvenance>,
}

impl AffineExpr {
    fn zero() -> Self {
        Self::default()
    }

    fn constant(val: i128, prov: TermProvenance) -> Self {
        if val == 0 {
            return Self::zero();
        }
        Self { constant: val, provenance: BTreeSet::from([prov]), ..Self::default() }
    }

    fn row_read(read: RowTensorRead, prov: TermProvenance) -> Self {
        let mut out = Self { provenance: BTreeSet::from([prov]), ..Self::default() };
        match read.axis_slot {
            None => {
                out.row_only.insert(row_only_key(&read), (1, read));
            }
            Some(slot) => {
                out.axis_reads.insert(axis_read_key(&read, slot), (1, read));
            }
        }
        out
    }

    fn axis_value(axis_index: usize, axis_def_id: DefId, prov: TermProvenance) -> Self {
        Self {
            axis_values: BTreeMap::from([(axis_index, (1, axis_def_id))]),
            provenance: BTreeSet::from([prov]),
            ..Self::default()
        }
    }

    fn is_zero(&self) -> bool {
        self.constant == 0 && self.row_only.is_empty() && self.axis_reads.is_empty() && self.axis_values.is_empty()
    }

    fn is_constant(&self) -> bool {
        self.row_only.is_empty() && self.axis_reads.is_empty() && self.axis_values.is_empty()
    }

    fn as_constant(&self) -> Option<i128> {
        self.is_constant().then_some(self.constant)
    }

    fn as_single_unit_row_read(&self) -> Option<RowTensorRead> {
        if self.constant == 0 && self.axis_reads.is_empty() && self.axis_values.is_empty() && self.row_only.len() == 1 {
            let (_, (coeff, read)) = self.row_only.iter().next()?;
            if *coeff == 1 {
                return Some(read.clone());
            }
        }
        None
    }

    fn as_single_unit_axis_value(&self) -> Option<(usize, DefId)> {
        if self.constant == 0 && self.row_only.is_empty() && self.axis_reads.is_empty() && self.axis_values.len() == 1 {
            let (&axis_index, &(coeff, axis_def_id)) = self.axis_values.iter().next()?;
            if coeff == 1 {
                return Some((axis_index, axis_def_id));
            }
        }
        None
    }

    fn axis_deps(&self) -> BTreeSet<usize> {
        let mut axes = BTreeSet::new();
        for key in self.axis_reads.keys() {
            axes.insert(key.axis_index);
        }
        for &axis_index in self.axis_values.keys() {
            axes.insert(axis_index);
        }
        axes
    }

    fn is_axis_invariant(&self) -> bool {
        self.axis_reads.is_empty() && self.axis_values.is_empty()
    }

    fn atom_count(&self) -> usize {
        usize::from(self.constant != 0) + self.row_only.len() + self.axis_reads.len() + self.axis_values.len()
    }

    fn check_budget(&self, budget: NormalizeBudget) -> Result<(), RowFactorDecline> {
        if self.atom_count() > budget.max_terms {
            return Err(RowFactorDecline::BudgetExceeded(NormalizeBudgetKind::Terms));
        }
        Ok(())
    }

    fn neg(&self, expr_id: HirId, prov: TermProvenance) -> Result<Self, RowFactorDecline> {
        let mut out = Self::zero();
        out.constant = self
            .constant
            .checked_neg()
            .ok_or(RowFactorDecline::CoefficientOverflow(expr_id))?;
        for (&k, (c, read)) in &self.row_only {
            let nc = c
                .checked_neg()
                .ok_or(RowFactorDecline::CoefficientOverflow(expr_id))?;
            if nc != 0 {
                out.row_only.insert(k, (nc, read.clone()));
            }
        }
        for (&k, (c, read)) in &self.axis_reads {
            let nc = c
                .checked_neg()
                .ok_or(RowFactorDecline::CoefficientOverflow(expr_id))?;
            if nc != 0 {
                out.axis_reads.insert(k, (nc, read.clone()));
            }
        }
        for (&k, &(c, def_id)) in &self.axis_values {
            let nc = c
                .checked_neg()
                .ok_or(RowFactorDecline::CoefficientOverflow(expr_id))?;
            if nc != 0 {
                out.axis_values.insert(k, (nc, def_id));
            }
        }
        out.provenance = self.provenance.clone();
        out.provenance.insert(prov);
        Ok(out)
    }

    fn add_or_sub(
        &self,
        other: &Self,
        subtract: bool,
        expr_id: HirId,
        prov: TermProvenance,
        budget: NormalizeBudget,
    ) -> Result<Self, RowFactorDecline> {
        let mut out = self.clone();
        out.provenance.extend(other.provenance.iter().copied());
        out.provenance.insert(prov);

        let rhs_const = if subtract {
            other
                .constant
                .checked_neg()
                .ok_or(RowFactorDecline::CoefficientOverflow(expr_id))?
        } else {
            other.constant
        };
        out.constant = out
            .constant
            .checked_add(rhs_const)
            .ok_or(RowFactorDecline::CoefficientOverflow(expr_id))?;

        for (&k, (r_c, r_read)) in &other.row_only {
            let signed = if subtract {
                r_c.checked_neg()
                    .ok_or(RowFactorDecline::CoefficientOverflow(expr_id))?
            } else {
                *r_c
            };
            let existing = out.row_only.get(&k).map_or(0, |(c, _)| *c);
            let sum = existing
                .checked_add(signed)
                .ok_or(RowFactorDecline::CoefficientOverflow(expr_id))?;
            if sum == 0 {
                out.row_only.remove(&k);
            } else {
                out.row_only.insert(k, (sum, r_read.clone()));
            }
        }

        for (&k, (r_c, r_read)) in &other.axis_reads {
            let signed = if subtract {
                r_c.checked_neg()
                    .ok_or(RowFactorDecline::CoefficientOverflow(expr_id))?
            } else {
                *r_c
            };
            let existing = out.axis_reads.get(&k).map_or(0, |(c, _)| *c);
            let sum = existing
                .checked_add(signed)
                .ok_or(RowFactorDecline::CoefficientOverflow(expr_id))?;
            if sum == 0 {
                out.axis_reads.remove(&k);
            } else {
                out.axis_reads.insert(k, (sum, r_read.clone()));
            }
        }

        for (&k, &(r_c, def_id)) in &other.axis_values {
            let signed = if subtract {
                r_c.checked_neg()
                    .ok_or(RowFactorDecline::CoefficientOverflow(expr_id))?
            } else {
                r_c
            };
            let existing = out.axis_values.get(&k).map_or(0, |(c, _)| *c);
            let sum = existing
                .checked_add(signed)
                .ok_or(RowFactorDecline::CoefficientOverflow(expr_id))?;
            if sum == 0 {
                out.axis_values.remove(&k);
            } else {
                out.axis_values.insert(k, (sum, def_id));
            }
        }

        out.check_budget(budget)?;
        Ok(out)
    }

    fn scale(&self, scalar: i128, expr_id: HirId, prov: TermProvenance) -> Result<Self, RowFactorDecline> {
        if scalar == 0 {
            return Ok(Self::zero());
        }
        let mut out = Self::zero();
        out.constant = self
            .constant
            .checked_mul(scalar)
            .ok_or(RowFactorDecline::CoefficientOverflow(expr_id))?;
        for (&k, (c, read)) in &self.row_only {
            let sc = c
                .checked_mul(scalar)
                .ok_or(RowFactorDecline::CoefficientOverflow(expr_id))?;
            if sc != 0 {
                out.row_only.insert(k, (sc, read.clone()));
            }
        }
        for (&k, (c, read)) in &self.axis_reads {
            let sc = c
                .checked_mul(scalar)
                .ok_or(RowFactorDecline::CoefficientOverflow(expr_id))?;
            if sc != 0 {
                out.axis_reads.insert(k, (sc, read.clone()));
            }
        }
        for (&k, &(c, def_id)) in &self.axis_values {
            let sc = c
                .checked_mul(scalar)
                .ok_or(RowFactorDecline::CoefficientOverflow(expr_id))?;
            if sc != 0 {
                out.axis_values.insert(k, (sc, def_id));
            }
        }
        out.provenance = self.provenance.clone();
        out.provenance.insert(prov);
        Ok(out)
    }

    fn is_same_affine(&self, other: &Self) -> bool {
        self.constant == other.constant
            && self
                .row_only
                .iter()
                .map(|(k, (c, _))| (*k, *c))
                .eq(other.row_only.iter().map(|(k, (c, _))| (*k, *c)))
            && self
                .axis_reads
                .iter()
                .map(|(k, (c, _))| (*k, *c))
                .eq(other.axis_reads.iter().map(|(k, (c, _))| (*k, *c)))
            && self.axis_values == other.axis_values
    }

    fn is_negated_affine(&self, other: &Self, expr_id: HirId) -> Result<bool, RowFactorDecline> {
        let Some(neg_other) = other.constant.checked_neg() else {
            return Err(RowFactorDecline::CoefficientOverflow(expr_id));
        };
        if self.constant != neg_other {
            return Ok(false);
        }
        if self.row_only.len() != other.row_only.len()
            || self.axis_reads.len() != other.axis_reads.len()
            || self.axis_values.len() != other.axis_values.len()
        {
            return Ok(false);
        }
        for ((lk, (lc, _)), (rk, (rc, _))) in self.row_only.iter().zip(other.row_only.iter()) {
            let neg_rc = rc
                .checked_neg()
                .ok_or(RowFactorDecline::CoefficientOverflow(expr_id))?;
            if lk != rk || *lc != neg_rc {
                return Ok(false);
            }
        }
        for ((lk, (lc, _)), (rk, (rc, _))) in self.axis_reads.iter().zip(other.axis_reads.iter()) {
            let neg_rc = rc
                .checked_neg()
                .ok_or(RowFactorDecline::CoefficientOverflow(expr_id))?;
            if lk != rk || *lc != neg_rc {
                return Ok(false);
            }
        }
        for ((lk, &(lc, ld)), (rk, &(rc, rd))) in self.axis_values.iter().zip(other.axis_values.iter()) {
            let neg_rc = rc
                .checked_neg()
                .ok_or(RowFactorDecline::CoefficientOverflow(expr_id))?;
            if lk != rk || lc != neg_rc || ld != rd {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn into_squared_residual(self, weight: Option<RowWeightTerm>) -> (RowSquaredResidual, BTreeSet<TermProvenance>) {
        let mut constant_atoms = Vec::new();
        if self.constant != 0 {
            constant_atoms.push(RowAffineAtom { coeff: self.constant, source: RowAtomSource::Constant });
        }
        for (_, (coeff, read)) in self.row_only {
            if coeff != 0 {
                constant_atoms.push(RowAffineAtom { coeff, source: RowAtomSource::RowOnlyRead(read) });
            }
        }
        let mut axis_atoms: BTreeMap<usize, Vec<RowAffineAtom>> = BTreeMap::new();
        for (key, (coeff, read)) in self.axis_reads {
            if coeff != 0 {
                axis_atoms
                    .entry(key.axis_index)
                    .or_default()
                    .push(RowAffineAtom { coeff, source: RowAtomSource::AxisRead(read) });
            }
        }
        for (axis_index, (coeff, axis_def_id)) in self.axis_values {
            if coeff != 0 {
                axis_atoms
                    .entry(axis_index)
                    .or_default()
                    .push(RowAffineAtom { coeff, source: RowAtomSource::AxisValue(axis_index, axis_def_id) });
            }
        }
        (RowSquaredResidual { weight, constant_atoms, axis_atoms }, self.provenance)
    }
}

#[derive(Debug, Clone)]
struct ResidualEntry {
    residual: RowSquaredResidual,
    provenance: BTreeSet<TermProvenance>,
}

#[derive(Debug, Clone)]
struct RowSumBuilder {
    row_var: DefId,
    row_extent: RowExtentSpec,
    scalar_constant: i128,
    residuals: Vec<ResidualEntry>,
    provenance: BTreeSet<TermProvenance>,
}

#[derive(Debug, Clone)]
enum EvalVal {
    CoordPos { axis_index: usize, axis_def_id: DefId },
    Point,
    CapturedTensor(DefId),
    RowVar(DefId),
    Affine(AffineExpr),
    RowSquaredSum(Vec<ResidualEntry>),
    RowSum(RowSumBuilder),
}

impl EvalVal {
    fn as_affine(&self, expr_id: HirId) -> Result<&AffineExpr, RowFactorDecline> {
        match self {
            Self::Affine(aff) => Ok(aff),
            _ => Err(RowFactorDecline::UnsupportedOperation(expr_id)),
        }
    }
}

struct ScopeStack {
    frames: Vec<FxHashMap<DefId, EvalVal>>,
}

impl ScopeStack {
    fn new(root: FxHashMap<DefId, EvalVal>) -> Self {
        Self { frames: vec![root] }
    }

    fn push(&mut self) {
        self.frames.push(FxHashMap::default());
    }

    fn pop(&mut self) {
        self.frames.pop();
    }

    fn bind(&mut self, def_id: DefId, val: EvalVal) {
        if let Some(top) = self.frames.last_mut() {
            top.insert(def_id, val);
        }
    }

    fn lookup(&self, def_id: DefId) -> Option<&EvalVal> {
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

enum IntClassifyError {
    UnsafeOrFloat,
    Point,
    Unsupported,
}

fn classify_plain_exact_int(types: &TypeTable, ty: TypeId) -> Result<ExactIntBounds, IntClassifyError> {
    let (_, peeled) = types.peel_access_marker(ty);
    match types.get(peeled) {
        Type::Primitive(Primitive::Int | Primitive::Signed) => {
            Ok(ExactIntBounds::Bounded { lo: i128::from(i64::MIN), hi: i128::from(i64::MAX) })
        }
        Type::Primitive(Primitive::Unsigned) => Ok(ExactIntBounds::Bounded { lo: 0, hi: i128::from(u64::MAX) }),
        Type::Primitive(Primitive::Float)
        | Type::PolicyFloat(..)
        | Type::RangedFloat { .. }
        | Type::SymbolicFloat { .. } => Err(IntClassifyError::UnsafeOrFloat),
        Type::SizedNumeric(_, width) if width.is_float() => Err(IntClassifyError::UnsafeOrFloat),
        Type::SizedNumeric(_, NumericWidth::Inf) => Ok(ExactIntBounds::Unbounded),
        Type::SizedNumeric(_, width) if width.is_signed_int() || width.is_unsigned_int() => {
            match width.integer_range() {
                Some((lo, hi)) => Ok(ExactIntBounds::Bounded { lo, hi }),
                None => Err(IntClassifyError::UnsafeOrFloat),
            }
        }
        Type::ModularWord(_) | Type::SaturatingWord(_) | Type::RangedInt { .. } | Type::WitnessRangedInt { .. } => {
            Err(IntClassifyError::UnsafeOrFloat)
        }
        Type::Point(_) => Err(IntClassifyError::Point),
        _ => Err(IntClassifyError::Unsupported),
    }
}

fn is_container_type(types: &TypeTable, ty: TypeId) -> bool {
    let (_, peeled) = types.peel_access_marker(ty);
    matches!(
        types.get(peeled),
        Type::Tensor(..) | Type::Matrix(..) | Type::Vector(..) | Type::RangedArray { .. }
    )
}

fn check_type_admitted(
    types: &TypeTable,
    ty: TypeId,
    expr_id: HirId,
    allow_point: bool,
    allow_container: bool,
) -> Result<(), RowFactorDecline> {
    if allow_container && is_container_type(types, ty) {
        if matches!(types.peel_access_marker(ty).0, Some(AccessMarker::Mut | AccessMarker::Own)) {
            return Err(RowFactorDecline::UnsafeConversionOrType(expr_id));
        }
        return Ok(());
    }
    match classify_plain_exact_int(types, ty) {
        Ok(_) => Ok(()),
        Err(IntClassifyError::UnsafeOrFloat) => Err(RowFactorDecline::UnsafeConversionOrType(expr_id)),
        Err(IntClassifyError::Point) if allow_point => Ok(()),
        Err(IntClassifyError::Point | IntClassifyError::Unsupported) => {
            Err(RowFactorDecline::UnsupportedOperation(expr_id))
        }
    }
}

fn is_lossless_exact_int_conversion(
    types: &TypeTable,
    src_ty: TypeId,
    dst_ty: TypeId,
    expr_id: HirId,
) -> Result<(), RowFactorDecline> {
    let (_, peeled_src) = types.peel_access_marker(src_ty);
    let (_, peeled_dst) = types.peel_access_marker(dst_ty);
    let src_bounds =
        classify_plain_exact_int(types, peeled_src).map_err(|_| RowFactorDecline::UnsafeConversionOrType(expr_id))?;
    let dst_bounds =
        classify_plain_exact_int(types, peeled_dst).map_err(|_| RowFactorDecline::UnsafeConversionOrType(expr_id))?;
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
        _ => Err(RowFactorDecline::UnsafeConversionOrType(expr_id)),
    }
}

fn validate_pure_single_return_helper<'a>(
    callee: DefId,
    function: &'a HirFunction,
    args: &[HirCallArg],
) -> Result<&'a HirBlock, RowFactorDecline> {
    let Some(body) = function.body.as_ref() else {
        return Err(RowFactorDecline::DependencyDeclined(DependencyDecline::EffectfulHelper(callee)));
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
        return Err(RowFactorDecline::DependencyDeclined(DependencyDecline::EffectfulHelper(callee)));
    }
    Ok(body)
}

fn extract_const_int(mut expr: &HirExpression) -> Option<i128> {
    let mut neg = false;
    loop {
        match &expr.kind {
            HirExpressionKind::Widen { operand, .. } => expr = operand,
            HirExpressionKind::Conversion { source, implicit: Some(_), .. } => expr = source,
            HirExpressionKind::Unary(HirUnOp::Neg, inner) => {
                neg = !neg;
                expr = inner;
            }
            HirExpressionKind::Literal(HirLiteral::Int(v) | HirLiteral::IntText { value: v, .. }) => {
                let raw = i128::try_from(*v).ok()?;
                return if neg { raw.checked_neg() } else { Some(raw) };
            }
            HirExpressionKind::Literal(HirLiteral::BigInt(digits)) => {
                let raw = digits.parse::<i128>().ok()?;
                return if neg { raw.checked_neg() } else { Some(raw) };
            }
            _ => return None,
        }
    }
}

fn extract_index_components(idx: &HirExpression) -> Option<Vec<&HirExpression>> {
    match &idx.kind {
        HirExpressionKind::Tuple(elems, _) => Some(elems.iter().collect()),
        HirExpressionKind::Array(elems) => {
            let mut out = Vec::with_capacity(elems.len());
            for elem in elems {
                match elem {
                    HirArrayElement::Expr(e) => out.push(e),
                    HirArrayElement::Spread(_) | HirArrayElement::Infer(_) => return None,
                }
            }
            Some(out)
        }
        _ => Some(vec![idx]),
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

struct RowFactorExtractor<'a> {
    candidate: &'a SpaceExtremumCandidate,
    spec: &'a SpaceDomainSpec,
    types: &'a TypeTable,
    frozen: &'a FrozenDeclarationMaps<'a>,
    budget: NormalizeBudget,
    nodes_visited: usize,
    active_callees: Vec<DefId>,
    active_row_var: Option<DefId>,
}

impl<'a> RowFactorExtractor<'a> {
    fn new(
        candidate: &'a SpaceExtremumCandidate,
        spec: &'a SpaceDomainSpec,
        types: &'a TypeTable,
        frozen: &'a FrozenDeclarationMaps<'a>,
        budget: NormalizeBudget,
    ) -> Self {
        Self {
            candidate,
            spec,
            types,
            frozen,
            budget,
            nodes_visited: 0,
            active_callees: Vec::new(),
            active_row_var: None,
        }
    }

    fn count_node(&mut self, expr_depth: usize) -> Result<(), RowFactorDecline> {
        self.nodes_visited += 1;
        if self.nodes_visited > self.budget.max_nodes {
            return Err(RowFactorDecline::BudgetExceeded(NormalizeBudgetKind::Nodes));
        }
        if expr_depth > self.budget.max_expr_depth {
            return Err(RowFactorDecline::BudgetExceeded(NormalizeBudgetKind::ExprDepth));
        }
        Ok(())
    }

    fn eval_body(
        &mut self,
        body: &HirBlock,
        scope: &mut ScopeStack,
        helper_callee: Option<DefId>,
        call_depth: usize,
    ) -> Result<EvalVal, RowFactorDecline> {
        let mut return_val: Option<EvalVal> = None;
        let tail = self.eval_block_inner(body, scope, helper_callee, call_depth, 0, &mut return_val, true)?;
        match (return_val, tail) {
            (Some(_), Some(_)) => Err(RowFactorDecline::UnsupportedOperation(
                body.expr.as_ref().map_or(HirId(0), |e| e.id),
            )),
            (Some(val), None) | (None, Some(val)) => Ok(val),
            (None, None) => Err(RowFactorDecline::MissingReturnTerm),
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
        return_val: &mut Option<EvalVal>,
        allow_return: bool,
    ) -> Result<Option<EvalVal>, RowFactorDecline> {
        scope.push();
        let res = (|| {
            for stmt in &block.statements {
                if return_val.is_some() {
                    return Err(RowFactorDecline::UnsupportedOperation(stmt_err_id(stmt)));
                }
                self.eval_stmt(stmt, scope, helper_callee, call_depth, expr_depth, return_val, allow_return)?;
            }
            match &block.expr {
                Some(tail) => {
                    if return_val.is_some() {
                        return Err(RowFactorDecline::UnsupportedOperation(tail.id));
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
        return_val: &mut Option<EvalVal>,
        allow_return: bool,
    ) -> Result<(), RowFactorDecline> {
        match &stmt.kind {
            HirStatementKind::Local(local) => {
                let err_id = local.init.as_ref().map_or(stmt.id, |e| e.id);
                if local.mutable || local.is_await || local.await_store.is_some() {
                    return Err(RowFactorDecline::UnsupportedOperation(err_id));
                }
                if let Some(ty) = local.ty {
                    check_type_admitted(self.types, ty, err_id, false, true)?;
                }
                let Some(init) = local.init.as_ref() else {
                    return Err(RowFactorDecline::UnsupportedOperation(stmt.id));
                };
                let val = self.eval_expr(init, scope, helper_callee, call_depth, expr_depth)?;
                scope.bind(local.def_id, val);
                Ok(())
            }
            HirStatementKind::Expr(expr) => self
                .eval_expr(expr, scope, helper_callee, call_depth, expr_depth)
                .map(|_| ()),
            HirStatementKind::Return(Some(expr)) => {
                if !allow_return || return_val.is_some() {
                    return Err(RowFactorDecline::UnsupportedOperation(expr.id));
                }
                let val = self.eval_expr(expr, scope, helper_callee, call_depth, expr_depth)?;
                *return_val = Some(val);
                Ok(())
            }
            HirStatementKind::Return(None) => Err(RowFactorDecline::MissingReturnTerm),
            HirStatementKind::Pass => Ok(()),
            HirStatementKind::IncDec(inc) => Err(RowFactorDecline::UnsupportedOperation(inc.target.id)),
            HirStatementKind::ReturnThread(expr_opt) => Err(RowFactorDecline::UnsupportedOperation(
                expr_opt.as_ref().map_or(stmt.id, |e| e.id),
            )),
            HirStatementKind::ReduceNext(expr) => Err(RowFactorDecline::UnsupportedOperation(expr.id)),
            HirStatementKind::Break(_)
            | HirStatementKind::Continue(_)
            | HirStatementKind::ReduceStop
            | HirStatementKind::UnsupportedReduceStop
            | HirStatementKind::Guard(_) => Err(RowFactorDecline::UnsupportedOperation(stmt.id)),
        }
    }

    fn eval_expr(
        &mut self,
        expr: &HirExpression,
        scope: &mut ScopeStack,
        helper_callee: Option<DefId>,
        call_depth: usize,
        expr_depth: usize,
    ) -> Result<EvalVal, RowFactorDecline> {
        let next_depth = expr_depth + 1;
        self.count_node(next_depth)?;

        if let Some(ty) = expr.ty {
            let allow_point = matches!(expr.kind, HirExpressionKind::Path(_));
            let allow_container = matches!(expr.kind, HirExpressionKind::Path(_) | HirExpressionKind::Marked { .. });
            check_type_admitted(self.types, ty, expr.id, allow_point, allow_container)?;
        }

        let prov = TermProvenance { expr_id: expr.id, helper_callee };

        match &expr.kind {
            HirExpressionKind::Literal(lit) => match lit {
                HirLiteral::Int(v) | HirLiteral::IntText { value: v, .. } => {
                    let val = i128::try_from(*v).map_err(|_| RowFactorDecline::CoefficientOverflow(expr.id))?;
                    Ok(EvalVal::Affine(AffineExpr::constant(val, prov)))
                }
                HirLiteral::BigInt(digits) => {
                    let val = digits
                        .parse::<i128>()
                        .map_err(|_| RowFactorDecline::CoefficientOverflow(expr.id))?;
                    Ok(EvalVal::Affine(AffineExpr::constant(val, prov)))
                }
                HirLiteral::Float(_) | HirLiteral::FloatText { .. } | HirLiteral::Infinity | HirLiteral::NaN => {
                    Err(RowFactorDecline::UnsafeConversionOrType(expr.id))
                }
                _ => Err(RowFactorDecline::UnsupportedOperation(expr.id)),
            },

            HirExpressionKind::Path(def_id) => match scope.lookup(*def_id) {
                Some(bound) => Ok(bound.clone()),
                None => {
                    if let Some(konst) = self.frozen.consts.top_level_consts.get(def_id) {
                        if konst.mutable || konst.is_await {
                            return Err(RowFactorDecline::UnsupportedOperation(expr.id));
                        }
                        if let Some(ty) = konst.ty {
                            check_type_admitted(self.types, ty, expr.id, false, false)?;
                        }
                        let mut const_scope = ScopeStack::new(FxHashMap::default());
                        let val =
                            self.eval_expr(&konst.value, &mut const_scope, helper_callee, call_depth, next_depth)?;
                        let aff = val.as_affine(expr.id)?;
                        if !aff.is_constant() {
                            return Err(RowFactorDecline::UnsupportedOperation(expr.id));
                        }
                        return Ok(EvalVal::Affine(aff.clone()));
                    }
                    if expr.ty.is_some_and(|t| is_container_type(self.types, t)) {
                        return Ok(EvalVal::CapturedTensor(*def_id));
                    }
                    Err(RowFactorDecline::UnsupportedOperation(expr.id))
                }
            },

            HirExpressionKind::Field(object, name) => {
                let HirExpressionKind::Path(obj_id) = object.kind else {
                    return Err(RowFactorDecline::UnsupportedOperation(expr.id));
                };
                if !matches!(scope.lookup(obj_id), Some(EvalVal::Point)) {
                    return Err(RowFactorDecline::UnsupportedOperation(expr.id));
                }
                let Some(axis_def) = self
                    .spec
                    .axes
                    .iter()
                    .find(|axis| axis.name == *name)
                    .map(|axis| axis.def_id)
                else {
                    return Err(RowFactorDecline::UnsupportedOperation(expr.id));
                };
                let Some(axis_index) = self
                    .candidate
                    .axes
                    .iter()
                    .position(|axis| axis.def_id == axis_def)
                else {
                    return Err(RowFactorDecline::UnsupportedOperation(expr.id));
                };
                check_type_admitted(self.types, self.candidate.axes[axis_index].ty, expr.id, false, false)?;
                Ok(EvalVal::Affine(AffineExpr::axis_value(axis_index, axis_def, prov)))
            }

            HirExpressionKind::Index(base, idx) => {
                self.eval_index(expr, base, idx, scope, helper_callee, call_depth, next_depth, prov)
            }

            HirExpressionKind::Unary(op, inner) => match op {
                HirUnOp::Neg => {
                    let val = self.eval_expr(inner, scope, helper_callee, call_depth, next_depth)?;
                    self.eval_neg(val, expr.id, prov)
                }
                HirUnOp::Not | HirUnOp::BitNot => Err(RowFactorDecline::UnsupportedOperation(expr.id)),
            },

            HirExpressionKind::Binary(op, lhs, rhs) => match op {
                HirBinOp::Add | HirBinOp::Sub => {
                    let l_val = self.eval_expr(lhs, scope, helper_callee, call_depth, next_depth)?;
                    let r_val = self.eval_expr(rhs, scope, helper_callee, call_depth, next_depth)?;
                    self.eval_add_sub(l_val, r_val, matches!(op, HirBinOp::Sub), expr.id, prov)
                }
                HirBinOp::Mul => {
                    let l_val = self.eval_expr(lhs, scope, helper_callee, call_depth, next_depth)?;
                    let r_val = self.eval_expr(rhs, scope, helper_callee, call_depth, next_depth)?;
                    self.eval_mul(l_val, r_val, lhs.id, rhs.id, expr.id, prov)
                }
                _ => Err(RowFactorDecline::UnsupportedOperation(expr.id)),
            },

            HirExpressionKind::Widen { operand, to, .. } => {
                check_type_admitted(self.types, *to, expr.id, false, false)?;
                self.eval_expr(operand, scope, helper_callee, call_depth, next_depth)
            }

            HirExpressionKind::Conversion { source, target, recovery, route, .. } => {
                if route.is_some() || recovery.is_some() {
                    return Err(RowFactorDecline::UnsafeConversionOrType(expr.id));
                }
                let src_val = self.eval_expr(source, scope, helper_callee, call_depth, next_depth)?;
                let HirConversionTarget::Type(dst_ty) = target;
                let Some(src_ty) = source.ty else {
                    return Err(RowFactorDecline::UnsafeConversionOrType(expr.id));
                };
                is_lossless_exact_int_conversion(self.types, src_ty, *dst_ty, expr.id)?;
                Ok(src_val)
            }

            HirExpressionKind::Ascribe { source, target, entries: None } => {
                let src_val = self.eval_expr(source, scope, helper_callee, call_depth, next_depth)?;
                let Some(src_ty) = source.ty else {
                    return Err(RowFactorDecline::UnsafeConversionOrType(expr.id));
                };
                is_lossless_exact_int_conversion(self.types, src_ty, *target, expr.id)?;
                Ok(src_val)
            }

            HirExpressionKind::Marked { marker, expr: inner } => {
                if matches!(marker, HirArgMarker::Mut | HirArgMarker::Own) {
                    return Err(RowFactorDecline::UnsafeConversionOrType(expr.id));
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
                tail.ok_or(RowFactorDecline::UnsupportedOperation(expr.id))
            }

            HirExpressionKind::Reduction { .. } => {
                self.eval_inner_reduction(expr, scope, helper_callee, call_depth, next_depth, prov)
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

            _ => Err(RowFactorDecline::UnsupportedOperation(expr.id)),
        }
    }

    fn eval_neg(&self, val: EvalVal, expr_id: HirId, prov: TermProvenance) -> Result<EvalVal, RowFactorDecline> {
        match val {
            EvalVal::Affine(aff) => Ok(EvalVal::Affine(aff.neg(expr_id, prov)?)),
            EvalVal::RowSquaredSum(mut entries) => {
                for entry in &mut entries {
                    let new_weight = match &entry.residual.weight {
                        None => Some(RowWeightTerm::Constant(-1)),
                        Some(RowWeightTerm::Constant(c)) => Some(RowWeightTerm::Constant(
                            c.checked_neg()
                                .ok_or(RowFactorDecline::CoefficientOverflow(expr_id))?,
                        )),
                        Some(RowWeightTerm::RowRead(_)) => {
                            return Err(RowFactorDecline::UnsupportedOperation(expr_id));
                        }
                    };
                    entry.residual.weight = new_weight;
                    entry.provenance.insert(prov);
                }
                Ok(EvalVal::RowSquaredSum(entries))
            }
            EvalVal::RowSum(mut sum) => {
                sum.scalar_constant = sum
                    .scalar_constant
                    .checked_neg()
                    .ok_or(RowFactorDecline::CoefficientOverflow(expr_id))?;
                for entry in &mut sum.residuals {
                    let new_weight = match &entry.residual.weight {
                        None => Some(RowWeightTerm::Constant(-1)),
                        Some(RowWeightTerm::Constant(c)) => Some(RowWeightTerm::Constant(
                            c.checked_neg()
                                .ok_or(RowFactorDecline::CoefficientOverflow(expr_id))?,
                        )),
                        Some(RowWeightTerm::RowRead(_)) => {
                            return Err(RowFactorDecline::UnsupportedOperation(expr_id));
                        }
                    };
                    entry.residual.weight = new_weight;
                    entry.provenance.insert(prov);
                }
                sum.provenance.insert(prov);
                Ok(EvalVal::RowSum(sum))
            }
            _ => Err(RowFactorDecline::UnsupportedOperation(expr_id)),
        }
    }

    fn eval_add_sub(
        &self,
        lhs: EvalVal,
        rhs: EvalVal,
        subtract: bool,
        expr_id: HirId,
        prov: TermProvenance,
    ) -> Result<EvalVal, RowFactorDecline> {
        match (lhs, rhs) {
            (EvalVal::Affine(l), EvalVal::Affine(r)) => {
                Ok(EvalVal::Affine(l.add_or_sub(&r, subtract, expr_id, prov, self.budget)?))
            }
            (EvalVal::RowSquaredSum(mut l_entries), EvalVal::RowSquaredSum(r_entries)) => {
                for mut entry in r_entries {
                    if subtract {
                        entry.residual.weight = match entry.residual.weight {
                            None => Some(RowWeightTerm::Constant(-1)),
                            Some(RowWeightTerm::Constant(c)) => Some(RowWeightTerm::Constant(
                                c.checked_neg()
                                    .ok_or(RowFactorDecline::CoefficientOverflow(expr_id))?,
                            )),
                            Some(RowWeightTerm::RowRead(_)) => {
                                return Err(RowFactorDecline::UnsupportedOperation(expr_id));
                            }
                        };
                    }
                    entry.provenance.insert(prov);
                    l_entries.push(entry);
                }
                if l_entries.len() > self.budget.max_terms {
                    return Err(RowFactorDecline::BudgetExceeded(NormalizeBudgetKind::Terms));
                }
                Ok(EvalVal::RowSquaredSum(l_entries))
            }
            (EvalVal::RowSquaredSum(mut entries), EvalVal::Affine(aff)) => {
                if let Some(c) = aff.as_constant() {
                    if c != 0 {
                        let signed_c = if subtract {
                            c.checked_neg()
                                .ok_or(RowFactorDecline::CoefficientOverflow(expr_id))?
                        } else {
                            c
                        };
                        let mut p = aff.provenance;
                        p.insert(prov);
                        entries.push(ResidualEntry {
                            residual: RowSquaredResidual {
                                weight: Some(RowWeightTerm::Constant(signed_c)),
                                constant_atoms: vec![RowAffineAtom { coeff: 1, source: RowAtomSource::Constant }],
                                axis_atoms: BTreeMap::new(),
                            },
                            provenance: p,
                        });
                    }
                    Ok(EvalVal::RowSquaredSum(entries))
                } else {
                    Err(RowFactorDecline::UnsupportedOperation(expr_id))
                }
            }
            (EvalVal::Affine(aff), EvalVal::RowSquaredSum(mut entries)) => {
                if let Some(c) = aff.as_constant() {
                    if subtract {
                        for entry in &mut entries {
                            entry.residual.weight = match &entry.residual.weight {
                                None => Some(RowWeightTerm::Constant(-1)),
                                Some(RowWeightTerm::Constant(w)) => Some(RowWeightTerm::Constant(
                                    w.checked_neg()
                                        .ok_or(RowFactorDecline::CoefficientOverflow(expr_id))?,
                                )),
                                Some(RowWeightTerm::RowRead(_)) => {
                                    return Err(RowFactorDecline::UnsupportedOperation(expr_id));
                                }
                            };
                        }
                    }
                    if c != 0 {
                        let mut p = aff.provenance;
                        p.insert(prov);
                        entries.push(ResidualEntry {
                            residual: RowSquaredResidual {
                                weight: Some(RowWeightTerm::Constant(c)),
                                constant_atoms: vec![RowAffineAtom { coeff: 1, source: RowAtomSource::Constant }],
                                axis_atoms: BTreeMap::new(),
                            },
                            provenance: p,
                        });
                    }
                    Ok(EvalVal::RowSquaredSum(entries))
                } else {
                    Err(RowFactorDecline::UnsupportedOperation(expr_id))
                }
            }
            (EvalVal::RowSum(mut sum), EvalVal::Affine(aff)) => {
                let Some(c) = aff.as_constant() else {
                    return Err(RowFactorDecline::UnsupportedOperation(expr_id));
                };
                let delta = if subtract {
                    c.checked_neg()
                        .ok_or(RowFactorDecline::CoefficientOverflow(expr_id))?
                } else {
                    c
                };
                sum.scalar_constant = sum
                    .scalar_constant
                    .checked_add(delta)
                    .ok_or(RowFactorDecline::CoefficientOverflow(expr_id))?;
                sum.provenance.extend(aff.provenance);
                sum.provenance.insert(prov);
                Ok(EvalVal::RowSum(sum))
            }
            (EvalVal::Affine(aff), EvalVal::RowSum(sum)) => {
                let Some(c) = aff.as_constant() else {
                    return Err(RowFactorDecline::UnsupportedOperation(expr_id));
                };
                let mut sum = if subtract {
                    match self.eval_neg(EvalVal::RowSum(sum), expr_id, prov)? {
                        EvalVal::RowSum(neg_sum) => neg_sum,
                        _ => return Err(RowFactorDecline::UnsupportedOperation(expr_id)),
                    }
                } else {
                    sum
                };
                sum.scalar_constant = sum
                    .scalar_constant
                    .checked_add(c)
                    .ok_or(RowFactorDecline::CoefficientOverflow(expr_id))?;
                sum.provenance.extend(aff.provenance);
                sum.provenance.insert(prov);
                Ok(EvalVal::RowSum(sum))
            }
            (EvalVal::RowSum(_), EvalVal::RowSum(_)) => Err(RowFactorDecline::UnsupportedReductionForm(expr_id)),
            _ => Err(RowFactorDecline::UnsupportedOperation(expr_id)),
        }
    }

    fn eval_mul(
        &self,
        lhs: EvalVal,
        rhs: EvalVal,
        lhs_id: HirId,
        rhs_id: HirId,
        expr_id: HirId,
        prov: TermProvenance,
    ) -> Result<EvalVal, RowFactorDecline> {
        match (lhs, rhs) {
            (EvalVal::Affine(l), EvalVal::Affine(r)) => {
                if let Some(lc) = l.as_constant() {
                    return Ok(EvalVal::Affine(r.scale(lc, expr_id, prov)?));
                }
                if let Some(rc) = r.as_constant() {
                    return Ok(EvalVal::Affine(l.scale(rc, expr_id, prov)?));
                }
                if self.active_row_var.is_none() {
                    return Err(RowFactorDecline::UnsupportedReductionForm(expr_id));
                }
                if l.is_same_affine(&r) {
                    let (residual, mut r_prov) = l.into_squared_residual(None);
                    r_prov.extend(r.provenance);
                    r_prov.insert(prov);
                    return Ok(EvalVal::RowSquaredSum(vec![ResidualEntry { residual, provenance: r_prov }]));
                }
                if l.is_negated_affine(&r, expr_id)? {
                    let (residual, mut r_prov) = l.into_squared_residual(Some(RowWeightTerm::Constant(-1)));
                    r_prov.extend(r.provenance);
                    r_prov.insert(prov);
                    return Ok(EvalVal::RowSquaredSum(vec![ResidualEntry { residual, provenance: r_prov }]));
                }
                Err(RowFactorDecline::UnsupportedOperation(expr_id))
            }
            (EvalVal::Affine(w_aff), EvalVal::RowSquaredSum(entries)) => {
                self.apply_weight(w_aff, entries, lhs_id, expr_id, prov)
            }
            (EvalVal::RowSquaredSum(entries), EvalVal::Affine(w_aff)) => {
                self.apply_weight(w_aff, entries, rhs_id, expr_id, prov)
            }
            (EvalVal::RowSquaredSum(_), EvalVal::RowSquaredSum(_)) => Err(RowFactorDecline::DegreeExceeded(expr_id)),
            _ => Err(RowFactorDecline::UnsupportedOperation(expr_id)),
        }
    }

    fn apply_weight(
        &self,
        w_aff: AffineExpr,
        mut entries: Vec<ResidualEntry>,
        weight_expr_id: HirId,
        mul_expr_id: HirId,
        prov: TermProvenance,
    ) -> Result<EvalVal, RowFactorDecline> {
        if !w_aff.is_axis_invariant() {
            return Err(RowFactorDecline::NonAxisInvariantWeight(weight_expr_id));
        }
        if let Some(c) = w_aff.as_constant() {
            if c == 0 {
                return Ok(EvalVal::RowSquaredSum(Vec::new()));
            }
            for entry in &mut entries {
                entry.residual.weight = match &entry.residual.weight {
                    None => (c != 1).then_some(RowWeightTerm::Constant(c)),
                    Some(RowWeightTerm::Constant(old_c)) => {
                        let prod = old_c
                            .checked_mul(c)
                            .ok_or(RowFactorDecline::CoefficientOverflow(mul_expr_id))?;
                        (prod != 1).then_some(RowWeightTerm::Constant(prod))
                    }
                    Some(RowWeightTerm::RowRead(_)) if c == 1 => entry.residual.weight.clone(),
                    Some(RowWeightTerm::RowRead(_)) => {
                        return Err(RowFactorDecline::UnsupportedOperation(mul_expr_id));
                    }
                };
                entry.provenance.extend(w_aff.provenance.iter().copied());
                entry.provenance.insert(prov);
            }
            return Ok(EvalVal::RowSquaredSum(entries));
        }
        if let Some(read) = w_aff.as_single_unit_row_read() {
            for entry in &mut entries {
                entry.residual.weight = match &entry.residual.weight {
                    None | Some(RowWeightTerm::Constant(1)) => Some(RowWeightTerm::RowRead(read.clone())),
                    Some(_) => return Err(RowFactorDecline::UnsupportedOperation(mul_expr_id)),
                };
                entry.provenance.extend(w_aff.provenance.iter().copied());
                entry.provenance.insert(prov);
            }
            return Ok(EvalVal::RowSquaredSum(entries));
        }
        Err(RowFactorDecline::UnsupportedOperation(weight_expr_id))
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_index(
        &mut self,
        expr: &HirExpression,
        base: &HirExpression,
        idx: &HirExpression,
        scope: &mut ScopeStack,
        helper_callee: Option<DefId>,
        call_depth: usize,
        expr_depth: usize,
        prov: TermProvenance,
    ) -> Result<EvalVal, RowFactorDecline> {
        let tensor_def_id = self.resolve_tensor_base(base, scope)?;
        let Some(components) = extract_index_components(idx) else {
            return Err(RowFactorDecline::UnsupportedOperation(idx.id));
        };

        let mut all_axes = BTreeSet::new();
        for comp in &components {
            self.collect_index_axes(comp, scope, expr_depth, &mut all_axes)?;
        }
        if all_axes.len() > 1 {
            return Err(RowFactorDecline::MultiAxisReadNotAdmitted {
                expr_id: expr.id,
                axes: all_axes.into_iter().collect(),
            });
        }

        let Some(row_var) = self.active_row_var else {
            return Err(RowFactorDecline::MissingRowIndex(expr.id));
        };

        let mut row_dims = Vec::new();
        for (dim, comp) in components.iter().enumerate() {
            if self.is_bare_row_var(comp, row_var, scope) {
                row_dims.push(dim);
            }
        }
        if row_dims.len() != 1 {
            return Err(RowFactorDecline::MissingRowIndex(expr.id));
        }
        let row_dim = row_dims[0];
        let rank = components.len();

        let axis_slot = match rank {
            1 => None,
            2 => {
                let axis_dim = 1 - row_dim;
                let axis_comp = components[axis_dim];
                let axis_val = self.eval_expr(axis_comp, scope, helper_callee, call_depth, expr_depth)?;
                let slot = match axis_val {
                    EvalVal::CoordPos { axis_index, axis_def_id } => RowAxisSlot {
                        dim: axis_dim,
                        axis_index,
                        axis_def_id,
                        mode: RowAxisIndexMode::CoordinatePosition,
                    },
                    EvalVal::Affine(ref aff) => {
                        let Some((axis_index, axis_def_id)) = aff.as_single_unit_axis_value() else {
                            return Err(RowFactorDecline::UnsupportedOperation(expr.id));
                        };
                        RowAxisSlot { dim: axis_dim, axis_index, axis_def_id, mode: RowAxisIndexMode::AxisValue }
                    }
                    _ => return Err(RowFactorDecline::UnsupportedOperation(expr.id)),
                };
                Some(slot)
            }
            _ => return Err(RowFactorDecline::UnsupportedOperation(expr.id)),
        };

        let read = RowTensorRead { expr_id: expr.id, tensor_def_id, row_dim, axis_slot, rank };
        Ok(EvalVal::Affine(AffineExpr::row_read(read, prov)))
    }

    fn resolve_tensor_base(&self, mut base: &HirExpression, scope: &ScopeStack) -> Result<DefId, RowFactorDecline> {
        loop {
            if let Some(ty) = base.ty
                && matches!(self.types.peel_access_marker(ty).0, Some(AccessMarker::Mut | AccessMarker::Own))
            {
                return Err(RowFactorDecline::UnsafeConversionOrType(base.id));
            }
            match &base.kind {
                HirExpressionKind::Marked { marker: HirArgMarker::Mut | HirArgMarker::Own, .. } => {
                    return Err(RowFactorDecline::UnsafeConversionOrType(base.id));
                }
                HirExpressionKind::Marked { expr: inner, .. } => {
                    base = inner;
                }
                HirExpressionKind::Path(def_id) => match scope.lookup(*def_id) {
                    Some(EvalVal::CapturedTensor(t_id)) => return Ok(*t_id),
                    Some(_) => return Err(RowFactorDecline::UnsupportedOperation(base.id)),
                    None => return Ok(*def_id),
                },
                _ => return Err(RowFactorDecline::UnsupportedOperation(base.id)),
            }
        }
    }

    fn is_bare_row_var(&self, mut expr: &HirExpression, row_var: DefId, scope: &ScopeStack) -> bool {
        loop {
            match &expr.kind {
                HirExpressionKind::Widen { operand, .. }
                | HirExpressionKind::Ascribe { source: operand, entries: None, .. } => {
                    expr = operand;
                }
                HirExpressionKind::Marked { marker, expr: operand }
                    if !matches!(marker, HirArgMarker::Mut | HirArgMarker::Own) =>
                {
                    expr = operand;
                }
                HirExpressionKind::Conversion { source, route: None, recovery: None, .. } => {
                    expr = source;
                }
                HirExpressionKind::Path(def_id) => {
                    return *def_id == row_var
                        || matches!(scope.lookup(*def_id), Some(EvalVal::RowVar(r)) if *r == row_var);
                }
                _ => return false,
            }
        }
    }

    fn collect_index_axes(
        &mut self,
        expr: &HirExpression,
        scope: &ScopeStack,
        expr_depth: usize,
        out: &mut BTreeSet<usize>,
    ) -> Result<(), RowFactorDecline> {
        let next = expr_depth + 1;
        self.count_node(next)?;
        match &expr.kind {
            HirExpressionKind::Literal(_) | HirExpressionKind::Empty => Ok(()),
            HirExpressionKind::Path(def_id) => match scope.lookup(*def_id) {
                Some(EvalVal::CoordPos { axis_index, .. }) => {
                    out.insert(*axis_index);
                    Ok(())
                }
                Some(EvalVal::Affine(aff)) => {
                    out.extend(aff.axis_deps());
                    Ok(())
                }
                Some(EvalVal::Point) => {
                    out.extend(0..self.candidate.axes.len());
                    Ok(())
                }
                Some(EvalVal::RowVar(_)) | Some(EvalVal::CapturedTensor(_)) | None => Ok(()),
                Some(EvalVal::RowSquaredSum(_)) | Some(EvalVal::RowSum(_)) => {
                    Err(RowFactorDecline::UnsupportedOperation(expr.id))
                }
            },
            HirExpressionKind::Field(object, name) => {
                if let HirExpressionKind::Path(obj_id) = object.kind
                    && matches!(scope.lookup(obj_id), Some(EvalVal::Point))
                    && let Some(axis_def) = self
                        .spec
                        .axes
                        .iter()
                        .find(|axis| axis.name == *name)
                        .map(|axis| axis.def_id)
                    && let Some(axis_index) = self
                        .candidate
                        .axes
                        .iter()
                        .position(|axis| axis.def_id == axis_def)
                {
                    out.insert(axis_index);
                    return Ok(());
                }
                self.collect_index_axes(object, scope, next, out)
            }
            HirExpressionKind::Marked { marker, expr: inner } => {
                if matches!(marker, HirArgMarker::Mut | HirArgMarker::Own) {
                    return Err(RowFactorDecline::UnsafeConversionOrType(expr.id));
                }
                self.collect_index_axes(inner, scope, next, out)
            }
            HirExpressionKind::Conversion { source: inner, route, recovery, .. } => {
                if route.is_some() || recovery.is_some() {
                    return Err(RowFactorDecline::UnsafeConversionOrType(expr.id));
                }
                self.collect_index_axes(inner, scope, next, out)
            }
            HirExpressionKind::Unary(_, inner)
            | HirExpressionKind::Widen { operand: inner, .. }
            | HirExpressionKind::Ascribe { source: inner, entries: None, .. } => {
                self.collect_index_axes(inner, scope, next, out)
            }
            HirExpressionKind::Binary(_, lhs, rhs) => {
                self.collect_index_axes(lhs, scope, next, out)?;
                self.collect_index_axes(rhs, scope, next, out)
            }
            HirExpressionKind::Index(base, inner_idx) => {
                self.collect_index_axes(base, scope, next, out)?;
                if let Some(comps) = extract_index_components(inner_idx) {
                    for c in comps {
                        self.collect_index_axes(c, scope, next, out)?;
                    }
                    Ok(())
                } else {
                    self.collect_index_axes(inner_idx, scope, next, out)
                }
            }
            HirExpressionKind::Tuple(elems, _) => {
                for e in elems {
                    self.collect_index_axes(e, scope, next, out)?;
                }
                Ok(())
            }
            _ => Err(RowFactorDecline::UnsupportedOperation(expr.id)),
        }
    }

    fn eval_inner_reduction(
        &mut self,
        expr: &HirExpression,
        scope: &mut ScopeStack,
        helper_callee: Option<DefId>,
        call_depth: usize,
        expr_depth: usize,
        prov: TermProvenance,
    ) -> Result<EvalVal, RowFactorDecline> {
        let HirExpressionKind::Reduction {
            op,
            source,
            lockstep,
            coordinates,
            walk_coordinates,
            group,
            filum,
            binding,
            filter,
            body,
            identity,
            mutable,
            prelude,
            raw_binding,
        } = &expr.kind
        else {
            return Err(RowFactorDecline::UnsupportedReductionForm(expr.id));
        };

        if self.active_row_var.is_some() {
            return Err(RowFactorDecline::UnsupportedReductionForm(expr.id));
        }
        if *op != HirReductionOp::Sum
            || group.is_some()
            || filum.is_some()
            || !lockstep.is_empty()
            || !coordinates.is_empty()
            || !walk_coordinates.is_empty()
            || filter.is_some()
            || identity.is_some()
            || *mutable
            || !prelude.is_empty()
            || raw_binding.is_some()
        {
            return Err(RowFactorDecline::UnsupportedReductionForm(expr.id));
        }

        let Some((row_var, _)) = binding else {
            return Err(RowFactorDecline::UnsupportedReductionForm(expr.id));
        };
        let Some(inner_body) = body.as_ref() else {
            return Err(RowFactorDecline::UnsupportedReductionForm(expr.id));
        };
        if body_has_effects(inner_body, None) {
            return Err(RowFactorDecline::UnsupportedReductionForm(expr.id));
        }

        let row_extent = self.extract_row_extent(source, scope, expr_depth)?;

        self.active_row_var = Some(*row_var);
        scope.push();
        scope.bind(*row_var, EvalVal::RowVar(*row_var));
        let body_res = self.eval_body(inner_body, scope, helper_callee, call_depth);
        scope.pop();
        self.active_row_var = None;

        let body_val = body_res?;
        let mut residuals = match body_val {
            EvalVal::RowSquaredSum(entries) => entries,
            EvalVal::Affine(aff) if aff.is_zero() => Vec::new(),
            EvalVal::Affine(aff) => {
                let Some(c) = aff.as_constant() else {
                    return Err(RowFactorDecline::UnsupportedOperation(expr.id));
                };
                if c == 0 {
                    Vec::new()
                } else {
                    let mut p = aff.provenance;
                    p.insert(prov);
                    vec![ResidualEntry {
                        residual: RowSquaredResidual {
                            weight: Some(RowWeightTerm::Constant(c)),
                            constant_atoms: vec![RowAffineAtom { coeff: 1, source: RowAtomSource::Constant }],
                            axis_atoms: BTreeMap::new(),
                        },
                        provenance: p,
                    }]
                }
            }
            _ => return Err(RowFactorDecline::UnsupportedOperation(expr.id)),
        };

        if residuals.len() > self.budget.max_terms {
            return Err(RowFactorDecline::BudgetExceeded(NormalizeBudgetKind::Terms));
        }
        let mut all_prov = BTreeSet::from([prov]);
        for entry in &mut residuals {
            entry.provenance.insert(prov);
            all_prov.extend(entry.provenance.iter().copied());
        }

        Ok(EvalVal::RowSum(RowSumBuilder {
            row_var: *row_var,
            row_extent,
            scalar_constant: 0,
            residuals,
            provenance: all_prov,
        }))
    }

    fn extract_row_extent(
        &mut self,
        source: &HirExpression,
        scope: &mut ScopeStack,
        expr_depth: usize,
    ) -> Result<RowExtentSpec, RowFactorDecline> {
        let HirExpressionKind::Range { start, end, step, descending, kind, step_fact, .. } = &source.kind else {
            return Err(RowFactorDecline::UnsupportedReductionForm(source.id));
        };
        if *descending || *step_fact == HirRangeStepFact::KnownNonpositive {
            return Err(RowFactorDecline::UnsupportedReductionForm(source.id));
        }
        if let Some(step_expr) = step
            && extract_const_int(step_expr) != Some(1)
        {
            return Err(RowFactorDecline::UnsupportedReductionForm(source.id));
        }
        if extract_const_int(start) != Some(0) {
            return Err(RowFactorDecline::UnsupportedReductionForm(source.id));
        }

        if let Some(end_val) = extract_const_int(end) {
            let count = match kind {
                HirRangeKind::Exclusive => {
                    if end_val <= 0 {
                        0
                    } else {
                        u64::try_from(end_val).map_err(|_| RowFactorDecline::CoefficientOverflow(end.id))?
                    }
                }
                HirRangeKind::Inclusive => {
                    if end_val < 0 {
                        0
                    } else {
                        let plus_one = end_val
                            .checked_add(1)
                            .ok_or(RowFactorDecline::CoefficientOverflow(end.id))?;
                        u64::try_from(plus_one).map_err(|_| RowFactorDecline::CoefficientOverflow(end.id))?
                    }
                }
            };
            return Ok(RowExtentSpec::Static(count));
        }

        if *kind != HirRangeKind::Exclusive {
            return Err(RowFactorDecline::UnsupportedReductionForm(source.id));
        }
        let mut end_axes = BTreeSet::new();
        self.collect_index_axes(end, scope, expr_depth + 1, &mut end_axes)?;
        if !end_axes.is_empty() {
            return Err(RowFactorDecline::UnsupportedReductionForm(source.id));
        }
        if let Some(ty) = end.ty {
            check_type_admitted(self.types, ty, end.id, false, false)?;
        }
        Ok(RowExtentSpec::Dynamic { source_expr_id: end.id })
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
    ) -> Result<EvalVal, RowFactorDecline> {
        if !generics.is_empty() || !args.is_empty() || err_conv.is_some() {
            return Err(RowFactorDecline::UnsupportedOperation(call_expr_id));
        }
        let HirExpressionKind::Path(recv_id) = receiver.kind else {
            return Err(RowFactorDecline::UnsupportedOperation(call_expr_id));
        };
        if !matches!(scope.lookup(recv_id), Some(EvalVal::Point)) {
            return Err(RowFactorDecline::UnsupportedOperation(call_expr_id));
        }
        let Some(method_spec) = self.spec.method(name) else {
            return Err(RowFactorDecline::DependencyDeclined(DependencyDecline::UnknownCall(None)));
        };
        let Some(space_method) = self.frozen.space_method(method_spec.def_id) else {
            return Err(RowFactorDecline::DependencyDeclined(DependencyDecline::UnknownCall(Some(
                method_spec.def_id,
            ))));
        };
        if self.active_callees.contains(&method_spec.def_id) {
            return Err(RowFactorDecline::DependencyDeclined(DependencyDecline::CyclicCall(
                method_spec.def_id,
            )));
        }
        let next_call_depth = call_depth + 1;
        if next_call_depth > self.budget.max_call_depth {
            return Err(RowFactorDecline::BudgetExceeded(NormalizeBudgetKind::CallDepth));
        }
        let mut method_root = FxHashMap::default();
        let prov = TermProvenance { expr_id: call_expr_id, helper_callee: Some(method_spec.def_id) };
        for axis in &self.candidate.axes {
            method_root.insert(
                axis.def_id,
                EvalVal::Affine(AffineExpr::axis_value(axis.axis_index, axis.def_id, prov)),
            );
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
    ) -> Result<EvalVal, RowFactorDecline> {
        let HirExpressionKind::Path(callee_def) = callee_expr.kind else {
            return Err(RowFactorDecline::DependencyDeclined(DependencyDecline::UnknownCall(None)));
        };
        if !generics.is_empty() || scope.lookup(callee_def).is_some() {
            return Err(RowFactorDecline::DependencyDeclined(DependencyDecline::UnknownCall(Some(
                callee_def,
            ))));
        }
        let Some(function) = self.frozen.local_function(callee_def) else {
            return Err(RowFactorDecline::DependencyDeclined(DependencyDecline::UnknownCall(Some(
                callee_def,
            ))));
        };
        if err_conv.is_some() {
            return Err(RowFactorDecline::DependencyDeclined(DependencyDecline::EffectfulHelper(
                callee_def,
            )));
        }
        let fn_body = validate_pure_single_return_helper(callee_def, function, args)?;

        let mut arg_vals = Vec::with_capacity(args.len());
        for arg in args {
            arg_vals.push(self.eval_expr(&arg.expr, scope, helper_callee, call_depth, expr_depth)?);
        }

        if self.active_callees.contains(&callee_def) {
            return Err(RowFactorDecline::DependencyDeclined(DependencyDecline::CyclicCall(callee_def)));
        }
        let next_call_depth = call_depth + 1;
        if next_call_depth > self.budget.max_call_depth {
            return Err(RowFactorDecline::BudgetExceeded(NormalizeBudgetKind::CallDepth));
        }

        let mut helper_root = FxHashMap::default();
        for (param, arg_val) in function.params.iter().zip(arg_vals) {
            check_type_admitted(self.types, param.ty, call_expr_id, false, true)?;
            helper_root.insert(param.def_id, arg_val);
        }
        let mut helper_scope = ScopeStack::new(helper_root);
        self.active_callees.push(callee_def);
        let result = self.eval_body(fn_body, &mut helper_scope, Some(callee_def), next_call_depth);
        self.active_callees.pop();
        result
    }
}

fn build_row_factor_plan(
    candidate: &SpaceExtremumCandidate,
    builder: RowSumBuilder,
    budget: NormalizeBudget,
) -> Result<RowFactorPlan, RowFactorDecline> {
    let mut tensor_ids = BTreeSet::new();
    let mut unary_axes = BTreeSet::new();
    let mut pair_set = BTreeSet::new();

    let mut const_residual_indices = Vec::new();
    let mut const_prov = BTreeSet::new();
    let mut unary_residual_indices: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut unary_prov: BTreeMap<usize, BTreeSet<TermProvenance>> = BTreeMap::new();
    let mut pair_residual_indices: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    let mut pair_prov: BTreeMap<(usize, usize), BTreeSet<TermProvenance>> = BTreeMap::new();

    let mut residuals = Vec::with_capacity(builder.residuals.len());
    let mut all_prov = builder.provenance;

    for (res_idx, entry) in builder.residuals.into_iter().enumerate() {
        let res = entry.residual;
        all_prov.extend(entry.provenance.iter().copied());

        if let Some(RowWeightTerm::RowRead(read)) = &res.weight {
            tensor_ids.insert(read.tensor_def_id.0);
        }
        if !res.constant_atoms.is_empty() {
            const_residual_indices.push(res_idx);
            const_prov.extend(entry.provenance.iter().copied());
            for atom in &res.constant_atoms {
                if let RowAtomSource::RowOnlyRead(read) = &atom.source {
                    tensor_ids.insert(read.tensor_def_id.0);
                }
            }
        }

        let axes: Vec<usize> = res.axis_atoms.keys().copied().collect();
        for &axis_index in &axes {
            unary_axes.insert(axis_index);
            unary_residual_indices
                .entry(axis_index)
                .or_default()
                .push(res_idx);
            unary_prov
                .entry(axis_index)
                .or_default()
                .extend(entry.provenance.iter().copied());
            if let Some(atoms) = res.axis_atoms.get(&axis_index) {
                for atom in atoms {
                    if let RowAtomSource::AxisRead(read) = &atom.source {
                        tensor_ids.insert(read.tensor_def_id.0);
                    }
                }
            }
        }

        for idx_l in 0..axes.len() {
            let left = axes[idx_l];
            for &right in axes.iter().skip(idx_l + 1) {
                pair_set.insert((left, right));
                pair_residual_indices
                    .entry((left, right))
                    .or_default()
                    .push(res_idx);
                pair_prov
                    .entry((left, right))
                    .or_default()
                    .extend(entry.provenance.iter().copied());
            }
        }

        residuals.push(res);
    }

    let factor_count = 1 + unary_axes.len() + pair_set.len();
    if factor_count > budget.max_factors {
        return Err(RowFactorDecline::BudgetExceeded(NormalizeBudgetKind::Factors));
    }

    let present_unary_axes: Vec<usize> = unary_axes.into_iter().collect();
    let present_pairs: Vec<(usize, usize)> = pair_set.into_iter().collect();

    let mut unary_recipes = BTreeMap::new();
    for &axis_index in &present_unary_axes {
        let Some(axis) = candidate.axes.get(axis_index) else {
            return Err(RowFactorDecline::UnsupportedOperation(candidate.expr_id));
        };
        unary_recipes.insert(
            axis_index,
            UnaryFactorRecipe {
                axis_index,
                axis_def_id: axis.def_id,
                residual_indices: unary_residual_indices
                    .remove(&axis_index)
                    .unwrap_or_default(),
                provenance: unary_prov
                    .remove(&axis_index)
                    .map(|p| p.into_iter().collect())
                    .unwrap_or_default(),
            },
        );
    }

    let mut pair_recipes = BTreeMap::new();
    for &(left_axis, right_axis) in &present_pairs {
        let Some(left) = candidate.axes.get(left_axis) else {
            return Err(RowFactorDecline::UnsupportedOperation(candidate.expr_id));
        };
        let Some(right) = candidate.axes.get(right_axis) else {
            return Err(RowFactorDecline::UnsupportedOperation(candidate.expr_id));
        };
        pair_recipes.insert(
            (left_axis, right_axis),
            PairFactorRecipe {
                left_axis,
                right_axis,
                left_axis_def_id: left.def_id,
                right_axis_def_id: right.def_id,
                residual_indices: pair_residual_indices
                    .remove(&(left_axis, right_axis))
                    .unwrap_or_default(),
                provenance: pair_prov
                    .remove(&(left_axis, right_axis))
                    .map(|p| p.into_iter().collect())
                    .unwrap_or_default(),
            },
        );
    }

    if builder.scalar_constant != 0 {
        const_prov.extend(all_prov.iter().copied());
    }

    Ok(RowFactorPlan {
        row_var: builder.row_var,
        row_extent: builder.row_extent,
        captured_tensors: tensor_ids.into_iter().map(DefId).collect(),
        residuals,
        present_unary_axes,
        present_pairs,
        constant_recipe: ConstantFactorRecipe {
            scalar_constant: builder.scalar_constant,
            residual_indices: const_residual_indices,
            provenance: const_prov.into_iter().collect(),
        },
        unary_recipes,
        pair_recipes,
        provenance: all_prov.into_iter().collect(),
    })
}

/// Extract a symbolic row-factor plan from an eligible whole-space extremum reduction body.
///
/// Strictly pure and read-only: declines cleanly without producing partial output.
///
/// # Errors
/// Returns [`RowFactorDecline`] when safety was declined, multi-axis tensor reads appear, row
/// weights depend on space axes, floating-point or unsafe arithmetic appears, degree exceeds 2,
/// budgets are exceeded, or no admissible row sum is present.
pub(crate) fn extract_row_factor_plan(
    candidate: &SpaceExtremumCandidate,
    spec: &SpaceDomainSpec,
    safety: &SpaceSafetyReport,
    body: &HirBlock,
    types: &TypeTable,
    frozen: &FrozenDeclarationMaps<'_>,
    budget: NormalizeBudget,
) -> Result<RowFactorPlan, RowFactorDecline> {
    if !safety.can_reuse_under_mask() {
        let reason = match &safety.legality {
            ReuseLegality::Declined { reason, .. } => reason.clone(),
            _ => SafetyDeclineReason::UnsupportedExpression,
        };
        return Err(RowFactorDecline::SafetyNotAdmitted(reason));
    }

    match candidate.arithmetic_policy.term_policy {
        NumericArithmeticPolicy::Float { .. }
        | NumericArithmeticPolicy::ExactSignedInt {
            policy: Some(IntPolicy::Wrapping | IntPolicy::Saturating), ..
        }
        | NumericArithmeticPolicy::ExactUnsignedInt {
            policy: Some(IntPolicy::Wrapping | IntPolicy::Saturating), ..
        }
        | NumericArithmeticPolicy::ExactSignedInt { ranged: true, .. }
        | NumericArithmeticPolicy::ExactUnsignedInt { ranged: true, .. } => {
            return Err(RowFactorDecline::UnsafeConversionOrType(candidate.expr_id));
        }
        NumericArithmeticPolicy::ExactSignedInt { .. }
        | NumericArithmeticPolicy::ExactUnsignedInt { .. }
        | NumericArithmeticPolicy::UnboundedInt => {}
        NumericArithmeticPolicy::ExactRational | NumericArithmeticPolicy::Other(_) => {
            return Err(RowFactorDecline::UnsupportedOperation(candidate.expr_id));
        }
    }
    check_type_admitted(types, candidate.term_ty, candidate.expr_id, false, false)?;

    let mut root = FxHashMap::default();
    root.insert(candidate.binders.point_binding, EvalVal::Point);
    for (axis_index, coord) in candidate.binders.coordinate_bindings.iter().enumerate() {
        if let Some(coord_def) = coord {
            let Some(axis) = candidate.axes.get(axis_index) else {
                return Err(RowFactorDecline::UnsupportedOperation(candidate.expr_id));
            };
            root.insert(*coord_def, EvalVal::CoordPos { axis_index, axis_def_id: axis.def_id });
        }
    }
    let root_prov = TermProvenance { expr_id: candidate.expr_id, helper_callee: None };
    for binding in &candidate.binders.destructured_axes {
        if binding.axis_index >= candidate.axes.len() {
            return Err(RowFactorDecline::UnsupportedOperation(candidate.expr_id));
        }
        root.insert(
            binding.local_def_id,
            EvalVal::Affine(AffineExpr::axis_value(binding.axis_index, binding.axis_def_id, root_prov)),
        );
    }

    let mut scope = ScopeStack::new(root);
    let mut extractor = RowFactorExtractor::new(candidate, spec, types, frozen, budget);
    let val = extractor.eval_body(body, &mut scope, None, 0)?;

    match val {
        EvalVal::RowSum(sum_builder) => build_row_factor_plan(candidate, sum_builder, budget),
        _ => Err(RowFactorDecline::UnsupportedReductionForm(candidate.expr_id)),
    }
}

impl FunctionBuilder<'_> {
    /// Read-only row-factor extraction entry point for an eligible whole-space extremum.
    ///
    /// Never mutates builder state or `self.errors`.
    ///
    /// # Errors
    /// Returns [`RowFactorDecline`] when extraction declines or the space domain/body is missing.
    #[allow(dead_code)] // Consumed by Phase 3 table preparation and tests.
    pub(in crate::lower) fn extract_space_extremum_row_factors(
        &self,
        candidate: &SpaceExtremumCandidate,
        reduction: ReductionExpr<'_>,
        safety: &SpaceSafetyReport,
        budget: NormalizeBudget,
    ) -> Result<RowFactorPlan, RowFactorDecline> {
        let Some(spec) = self.types.space_domain(candidate.space_def_id) else {
            return Err(RowFactorDecline::UnsupportedOperation(candidate.expr_id));
        };
        let Some(body) = reduction.body else {
            return Err(RowFactorDecline::MissingReturnTerm);
        };
        extract_row_factor_plan(candidate, spec, safety, body, self.types, self.context.frozen.as_ref(), budget)
    }
}
