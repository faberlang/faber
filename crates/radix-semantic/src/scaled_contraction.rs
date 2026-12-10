//! Validation of a lazy block-scaled contraction operand for `⋅`.
//!
//! A scaled operand is `w.scaled(scales[, biases])`: `w: tensor<Q, [N, K]>`,
//! `scales: tensor<S, [N, G]>` and optional `biases: tensor<S, [N, G]>`. Its
//! surface type is `tensor<S, [N, K]>`, a lazy view like `⊺` that never
//! materializes a dequantized `[N, K]` buffer. The logical weight at `[n, k]`
//! is `(w ↠ S) * scales[n, g] + biases[n, g]` with `g = k / group_width` for
//! equal contiguous groups along physical axis 1 (`K`).
//!
//! This module is type-driven and diagnostic-free, like [`crate::dot4`]: it
//! classifies typed operands and returns the validated evidence or the reason
//! the contraction is refused. It is not source-visible; callers lower the
//! verdict into identified diagnostics. Divisibility `K % G == 0` is proven by
//! literal extents or by a dominating size-parameter product equality
//! ([`GroupFacts`]); an unproven or disproven obligation is refused, never
//! assumed from a successful ordinary matmul shape check.

use radix_types::{IndexExpr, IndexId, NumericWidth, Primitive, Type, TypeId, TypeTable};

use crate::tensor_type_directed::CountTerm;

pub use radix_types::scaled_contraction::{
    AxisSize, GroupWidth, ScaledContraction, ScaledEvidence, ScaledOperand, ScaledOrientation,
};

fn axis_size(types: &TypeTable, axis: IndexId) -> Option<AxisSize> {
    match types.get_index(axis) {
        IndexExpr::Literal(value) => Some(AxisSize::Literal(*value)),
        IndexExpr::Param(symbol) => Some(AxisSize::Parameter(*symbol)),
        _ => None,
    }
}

fn axis_count_term(axis: AxisSize) -> CountTerm {
    match axis {
        AxisSize::Literal(value) => CountTerm {
            coefficient: value,
            factors: Vec::new(),
        },
        AxisSize::Parameter(symbol) => CountTerm {
            coefficient: 1,
            factors: vec![symbol],
        },
    }
}

/// Why a scaled contraction is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScaledContractionError {
    /// The weights are not a rank-two tensor.
    WeightsRank,
    /// The weights' element is not a sized numeric (`i8`, `u8`, `i4`, `f8`, ...).
    WeightsElement,
    /// The scales are not a rank-two tensor.
    ScalesRank,
    /// The scales' element is not a float.
    ScaleElement,
    /// Scales' rows differ from the weights' physical `N`.
    ScaleRows,
    /// The group axis is not a literal `G > 0`.
    ZeroGroups,
    /// The biases are not a rank-two tensor.
    BiasRank,
    /// The biases' element differs from the scales'.
    BiasElement,
    /// The biases' rows or groups differ from the scales'.
    BiasShape,
    /// The peer operand is not a rank-one or rank-two tensor.
    PeerRank,
    /// The peer's contracting extent is not the weights' physical extent.
    ContractExtent,
    /// A literal `K` that is not a multiple of `G`.
    NotDivisible,
    /// Neither literal extents nor a dominating fact proves `K % G == 0`.
    Unresolved,
}

impl ScaledContractionError {
    /// The identified diagnostic a caller reports for this refusal. Every
    /// refusal is a distinct error code; messages live in the locale packs.
    pub fn diagnostic(self) -> radix_diagnostics::DiagnosticId {
        use radix_diagnostics::DiagnosticId as D;
        match self {
            Self::WeightsRank => D::ScaledWeightsRank,
            Self::WeightsElement => D::ScaledWeightsElement,
            Self::ScalesRank => D::ScaledScalesRank,
            Self::ScaleElement => D::ScaledScaleElement,
            Self::ScaleRows => D::ScaledScaleRows,
            Self::ZeroGroups => D::ScaledZeroGroups,
            Self::BiasRank => D::ScaledBiasRank,
            Self::BiasElement => D::ScaledBiasElement,
            Self::BiasShape => D::ScaledBiasShape,
            Self::PeerRank => D::ScaledPeerRank,
            Self::ContractExtent => D::ScaledContractExtent,
            Self::NotDivisible => D::ScaledNotDivisible,
            Self::Unresolved => D::ScaledUnresolved,
        }
    }
}

/// Dominating size-parameter product equalities, as a dominating `adfirma` seeds.
///
/// A fact `K == G * w` proves `K % G == 0` and yields `w` as the group width.
pub trait GroupFacts {
    /// The quotient term of a recorded `k == g * quotient` equality, if any.
    fn proves_multiple_of(&self, k: &CountTerm, g: &CountTerm) -> Option<CountTerm>;
}

/// No dominating evidence: only literal extents prove divisibility.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoFacts;

impl GroupFacts for NoFacts {
    fn proves_multiple_of(&self, _: &CountTerm, _: &CountTerm) -> Option<CountTerm> {
        None
    }
}

/// The element and axis indices of a tensor (or a rank-one vector carrier).
fn axes(types: &TypeTable, ty: TypeId) -> Option<(TypeId, Vec<IndexId>)> {
    match types.get(ty) {
        Type::Tensor(element, shape) => Some((
            *element,
            match types.get_index(*shape) {
                IndexExpr::Tuple(axes) => axes.clone(),
                _ => vec![*shape],
            },
        )),
        Type::Vector(element, width) => Some((*element, vec![*width])),
        _ => None,
    }
}

fn rank_two(types: &TypeTable, ty: TypeId) -> Option<(TypeId, IndexId, IndexId)> {
    let (element, axes) = axes(types, ty)?;
    let [outer, inner] = axes.as_slice() else {
        return None;
    };
    Some((element, *outer, *inner))
}

fn sized(types: &TypeTable, ty: TypeId) -> Option<(Primitive, NumericWidth)> {
    match types.get(ty) {
        Type::SizedNumeric(prim, width) => Some((*prim, *width)),
        _ => None,
    }
}

/// Whether `term` equals `g * quotient` for a size-parameter quotient.
pub(crate) fn quotient_of(term: &CountTerm, g: &CountTerm) -> Option<CountTerm> {
    if g.coefficient == 0 || term.coefficient % g.coefficient != 0 {
        return None;
    }
    let mut remaining = term.factors.clone();
    for factor in &g.factors {
        let position = remaining.iter().position(|f| f == factor)?;
        remaining.remove(position);
    }
    remaining.sort_by_key(|symbol| symbol.0);
    Some(CountTerm {
        coefficient: term.coefficient / g.coefficient,
        factors: remaining,
    })
}

/// The operand-only geometry a `scaled` view carries before it meets a peer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ScaledOperandEvidence {
    /// The logical element `S` shared by the scales and optional biases.
    pub element: TypeId,
    /// The weights' physical axis indices `[N, K]`.
    pub axes: [IndexId; 2],
    /// The group count `G > 0`.
    pub groups: u64,
}

/// Validate the typed operands of a lazy scaled view on their own: rank-two
/// integer or narrow-float weights, float scales sharing the weight rows with
/// a literal `G > 0`, and optional biases of the scales' element and shape.
/// The peer extent and `K % G == 0` are checked by
/// [`validate_scaled_contraction`] once `⋅` supplies the peer.
pub fn validate_scaled_operand(
    types: &TypeTable,
    operand: ScaledOperand,
) -> Result<ScaledOperandEvidence, ScaledContractionError> {
    use ScaledContractionError as E;
    let (weights_elem, rows_id, contracted_id) =
        rank_two(types, operand.weights).ok_or(E::WeightsRank)?;
    sized(types, weights_elem).ok_or(E::WeightsElement)?;
    let (scale_elem, scale_rows, scale_groups) =
        rank_two(types, operand.scales).ok_or(E::ScalesRank)?;
    if !matches!(sized(types, scale_elem), Some((Primitive::Float, _))) {
        return Err(E::ScaleElement);
    }
    let rows = axis_size(types, rows_id).ok_or(E::ContractExtent)?;
    if axis_size(types, scale_rows) != Some(rows) {
        return Err(E::ScaleRows);
    }
    let groups = match axis_size(types, scale_groups) {
        Some(AxisSize::Literal(groups)) if groups > 0 => groups,
        _ => return Err(E::ZeroGroups),
    };
    if let Some(biases) = operand.biases {
        let (bias_elem, bias_rows, bias_groups) = rank_two(types, biases).ok_or(E::BiasRank)?;
        if !types.equals(bias_elem, scale_elem) {
            return Err(E::BiasElement);
        }
        if axis_size(types, bias_rows) != Some(rows)
            || axis_size(types, bias_groups) != Some(AxisSize::Literal(groups))
        {
            return Err(E::BiasShape);
        }
    }
    Ok(ScaledOperandEvidence {
        element: scale_elem,
        axes: [rows_id, contracted_id],
        groups,
    })
}

/// Validate a scaled contraction operand against its peer operand.
///
/// Admits the scaled weights on either side of `⋅`, transposed or not, with
/// the peer's contracting extent equal to the weights' physical extent; the
/// scales and optional biases keep the weights' rows and share one literal
/// `G > 0`. `K % G == 0` must be proven by literal extents or by `facts`.
/// The returned evidence preserves the operand types and group
/// geometry; nothing here materializes the surface tensor.
pub fn validate_scaled_contraction(
    types: &TypeTable,
    operand: ScaledOperand,
    peer: TypeId,
    orientation: ScaledOrientation,
    facts: &dyn GroupFacts,
) -> Result<ScaledContraction, ScaledContractionError> {
    use ScaledContractionError as E;
    let operand_evidence = validate_scaled_operand(types, operand)?;
    let scale_elem = operand_evidence.element;
    let (rows_id, contracted_id) = (operand_evidence.axes[0], operand_evidence.axes[1]);
    let groups = operand_evidence.groups;
    let (_, peer_axes) = axes(types, peer).ok_or(E::PeerRank)?;
    let peer_contract = match peer_axes.as_slice() {
        [axis] => *axis,
        [first, last] => match orientation {
            ScaledOrientation::Left | ScaledOrientation::TransposedLeft => *first,
            ScaledOrientation::TransposedRight | ScaledOrientation::UntransposedRight => *last,
        },
        _ => return Err(E::PeerRank),
    };
    let wanted_id = if orientation.contracts_grouped_axis() {
        contracted_id
    } else {
        rows_id
    };
    let wanted = axis_size(types, wanted_id).ok_or(E::ContractExtent)?;
    if axis_size(types, peer_contract) != Some(wanted) {
        return Err(E::ContractExtent);
    }
    let rows = axis_size(types, rows_id).ok_or(E::ContractExtent)?;
    // Groups always follow physical axis 1 (`K`), whichever axis the peer contracts.
    let contracted = axis_size(types, contracted_id).ok_or(E::Unresolved)?;
    let group_term = CountTerm {
        coefficient: groups,
        factors: Vec::new(),
    };
    let group_width = match contracted {
        AxisSize::Literal(k) => {
            if k % groups != 0 {
                return Err(E::NotDivisible);
            }
            GroupWidth::Literal(k / groups)
        }
        AxisSize::Parameter(_) => GroupWidth::Quotient(
            facts
                .proves_multiple_of(&axis_count_term(contracted), &group_term)
                .ok_or(E::Unresolved)?,
        ),
    };
    Ok(ScaledContraction {
        operand,
        peer,
        element: scale_elem,
        orientation,
        evidence: ScaledEvidence {
            rows,
            contracted,
            groups,
            group_width,
        },
    })
}
