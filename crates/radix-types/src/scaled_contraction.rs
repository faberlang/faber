//! Shared type and shape evidence for the internal block-scaled contraction.

use radix_lexer::Symbol;
use serde::{Deserialize, Serialize};

use crate::TypeId;

/// Which side of `⋅` the scaled operand occupies, and whether it is transposed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScaledOrientation {
    /// `wf ⋅ peer`: `[N, K] ⋅ [K]` or `[N, K] ⋅ [K, P]`; axis 1 contracts.
    Left,
    /// `wf⊺ ⋅ peer`: `[N, K]⊺ ⋅ [N]` or `[N, K]⊺ ⋅ [N, P]`; axis 0 contracts.
    TransposedLeft,
    /// `peer ⋅ wf⊺`: `[M, K] ⋅ [N, K]⊺` or `[K] ⋅ [N, K]⊺`; axis 1 contracts.
    TransposedRight,
    /// `peer ⋅ wf`: `[M, N] ⋅ [N, K]` or `[N] ⋅ [N, K]`; axis 0 contracts.
    UntransposedRight,
}

impl ScaledOrientation {
    /// Whether the contraction reads the weights' physical axis 1 (`K`).
    pub fn contracts_grouped_axis(self) -> bool {
        matches!(self, Self::Left | Self::TransposedRight)
    }
}

/// The typed operands of a scaled contraction: weights, scales and optional biases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ScaledOperand {
    /// `tensor<Q, [N, K]>`: the stored weights, never a dequantized buffer.
    pub weights: TypeId,
    /// `tensor<S, [N, G]>`.
    pub scales: TypeId,
    /// `tensor<S, [N, G]>` with the scales' element, when present.
    pub biases: Option<TypeId>,
}

/// One physical axis extent as the validator reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AxisSize {
    Literal(u64),
    Parameter(Symbol),
}

/// The group width `K / G` once divisibility is proven.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GroupWidth {
    /// A literal quotient of two literal extents.
    Literal(u64),
    /// A dominating product equality `K == G * quotient` over size parameters.
    Quotient(CountTerm),
}

/// The validated physical-axis and group evidence of a scaled contraction.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ScaledEvidence {
    /// `N`: the physical weight-row axis shared by weights, scales and biases.
    pub rows: AxisSize,
    /// `K`: the weights' physical grouped axis 1, even when axis 0 contracts.
    pub contracted: AxisSize,
    /// `G > 0`: the group axis, a literal.
    pub groups: u64,
    /// `K / G`. At valid physical weight coordinates `[n, k]`, the contiguous
    /// block selects `scales[n, k / group_width]` and the corresponding bias.
    pub group_width: GroupWidth,
}

/// A validated scaled contraction: the preserved operands plus their evidence.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ScaledContraction {
    pub operand: ScaledOperand,
    /// Type of the ordinary peer checked against the selected contraction axis.
    pub peer: TypeId,
    /// The logical operand is `tensor<S, [N, K]>` before transpose, with this
    /// element `S` (the scales' element) and the physical weights' shape.
    pub element: TypeId,
    pub orientation: ScaledOrientation,
    pub evidence: ScaledEvidence,
}

/// A normalized product of literal extents and declared size parameters.
/// Parameter identities belong to the type table's interner and are sorted by symbol.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CountTerm {
    /// Product of literal axes; one for a rank-zero or all-symbolic shape.
    pub coefficient: u64,
    /// Declared size parameters, including repeated factors.
    pub factors: Vec<Symbol>,
}

impl ScaledContraction {
    /// AIR and MIR carry the same canonical argument order: peer, physical
    /// weights, scales, then biases if present. Side and transpose never reorder
    /// the physical operands or change the axes used for indexing groups.
    pub fn argument_types(&self) -> impl Iterator<Item = TypeId> + Clone {
        [self.peer, self.operand.weights, self.operand.scales]
            .into_iter()
            .chain(self.operand.biases)
    }
}
