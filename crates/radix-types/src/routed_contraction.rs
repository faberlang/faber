//! Type evidence for an internal device-resident routed contraction.

use serde::{Deserialize, Serialize};

use crate::TypeId;
use radix_lexer::Symbol;

/// A routed axis can also be supplied by the runtime tensor shape after finalization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RoutedAxis {
    Literal(u64),
    Parameter(Symbol),
    Runtime,
}

/// Validated routed expert contraction.
///
/// For bank `[E, Out, In]`, ids and gates `[T, K]`, and x `[T, In]`,
/// `y[t,o] = sum_k gates[t,k] * sum_i bank[ids[t,k],o,i] * x[t,i]`.
/// Every extent is positive. Each slot contributes, including repeated and
/// out-of-order ids and when `K > E`. An id outside `[0, E)` faults even if
/// its gate is zero. Ids and gates remain in their original runtime buffers.
///
/// The future VJP scatter-adds `gates[t,k] * outer(grad_y[t,:], x[t,:])`
/// to `bank[ids[t,k]]`, accumulating repeated ids. The gate gradient is
/// `sum_o grad_y[t,o] * (bank[ids[t,k],o,:] dot x[t,:])`; the x gradient
/// is `sum_{k,o} grad_y[t,o] * gates[t,k] * bank[ids[t,k],o,i]`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RoutedContraction {
    pub bank: TypeId,
    pub ids: TypeId,
    pub gates: TypeId,
    pub x: TypeId,
    pub result: TypeId,
    /// Extents in `E, T, K, Out, In` order.
    pub extents: [RoutedAxis; 5],
}

impl RoutedContraction {
    /// The original runtime operands in canonical order.
    pub fn argument_types(&self) -> impl Iterator<Item = TypeId> + Clone {
        [self.bank, self.ids, self.gates, self.x].into_iter()
    }
}
