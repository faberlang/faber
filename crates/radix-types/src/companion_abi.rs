//! Shared type layout for generated backward companions.
//!
//! Semantic companion-signature construction and downstream transformations use this
//! description so call sites and generated functions agree on positional arguments:
//!
//! ```text
//! companion(all primal parameters, residual: vacuum, upstream: primal return type)
//!   -> (one gradient slot per tensor parameter, in declaration order)
//! ```
//!
//! Inputs are types from one [`TypeTable`]; output retains those handles and the table's
//! vacuum handle. Parameter types are forwarded unchanged, including non-tensors. Gradient
//! slots retain the original tensor parameter type, even when tensor recognition peels an
//! alias or access marker. Consumers construct the result tuple, including zero/one arity,
//! and choose parameter modes; this module does not construct a function or prove that its
//! body can be differentiated. Invalid handles can panic; no diagnostics or I/O occur here.
//! See `radix-semantic`'s companion-signature pass for signature assembly.

use crate::{Primitive, Type, TypeId, TypeTable};

/// Positional type description of a primal function's backward companion.
///
/// All handles belong to the table passed to [`Self::describe`]. Public construction does
/// not enforce that gradient slots correspond to the tensor parameters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackwardCompanionAbi {
    /// Every primal parameter type in declaration order: the companion's
    /// leading parameters.
    pub primal_params: Vec<TypeId>,
    /// Original parameter types for tensor gradient slots, in declaration order.
    /// Empty means no tensor parameters, requiring an empty result tuple rather than a
    /// scalar result. Even a single slot is represented by a tuple by consumers.
    pub gradient_slots: Vec<TypeId>,
    /// The residual bundle type (the vacuum primitive).
    pub residual: TypeId,
    /// The upstream cotangent type (the primal's return type).
    pub upstream: TypeId,
}

impl BackwardCompanionAbi {
    /// Describe a companion from declaration-ordered primal parameters and return type.
    ///
    /// Copies `params`, selects slots with [`differentiates`], and uses the table's vacuum
    /// primitive for the residual. `ret` is forwarded as upstream without inspecting it.
    /// No types are interned and the input table is unchanged.
    ///
    /// # Panics
    /// Panics if a parameter or a traversed alias/access payload is outside `types`.
    /// Alias chains used for tensor recognition must terminate.
    #[must_use]
    pub fn describe(params: &[TypeId], ret: TypeId, types: &TypeTable) -> Self {
        let gradient_slots = params
            .iter()
            .copied()
            .filter(|ty| differentiates(*ty, types))
            .collect();
        let (residual, upstream) = Self::residual_and_upstream(ret, types);
        Self {
            primal_params: params.to_vec(),
            gradient_slots,
            residual,
            upstream,
        }
    }

    /// The companion's residual bundle type (the vacuum primitive) and
    /// upstream cotangent type (the primal's return type), without laying
    /// the parameter or gradient-slot lists out: callers that read only
    /// these two scalars take this instead of [`Self::describe`] and
    /// allocate nothing.
    #[must_use]
    pub fn residual_and_upstream(ret: TypeId, types: &TypeTable) -> (TypeId, TypeId) {
        (types.primitive(Primitive::Vacuum), ret)
    }
}

/// Whether a primal parameter of type `ty` is differentiated: the companion
/// result tuple carries a gradient slot for it.
///
/// Aliases and at most one access-discipline marker are peeled by
/// [`TypeTable::peel_access_marker`]. Only a resulting `Type::Tensor` counts;
/// tensor-containing records, other carriers, errors, and unresolved types return `false`.
/// This is slot classification, not a general differentiability check.
///
/// # Panics
/// Panics for a handle outside `types`, including a traversed payload. Alias chains must
/// terminate; this routine does not detect cycles.
#[must_use]
pub fn differentiates(ty: TypeId, types: &TypeTable) -> bool {
    let (_, payload) = types.peel_access_marker(ty);
    matches!(types.get(payload), Type::Tensor(_, _))
}
