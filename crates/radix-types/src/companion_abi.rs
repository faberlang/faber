//! The generated backward-companion ABI, described once.
//!
//! Every phase that builds, checks or links a `@ radix backward` companion
//! reads this one description instead of restating the layout:
//!
//! ```text
//! companion(primal param 0, …, primal param n, residual: (), upstream: R)
//!   → (grad_T0, …, grad_Tk)
//! ```
//!
//! The companion forwards **every** primal parameter — tensor and non-tensor
//! alike — then the residual bundle (the vacuum primitive) and the upstream
//! cotangent (the primal's return type). The result tuple carries one
//! gradient slot per *tensor-typed* primal parameter, in declaration order;
//! non-tensor parameters take part in the computation but receive no slot.
//!
//! Consumers:
//!
//! - the semantic companion-signature pass (`radix-semantic`), which builds
//!   the `FuncSig` call sites typecheck against;
//! - the AIR reverse-AD transform (`radix-air`), which generates the
//!   companion function;
//! - the reverse walk's sub-companion call sites, which destructure a
//!   callee's gradient tuple back onto its tensor arguments;
//! - the driver's device-relation derivation, which turns the slot list
//!   into the lossless companion relation.

use crate::{Primitive, Type, TypeId, TypeTable};

/// One description of a primal's backward-companion signature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackwardCompanionAbi {
    /// Every primal parameter type in declaration order: the companion's
    /// leading parameters.
    pub primal_params: Vec<TypeId>,
    /// One slot per tensor-typed primal parameter, in declaration order: the
    /// companion result tuple's element types.
    pub gradient_slots: Vec<TypeId>,
    /// The residual bundle type (the vacuum primitive).
    pub residual: TypeId,
    /// The upstream cotangent type (the primal's return type).
    pub upstream: TypeId,
}

impl BackwardCompanionAbi {
    /// Describe the companion signature of a primal with parameter types
    /// `params` (declaration order) and return type `ret`.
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
/// Aliases and one access-discipline marker are peeled, so a marked or
/// aliased tensor parameter still counts — the same normalization the
/// type-directed tensor checks apply.
#[must_use]
pub fn differentiates(ty: TypeId, types: &TypeTable) -> bool {
    let (_, payload) = types.peel_access_marker(ty);
    matches!(types.get(payload), Type::Tensor(_, _))
}
