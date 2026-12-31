//! Typed kernel-plan derivation, carried-fact agreement, and host-facing launch descriptors.
//!
//! This module connects MIR bodies and ABI contracts to the algorithmic records in
//! [`crate::kernel_plan`], then projects assembled [`crate::device_program::DeviceProgram`]
//! records into launch and executor-plan data. It does not emit kernel source or execute work.
//! [`crate::kernel_decomposition`] splits bodies that cannot be represented by one recipe;
//! [`crate::device_program`] owns program construction and cross-launch consistency.
//!
//! Plan derivation expects validated MIR functions, their matching ABI signatures and validation
//! context, and resolved collection-operation contracts where applicable. Function, local, and
//! type handles must belong to those inputs; a bare `MirFunction` does not carry a validation
//! proof. Results are plans, signatures, agreement predicates, or owned descriptors. Resource
//! binding keys are `(group, binding)` pairs within one kernel, not cross-kernel buffer identity.
//!
//! Unsupported operations, incompatible shapes, and conflicting recipes return
//! [`PlanMappingError`], not an elementwise fallback. A successful whole-function scan can return
//! `None` when the caller selects an elementwise or structural plan separately. Agreement
//! predicates compare selected carried facts only; they do not replace program validation or
//! prove target-library availability. Descriptor producers likewise rely on caller admission;
//! dedicated validators check their versioned sections and per-output coverage.
//!
//! All work is in memory. Errors and disagreements are returned to callers for diagnostic
//! conversion; no files, processes, device-storage allocations, or device submissions are involved.
//!
//! # Source map
//!
//! - `mapping.rs` resolves whole-function plans and individual recipe operations;
//!   [`radix_mir::collection_recipe_ops`] owns operation admission and classification.
//! - `subchain_resolution.rs` and `subchain_signatures.rs` recover a decomposed slice's plan and
//!   binding surface using its source function as the cross-slice read context.
//! - `carried_facts.rs` checks copies of plans and resources against freshly derived facts.
//! - `launch.rs` projects kernels into descriptors and versioned executor-plan sections, including
//!   library selections, allocation/view bindings, and speculative-verification records.

use radix_mir::abi::MirAbiError;
use std::fmt;

// The leaf modules are private and re-exported flat: consumers reach every
// item through `crate::device_program_plans` without knowing which file owns
// it (the header maps ownership to files).
mod carried_facts;
mod launch;
mod mapping;
mod subchain_resolution;
mod subchain_signatures;

/// Agreement checks for carried plans and resource lists against re-derived kernel facts.
pub use self::carried_facts::*;
/// Launch descriptors, executor-plan records, and their bounded consistency checks.
pub use self::launch::*;
/// Whole-function and single-operation recipe derivation from typed MIR and ABI contracts.
pub use self::mapping::*;
/// Plan resolution and operand-shape readers for decomposition subchains.
pub use self::subchain_resolution::*;
pub(crate) use self::subchain_signatures::permute_subchain_signature;
/// Plan-shaped and emission-shaped ABI signatures for decomposition subchains.
pub use self::subchain_signatures::*;
/// Kernel admission vocabulary shared with the ABI, owned by [`radix_mir::abi::kernel_vocabulary`].
pub use radix_mir::abi::kernel_vocabulary::*;
/// Collection-operation admission and recipe-family classification, owned by
/// [`radix_mir::collection_recipe_ops`].
pub use radix_mir::collection_recipe_ops::{
    is_admitted_tensor_unary, is_recipe_op, is_transformer_recipe_op,
};
pub(crate) use radix_mir::collection_recipe_ops::{
    is_contract_recipe_op, is_elementwise_collection_op,
};

/// A recipe-bearing statement, preserving the actual call and its resolved payload.
#[derive(Clone, Copy, Debug)]
pub(crate) enum RecipeStatement<'a> {
    Collection(radix_mir::MirCollectionOp, &'a radix_mir::MirStatement),
    Permute(&'a radix_mir::MirStatement),
}

impl<'a> RecipeStatement<'a> {
    pub(crate) fn statement(self) -> &'a radix_mir::MirStatement {
        match self {
            Self::Collection(_, statement) | Self::Permute(statement) => statement,
        }
    }
}

/// Whether a pure permutation result has an observer, including temp returns and mutable parameters.
#[doc(hidden)]
pub fn permute_statement_is_live(
    function: &radix_mir::MirFunction,
    statement: &radix_mir::MirStatement,
) -> bool {
    let radix_mir::MirStatementKind::RuntimeCall { destination, .. } = &statement.kind else {
        return false;
    };
    let Some(destination) = destination else {
        return false;
    };
    if !destination.projections.is_empty() {
        return true;
    }
    if let radix_mir::MirPlaceBase::Local(local) = destination.base
        && function.params.iter().any(|param| param.local == local)
    {
        return true;
    }
    crate::kernel_plan::permute_slot_read_count(function, &destination.base) != 0
}

pub(crate) fn recipe_statement(statement: &radix_mir::MirStatement) -> Option<RecipeStatement<'_>> {
    if let radix_mir::MirStatementKind::RuntimeCall { call, .. } = &statement.kind
        && matches!(call.intrinsic, radix_mir::MirIntrinsic::TensorPermute(_))
    {
        return Some(RecipeStatement::Permute(statement));
    }
    radix_mir::collection_ops::statement_collection_op(statement)
        .filter(|op| is_recipe_op(*op))
        .map(|op| RecipeStatement::Collection(op, statement))
}

/// Scalar sqrt can be carried by a tensor consumer, but is not itself a tensor transform.
pub(crate) fn is_device_scalar_sqrt(op: radix_mir::MirCollectionOp) -> bool {
    matches!(
        op,
        radix_mir::MirCollectionOp::ScalarMath(radix_types::MirMathFunction::Sqrt)
    )
}

/// Scalar math a tensor-expression consumer can carry without making it elementwise syntax.
pub(crate) fn is_pointwise_scalar_math(op: radix_mir::MirCollectionOp) -> bool {
    is_device_scalar_sqrt(op) || op == radix_mir::MirCollectionOp::SinCos
}

pub(crate) fn unplanned_collection_op(op: radix_mir::MirCollectionOp) -> PlanMappingError {
    use radix_mir::MirCollectionOp;
    let name = match op {
        MirCollectionOp::ScalarMath(function) | MirCollectionOp::TensorMath(function) => {
            format!("`{}`", function.name())
        }
        MirCollectionOp::TensorMath2(function) => format!("`{}`", function.name()),
        _ => format!("{op:?}"),
    };
    PlanMappingError::mapping(format!(
        "collection op {name} has no kernel plan (no recipe and not an elementwise transform)"
    ))
}

/// A refusal to derive a plan or signature from the supplied typed kernel facts.
///
/// Causes include unresolved contracts, incompatible operand shapes, unsupported operations,
/// resource-capacity limits, and conflicting recipes. Callers choose their own diagnostic category
/// and preserve the explanatory text as context. Producers may attach named facts so consumers can
/// distinguish rejection causes without parsing that text. No partial plan is retained and no
/// diagnostic is emitted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanMappingError {
    /// Compiler-facing failure detail, not localized; empty text is allowed and displayed as-is.
    pub message: String,
    /// Optional machine-readable facts, such as an issue, reason, or resource limit.
    pub args: Vec<(&'static str, String)>,
}

impl PlanMappingError {
    /// Own a caller-supplied detail without interpreting, localizing, or reporting it.
    pub(crate) fn mapping(shape: impl Into<String>) -> Self {
        Self {
            message: shape.into(),
            args: Vec::new(),
        }
    }

    /// Attach a machine-readable fact without changing the displayed detail.
    #[must_use]
    pub(crate) fn with_arg(mut self, name: &'static str, value: impl Into<String>) -> Self {
        self.args.push((name, value.into()));
        self
    }
}

impl fmt::Display for PlanMappingError {
    /// Write the detail verbatim; formatting does not add a diagnostic category or context.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for PlanMappingError {}

/// Preserve an ABI refusal's detail when exposing it through the plan-mapping boundary.
impl From<MirAbiError> for PlanMappingError {
    /// Move the ABI message unchanged; the conversion adds no structured cause chain.
    fn from(error: MirAbiError) -> Self {
        Self::mapping(error.message)
    }
}

#[cfg(test)]
#[path = "device_program_plans_test.rs"]
pub(crate) mod tests;
