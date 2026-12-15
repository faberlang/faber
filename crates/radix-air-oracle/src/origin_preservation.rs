//! Actual-program equivalence gate for materialized device programs.
//!
//! The subject is the materialized [`DeviceProgram`] and its carried
//! [`DeviceSemantics`]. The oracle derives expected facts directly from the
//! AIR program and carried relation, without re-running the production
//! AIR→MIR path. This keeps the comparison independent of the path that
//! produced the subject. Mutation tests in `origin_preservation_test.rs`
//! verify that changes to kernels, launches, resources, dependencies, results,
//! and gradient associations are detected.

use crate::device_program_oracle::{
    OracleDerivationError, OracleViolation, assess_subject, derive_expected_facts,
};
use crate::nodes::AirProgram;
use radix_hir::DefId;
use radix_kir_lower::device_program::DeviceProgram;
use radix_kir_lower::device_semantics::DeviceSemantics;
use radix_mir::device::MirCompanionMap;
use radix_types::TypeTable;

/// The gate's subject: a materialized device program with its carried
/// semantic facts (F1–F7). The decoded-wire form projects onto these radix-mir
/// schema types (U1's `WireDeviceProgram` mirrors them field-for-field).
#[derive(Debug, Clone, Default)]
pub struct MaterializedProgram {
    /// The materialized program (kernels, launches, lifetime, results).
    pub program: DeviceProgram,
    /// The carried semantic facts riding alongside the program.
    pub semantics: DeviceSemantics,
}

/// The categories of gate failure. Fail-closed: one violation fails the gate;
/// the gate never passes on partial facts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EquivalenceViolationKind {
    /// The materialized subject itself violates the frozen contract
    /// (F1–F7) — validation of program + carried semantics failed.
    SubjectInvalid(radix_kir_lower::device_program::DeviceProgramError),
    /// The oracle could not derive the expected facts from the AIR program
    /// and the carried relation (unsupported/uninterpretable shape).
    OracleDerivation(OracleDerivationError),
    /// The materialized subject disagrees with the independently derived
    /// oracle on a semantic fact.
    OracleMismatch(OracleViolation),
}

/// One gate failure: the kind plus a focused diagnostic detail.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EquivalenceViolation {
    /// What failed.
    pub kind: EquivalenceViolationKind,
    /// Focused diagnostic detail.
    pub detail: String,
}

impl EquivalenceViolation {
    fn new(kind: EquivalenceViolationKind, detail: impl Into<String>) -> Self {
        Self {
            kind,
            detail: detail.into(),
        }
    }
}

/// The gradient-to-parameter identity carried by the program (F4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GradientAssociation {
    /// The parameter position in the primal signature.
    pub parameter_position: u32,
    /// The companion result-tuple slot carrying this parameter's gradient.
    pub gradient_slot: u32,
}

/// The evidence record produced by [`prove_actual_program_equivalence`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActualProgramEquivalenceProof {
    /// The differentiable primal function.
    pub primal: DefId,
    /// The generated companion function.
    pub companion: DefId,
    /// The gradient-to-parameter identity the program carries (F4).
    pub gradient_associations: Vec<GradientAssociation>,
    /// The number of matched kernels (forward + companion).
    pub kernel_count: usize,
    /// The number of matched semantic values (F1).
    pub value_count: usize,
    /// The number of matched declared results (F6).
    pub result_count: usize,
    /// The number of matched carried dependency edges (F3).
    pub dependency_count: usize,
    /// The number of matched explicit value generations (F2).
    pub generation_count: usize,
    /// Whether the lossless relation row survived into the materialized
    /// program (F4).
    pub relation_carried: bool,
}

/// Prove that the materialized program is equivalent to the independently
/// derived semantic oracle.
///
/// The subject is the materialized [`DeviceProgram`] + [`DeviceSemantics`]
/// (or its decoded-wire projection). The oracle derives the expected facts
/// directly from the AIR program — the differentiation authority — and the
/// carried relation; the production AIR→MIR path is never re-run on either
/// side.
///
/// # Errors
///
/// Returns the first [`EquivalenceViolation`] found: an invalid subject
/// (F1–F7 fail-closed), an uninterpretable AIR program, or the first oracle
/// mismatch.
pub fn prove_actual_program_equivalence(
    air: &AirProgram,
    relation: &MirCompanionMap,
    subject: &MaterializedProgram,
    types: &TypeTable,
) -> Result<ActualProgramEquivalenceProof, EquivalenceViolation> {
    // The subject must satisfy the frozen program and carried-semantics
    // contract, including the F6 observation coupling. This validates the
    // materialization without re-running the production AIR→MIR path.
    subject
        .program
        .validate_with_semantics(&subject.semantics)
        .map_err(|error| {
            let detail = format!("the materialized subject violates the frozen contract: {error}");
            EquivalenceViolation::new(EquivalenceViolationKind::SubjectInvalid(error), detail)
        })?;

    // Derive expected facts from AIR + the carried relation.
    let expected = derive_expected_facts(air, relation, types).map_err(|error| {
        EquivalenceViolation::new(
            EquivalenceViolationKind::OracleDerivation(error),
            "the independent oracle could not derive the expected program facts",
        )
    })?;

    // Compare the materialized subject with the independent oracle.
    assess_subject(&subject.program, &subject.semantics, &expected).map_err(|error| {
        EquivalenceViolation::new(
            EquivalenceViolationKind::OracleMismatch(error),
            "the materialized program disagrees with the independent semantic oracle",
        )
    })?;

    // Return the evidence record.
    Ok(ActualProgramEquivalenceProof {
        primal: expected.relation.primal,
        companion: expected.relation.companion,
        gradient_associations: expected
            .relation
            .selected_inputs
            .iter()
            .map(|selected| GradientAssociation {
                parameter_position: selected.position,
                gradient_slot: selected.gradient_slot,
            })
            .collect(),
        kernel_count: expected.kernels.len(),
        value_count: expected.values.len(),
        result_count: subject.program.results.len(),
        dependency_count: subject.semantics.dependencies.len(),
        generation_count: subject.semantics.generations.len(),
        relation_carried: true,
    })
}
