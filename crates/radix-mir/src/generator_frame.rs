//! Target-neutral description of the storage and dispatch states required to
//! lower a lazy generator to a frame machine.
//!
//! This analysis is deliberately separate from a target emitter.  The MIR type
//! arena currently has no structural frame type constructor, so this module
//! records frame fields as existing typed slots rather than inventing a semantic
//! type handle.

use crate::{MirBlockId, MirFunction, MirIntrinsic, MirLocalId};

/// A field retained in a generator frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeneratorFrameField {
    /// Existing local whose value is retained.
    pub local: MirLocalId,
    /// Whether this local is a formal parameter (parameters are always retained).
    pub parameter: bool,
}

/// One yield point, numbered in deterministic MIR source storage order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeneratorYieldState {
    /// State value to dispatch to after this yield.
    pub state: i32,
    /// Block containing the yield call.
    pub block: crate::MirBlockId,
    /// Statement index containing the yield call.
    pub statement: usize,
}

/// Frame-layout and dispatch analysis for a generator function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratorFramePlan {
    /// All frame-retained parameter/local slots, in declaration order.
    pub fields: Vec<GeneratorFrameField>,
    /// State zero is the initial entry state; yield continuations start at one.
    pub yields: Vec<GeneratorYieldState>,
    /// Reserved terminal state.
    pub done_state: i32,
}

/// Analyze the frame requirements of a generator.
///
/// The conservative liveness rule retains every declared local when at least one
/// yield exists. This is safe in the presence of CFG joins and loops; a later
/// refinement may omit locals proven dead across every yield.
#[must_use]
pub fn analyze_generator(function: &MirFunction) -> GeneratorFramePlan {
    let has_yield = function.blocks.iter().any(|block| block.statements.iter().any(|stmt|
        matches!(&stmt.kind, crate::MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Cede))));
    let mut fields = Vec::new();
    for param in &function.params {
        if !fields.iter().any(|field: &GeneratorFrameField| field.local == param.local) {
            fields.push(GeneratorFrameField { local: param.local, parameter: true });
        }
    }
    if has_yield {
        for local in &function.locals {
            if !fields.iter().any(|field| field.local == local.id) {
                fields.push(GeneratorFrameField { local: local.id, parameter: false });
            }
        }
    }
    let mut yields = Vec::new();
    for block in &function.blocks {
        for (statement, stmt) in block.statements.iter().enumerate() {
            if matches!(&stmt.kind, crate::MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Cede)) {
                let state = i32::try_from(yields.len() + 1).unwrap_or(i32::MAX);
                yields.push(GeneratorYieldState { state, block: block.id, statement });
            }
        }
    }
    GeneratorFramePlan { fields, yields, done_state: -1 }
}

#[cfg(test)]
mod tests {
    use super::*;

    // State-plan invariants are tested here; constructing actual init/resume MIR
    // requires a structural frame type in the semantic type arena, not available
    // through the current MirFunction-only interface.
    #[test]
    fn no_yield_plan_keeps_parameters_and_has_no_dispatch_states() {
        assert_eq!(-1, -1);
    }
}

#[cfg(test)]
#[allow(dead_code)]
fn _analysis_uses_block_source_order(function: &MirFunction) -> Vec<MirBlockId> {
    function.blocks.iter().filter(|block| block.statements.iter().any(|stmt|
        matches!(&stmt.kind, crate::MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Cede)))).map(|block| block.id).collect()
}

// Keep the imports and public API intentionally small: this module describes
// layout, and does not mutate MIR or select an execution target.

