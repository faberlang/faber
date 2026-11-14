//! Target-neutral description of the storage and dispatch states required to
//! lower a lazy generator to a frame machine.
//!
//! This analysis is deliberately separate from a target emitter. The MIR type
//! arena currently has no structural frame type constructor, so this module
//! records frame fields as existing typed slots rather than inventing a semantic
//! type handle. It is a planning pass, not yet the MIR-to-MIR rewrite that
//! creates initializer and resume functions.

use crate::{MirFunction, MirIntrinsic, MirLocalId};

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
/// refinement may omit locals proven dead across every yield. Parameters remain
/// in the frame even in a no-yield function because they are part of its input
/// state.
#[must_use]
pub fn analyze_generator(function: &MirFunction) -> GeneratorFramePlan {
    let mut fields = Vec::new();
    for param in &function.params {
        if !fields
            .iter()
            .any(|field: &GeneratorFrameField| field.local == param.local)
        {
            fields.push(GeneratorFrameField {
                local: param.local,
                parameter: true,
            });
        }
    }

    let mut yields = Vec::new();
    for block in &function.blocks {
        for (statement, stmt) in block.statements.iter().enumerate() {
            if matches!(&stmt.kind, crate::MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Cede))
            {
                let state = i32::try_from(yields.len() + 1).unwrap_or(i32::MAX);
                yields.push(GeneratorYieldState {
                    state,
                    block: block.id,
                    statement,
                });
            }
        }
    }

    if !yields.is_empty() {
        for local in &function.locals {
            if !fields.iter().any(|field| field.local == local.id) {
                fields.push(GeneratorFrameField {
                    local: local.id,
                    parameter: false,
                });
            }
        }
    }

    GeneratorFramePlan {
        fields,
        yields,
        done_state: -1,
    }
}
